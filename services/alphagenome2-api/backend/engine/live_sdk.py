"""Official AlphaGenome Python SDK bridge with single-flight dedup, pooling, H3K27ac filtering & caching."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeout
import hashlib
import importlib.util
import inspect
import math
import re
import threading
from typing import Any, Optional

import numpy as np

from backend.db.storage import get_cached_api_response, set_cached_api_response

# Dual-layer Cell Ontology (CL) + Tissue (UBERON) mapping for all 24 platform single-cell states
CELL_STATE_ONTOLOGY_DUAL: dict[str, dict[str, str]] = {
    "Inflammatory_Macrophage": {"cl": "CL:0000235", "uberon": "UBERON:0001155", "lineage": "Myeloid"},
    "Monocyte_Classical": {"cl": "CL:0000860", "uberon": "UBERON:0000178", "lineage": "Myeloid"},
    "Tissue_Resident_Macrophage": {"cl": "CL:0000864", "uberon": "UBERON:0001155", "lineage": "Myeloid"},
    "cDC1_Antigen_Presenting": {"cl": "CL:0000990", "uberon": "UBERON:0000029", "lineage": "Myeloid"},
    "Neutrophil_Inflammatory": {"cl": "CL:0000775", "uberon": "UBERON:0001155", "lineage": "Myeloid"},
    "DAM_Microglia": {"cl": "CL:0000129", "uberon": "UBERON:0000955", "lineage": "CNS Myeloid"},
    "Homeostatic_Microglia": {"cl": "CL:0000129", "uberon": "UBERON:0000955", "lineage": "CNS Myeloid"},
    "Reactive_Astrocyte": {"cl": "CL:0000127", "uberon": "UBERON:0000955", "lineage": "CNS Glia"},
    "Oligodendrocyte_Mature": {"cl": "CL:0000128", "uberon": "UBERON:0000955", "lineage": "CNS Glia"},
    "Excitatory_Neuron_L2_3": {"cl": "CL:0000679", "uberon": "UBERON:0000955", "lineage": "Neuronal"},
    "Beta_Cell_Stressed": {"cl": "CL:0000169", "uberon": "UBERON:0001264", "lineage": "Endocrine"},
    "Beta_Cell_Healthy": {"cl": "CL:0000169", "uberon": "UBERON:0001264", "lineage": "Endocrine"},
    "Alpha_Cell_Pancreatic": {"cl": "CL:0000171", "uberon": "UBERON:0001264", "lineage": "Endocrine"},
    "Hepatocyte_Metabolic": {"cl": "CL:0000182", "uberon": "UBERON:0002107", "lineage": "Epithelial/Metabolic"},
    "Adipocyte_Visceral": {"cl": "CL:0000136", "uberon": "UBERON:0001013", "lineage": "Mesenchymal"},
    "Exhausted_CD8_T_Cell": {"cl": "CL:0000625", "uberon": "UBERON:0000178", "lineage": "Lymphoid"},
    "Effector_CD8_T_Cell": {"cl": "CL:0000913", "uberon": "UBERON:0000178", "lineage": "Lymphoid"},
    "Naive_CD4_T_Cell": {"cl": "CL:0000895", "uberon": "UBERON:0000178", "lineage": "Lymphoid"},
    "Treg_Suppressive": {"cl": "CL:0000815", "uberon": "UBERON:0001155", "lineage": "Lymphoid"},
    "Th17_Pathogenic": {"cl": "CL:0000899", "uberon": "UBERON:0001155", "lineage": "Lymphoid"},
    "Memory_B_Cell": {"cl": "CL:0000787", "uberon": "UBERON:0000029", "lineage": "Lymphoid"},
    "Colonocyte_Absorptive": {"cl": "CL:1000347", "uberon": "UBERON:0001155", "lineage": "Epithelial"},
    "Myofibroblast_Activated": {"cl": "CL:0000186", "uberon": "UBERON:0001155", "lineage": "Stromal"},
    "Endothelial_Venous": {"cl": "CL:0002543", "uberon": "UBERON:0000178", "lineage": "Endothelial"},
}

CELL_STATE_ONTOLOGY_MAP: dict[str, str] = {
    state_id: meta["uberon"] for state_id, meta in CELL_STATE_ONTOLOGY_DUAL.items()
}

_CELL_STATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Inflammatory_Macrophage": ("macrophage", "monocyte", "colon", "myeloid"),
    "Monocyte_Classical": ("cd14", "classical monocyte", "monocyte", "blood"),
    "Tissue_Resident_Macrophage": ("macrophage", "tissue-resident", "colon", "myeloid"),
    "cDC1_Antigen_Presenting": ("dendritic", "cdc1", "lymph node", "myeloid"),
    "Neutrophil_Inflammatory": ("neutrophil", "granulocyte", "colon", "blood"),
    "DAM_Microglia": ("microglia", "brain", "cortex", "macrophage"),
    "Homeostatic_Microglia": ("microglia", "brain", "cortex"),
    "Reactive_Astrocyte": ("astrocyte", "glia", "hippocampus", "brain"),
    "Oligodendrocyte_Mature": ("oligodendrocyte", "white matter", "brain"),
    "Excitatory_Neuron_L2_3": ("excitatory neuron", "neuron", "cortex", "brain"),
    "Beta_Cell_Stressed": ("beta cell", "pancreatic islet", "islet", "pancreas"),
    "Beta_Cell_Healthy": ("beta cell", "pancreatic islet", "islet", "pancreas"),
    "Alpha_Cell_Pancreatic": ("alpha cell", "pancreatic islet", "pancreas"),
    "Hepatocyte_Metabolic": ("hepatocyte", "liver"),
    "Adipocyte_Visceral": ("adipocyte", "adipose", "fat"),
    "Exhausted_CD8_T_Cell": ("cd8", "cytotoxic t", "t cell", "t-cell", "blood"),
    "Effector_CD8_T_Cell": ("cd8", "effector t", "t cell", "blood"),
    "Naive_CD4_T_Cell": ("cd4", "naive t", "t cell", "blood"),
    "Treg_Suppressive": ("regulatory t", "treg", "cd4", "colon"),
    "Th17_Pathogenic": ("th17", "cd4", "t cell", "colon"),
    "Memory_B_Cell": ("memory b", "b cell", "b-cell", "lymph node"),
    "Colonocyte_Absorptive": ("colonocyte", "colon epithelium", "intestine", "colon"),
    "Myofibroblast_Activated": ("myofibroblast", "fibroblast", "colon", "stromal"),
    "Endothelial_Venous": ("endothelial", "vascular", "vein", "blood"),
}

_LINEAGE_FALLBACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Myeloid": ("macrophage", "monocyte", "myeloid", "blood"),
    "CNS Myeloid": ("microglia", "macrophage", "brain"),
    "CNS Glia": ("astrocyte", "oligodendrocyte", "brain"),
    "Neuronal": ("neuron", "cortex", "brain"),
    "Endocrine": ("pancreas", "islet", "endocrine"),
    "Epithelial/Metabolic": ("liver", "hepatocyte"),
    "Mesenchymal": ("adipose", "fibroblast"),
    "Lymphoid": ("t cell", "lymphocyte", "blood"),
    "Epithelial": ("colon", "intestine", "epithelium"),
    "Stromal": ("fibroblast", "stroma", "colon"),
    "Endothelial": ("endothelial", "vascular"),
}

_SDK_CACHE_TTL_HOURS = 168.0  # 7 days for primary high-confidence live predictions
_FALLBACK_RETRY_TTL_HOURS = 300.0 / 3600.0  # 300 seconds for degraded retry responses
_CLIENT_POOL_MAXSIZE = 16

_SDK_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ag2-sdk")
_CLIENT_POOL: OrderedDict[str, Any] = OrderedDict()
_CLIENT_POOL_LOCK = threading.Lock()
_SUPPORTED_CONDITIONS_CACHE: dict[str, list[Any]] = {}
_CONDITIONS_CACHE_LOCK = threading.Lock()
_INFLIGHT_FUTURES: dict[str, Future[Any]] = {}
_INFLIGHT_LOCK = threading.Lock()
_SDK_INSTALLED_CACHE: Optional[bool] = None


def _close_client_safely(client: Any) -> None:
    """Release gRPC channel or close method on an evicted/shutdown dna_client safely."""
    if client is None:
        return
    for attr in ("close", "shutdown"):
        fn = getattr(client, attr, None)
        if callable(fn):
            try:
                fn()
                return
            except Exception:
                pass
    channel = getattr(client, "_channel", None) or getattr(client, "channel", None)
    if channel is not None:
        close_fn = getattr(channel, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def shutdown_sdk_resources() -> None:
    """Gracefully shut down shared SDK thread pool and close all pooled gRPC clients."""
    with _CLIENT_POOL_LOCK:
        clients = list(_CLIENT_POOL.values())
        _CLIENT_POOL.clear()
    for client in clients:
        _close_client_safely(client)
    try:
        _SDK_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass


atexit.register(shutdown_sdk_resources)


def is_alphagenome_sdk_installed(*, refresh: bool = False) -> bool:
    """Return True if the official ``alphagenome`` package is importable (cached after first check)."""
    global _SDK_INSTALLED_CACHE
    if _SDK_INSTALLED_CACHE is not None and not refresh:
        return _SDK_INSTALLED_CACHE
    found = False
    for mod in (
        "alphagenome.models.v2.dna_client",
        "alphagenome.models.dna_client",
        "alphagenome.models.v2",
        "alphagenome",
    ):
        try:
            if importlib.util.find_spec(mod) is not None:
                found = True
                break
        except (ImportError, ModuleNotFoundError, ValueError):
            continue
    _SDK_INSTALLED_CACHE = found
    return found


def is_valid_google_api_key(api_key: Optional[str]) -> bool:
    """Shared validation for Google/AlphaGenome API keys (AIza...)."""
    return bool(api_key and re.match(r"^AIza[0-9A-Za-z_\-]{25,}$", api_key.strip()))


_is_valid_key = is_valid_google_api_key


def _get_or_create_dna_client(dna_client_mod: Any, api_key: str) -> Any:
    """Reuse thread-safe LRU-cached dna_client instances per API key hash and close evicted channels."""
    clean_key = api_key.strip()
    key_hash = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()
    with _CLIENT_POOL_LOCK:
        existing = _CLIENT_POOL.get(key_hash)
        if existing is not None:
            _CLIENT_POOL.move_to_end(key_hash)
            return existing

    client = dna_client_mod.create(api_key=clean_key)
    evicted: list[Any] = []
    with _CLIENT_POOL_LOCK:
        _CLIENT_POOL[key_hash] = client
        _CLIENT_POOL.move_to_end(key_hash)
        while len(_CLIENT_POOL) > _CLIENT_POOL_MAXSIZE:
            _, old_client = _CLIENT_POOL.popitem(last=False)
            evicted.append(old_client)
    for old_client in evicted:
        _close_client_safely(old_client)
    return client


def _extract_metadata_records(track_data: Any) -> list[dict[str, Any]]:
    """Normalize TrackData.metadata across DataFrame, list-of-dicts, or columnar dict formats."""
    metadata = getattr(track_data, "metadata", None)
    if metadata is None:
        return []
    if hasattr(metadata, "to_dict"):
        try:
            return list(metadata.to_dict(orient="records"))
        except Exception:
            return []
    if isinstance(metadata, list):
        return [r if isinstance(r, dict) else {"name": str(r)} for r in metadata]
    if isinstance(metadata, dict):
        cols = list(metadata.keys())
        if cols and isinstance(metadata[cols[0]], (list, tuple)):
            n_rows = len(metadata[cols[0]])
            return [{c: metadata[c][i] for c in cols if i < len(metadata[c])} for i in range(n_rows)]
    return []


def _select_track_indices(
    track_data: Any,
    *,
    mark_filter: Optional[str] = None,
    strand_filter: Optional[str] = None,
) -> Optional[list[int]]:
    """Select sub-track indices by histone mark (strict) and/or strand.

    Returns:
      - ``None`` when no filter applies or metadata is absent.
      - ``[]`` (empty list) when ``mark_filter`` is specified, metadata is present,
        and ZERO tracks match (prevents repressive marks like H3K27me3 from polluting H3K27ac).
      - ``list[int]`` of matching track indices otherwise.
    """
    if not mark_filter and not strand_filter:
        return None
    records = _extract_metadata_records(track_data)
    if not records:
        return None

    candidate_fields = ("histone_mark", "assay_title", "biosample_name", "name", "track_name", "description")
    indices = list(range(len(records)))

    if mark_filter:
        target_lower = mark_filter.lower()
        mark_matched: list[int] = []
        for idx in indices:
            row = records[idx]
            haystack = " ".join(
                str(row.get(f, "")) for f in candidate_fields if row.get(f) is not None
            ).lower()
            if not haystack:
                haystack = " ".join(str(v) for v in row.values()).lower()
            if target_lower in haystack:
                mark_matched.append(idx)
        if not mark_matched:
            return []  # Strict: do NOT fall back to repressive histone marks
        indices = mark_matched

    if strand_filter in ("+", "-"):
        strand_matched = [
            idx
            for idx in indices
            if str(records[idx].get("strand", "")).strip() == strand_filter
        ]
        if strand_matched:
            indices = strand_matched

    return indices


def _downsample_1d(
    arr: Any,
    num_bins: int = 120,
    *,
    selected_indices: Optional[list[int]] = None,
    interval_start: Optional[int] = None,
    interval_end: Optional[int] = None,
    positions: Optional[list[int]] = None,
) -> list[float]:
    """Convert TrackData values into finite binned floats aligned to target genomic positions."""
    np_arr = np.asarray(arr, dtype=np.float64)
    if np_arr.ndim == 0 or np_arr.size == 0:
        return [0.0] * num_bins

    if np_arr.ndim >= 2:
        if selected_indices:
            valid_idx = [i for i in selected_indices if 0 <= i < np_arr.shape[-1]]
            if valid_idx:
                np_arr = np_arr[..., valid_idx]
        np_arr = np.nanmean(np_arr, axis=tuple(range(1, np_arr.ndim)))

    np_arr = np.nan_to_num(np_arr, nan=0.0, posinf=0.0, neginf=0.0)

    if (
        positions
        and len(positions) == num_bins
        and interval_start is not None
        and interval_end is not None
        and interval_end > interval_start
        and np_arr.size >= 2
    ):
        seq_len = float(interval_end - interval_start)
        n_pts = np_arr.size
        half_bin_bp = (positions[1] - positions[0]) * 0.5 if num_bins > 1 else seq_len / (2.0 * num_bins)
        out: list[float] = []
        for pos in positions:
            lo_frac = (pos - half_bin_bp - interval_start) / seq_len
            hi_frac = (pos + half_bin_bp - interval_start) / seq_len
            i0 = max(0, min(n_pts - 1, int(math.floor(lo_frac * n_pts))))
            i1 = max(i0 + 1, min(n_pts, int(math.ceil(hi_frac * n_pts))))
            val = float(np.mean(np_arr[i0:i1]))
            out.append(round(val if math.isfinite(val) else 0.0, 4))
        return out

    chunks = np.array_split(np_arr, num_bins)
    return [
        round(float(np.mean(chunk)) if chunk.size and math.isfinite(float(np.mean(chunk))) else 0.0, 4)
        for chunk in chunks
    ]


def _compute_raw_region_log2_fc(
    ref_td: Any,
    alt_td: Any,
    *,
    interval_start: int,
    interval_end: int,
    region_start: int,
    region_end: int,
    strand_filter: Optional[str] = None,
) -> Optional[float]:
    """Compute exact log2((alt_sum + 1e-6)/(ref_sum + 1e-6)) on raw unquantized TrackData arrays."""
    if ref_td is None or alt_td is None or interval_end <= interval_start:
        return None
    ref_raw = np.asarray(getattr(ref_td, "values", ref_td), dtype=np.float64)
    alt_raw = np.asarray(getattr(alt_td, "values", alt_td), dtype=np.float64)
    if ref_raw.ndim == 0 or ref_raw.size == 0 or alt_raw.size == 0:
        return None

    selected_idx = _select_track_indices(ref_td, strand_filter=strand_filter)
    if ref_raw.ndim >= 2:
        if selected_idx:
            valid_idx = [i for i in selected_idx if 0 <= i < ref_raw.shape[-1]]
            if valid_idx:
                ref_raw = ref_raw[..., valid_idx]
                alt_raw = alt_raw[..., valid_idx]
        ref_1d = np.nanmean(ref_raw, axis=tuple(range(1, ref_raw.ndim)))
        alt_1d = np.nanmean(alt_raw, axis=tuple(range(1, alt_raw.ndim)))
    else:
        ref_1d = ref_raw
        alt_1d = alt_raw

    ref_1d = np.maximum(0.0, np.nan_to_num(ref_1d, nan=0.0, posinf=0.0, neginf=0.0))
    alt_1d = np.maximum(0.0, np.nan_to_num(alt_1d, nan=0.0, posinf=0.0, neginf=0.0))

    n_pts = min(ref_1d.size, alt_1d.size)
    if n_pts == 0:
        return None

    seq_len = float(interval_end - interval_start)
    lo_frac = (min(region_start, region_end) - interval_start) / seq_len
    hi_frac = (max(region_start, region_end) - interval_start) / seq_len
    i0 = max(0, min(n_pts - 1, int(math.floor(lo_frac * n_pts))))
    i1 = max(i0 + 1, min(n_pts, int(math.ceil(hi_frac * n_pts))))

    ref_sum = float(np.sum(ref_1d[i0:i1]))
    alt_sum = float(np.sum(alt_1d[i0:i1]))
    if (ref_sum + alt_sum) <= 1e-9:
        return None

    raw_fc = math.log2((alt_sum + 1e-6) / (ref_sum + 1e-6))
    if not math.isfinite(raw_fc):
        return None
    return round(max(-4.5, min(4.5, raw_fc)), 4)


def _extract_track_pair(
    ref_obj: Any,
    alt_obj: Any,
    attr_name: str,
    num_bins: int = 120,
    *,
    mark_filter: Optional[str] = None,
    strand_filter: Optional[str] = None,
    interval_start: Optional[int] = None,
    interval_end: Optional[int] = None,
    positions: Optional[list[int]] = None,
) -> Optional[dict[str, list[float]]]:
    """Extract reference, alternate, and delta tracks from AlphaGenome TrackData outputs."""
    ref_td = getattr(ref_obj, attr_name, None)
    alt_td = getattr(alt_obj, attr_name, None)
    if ref_td is None or alt_td is None:
        return None
    selected_idx = _select_track_indices(ref_td, mark_filter=mark_filter, strand_filter=strand_filter)
    # Strict guard: when mark_filter matched 0 tracks in metadata, do not contaminate with other marks
    if selected_idx is not None and len(selected_idx) == 0:
        return None

    ref_vals = getattr(ref_td, "values", ref_td)
    alt_vals = getattr(alt_td, "values", alt_td)
    ref_bins = _downsample_1d(
        ref_vals,
        num_bins=num_bins,
        selected_indices=selected_idx,
        interval_start=interval_start,
        interval_end=interval_end,
        positions=positions,
    )
    alt_bins = _downsample_1d(
        alt_vals,
        num_bins=num_bins,
        selected_indices=selected_idx,
        interval_start=interval_start,
        interval_end=interval_end,
        positions=positions,
    )
    delta_bins = [round(a - r, 4) for a, r in zip(alt_bins, ref_bins)]
    return {"ref": ref_bins, "alt": alt_bins, "delta": delta_bins}


def _import_dna_client_and_outputs() -> tuple[Any, Any]:
    """Import dna_client and OutputType across AlphaGenome v1 and v2 SDK layouts."""
    dna_client = None
    for mod_path in (
        "alphagenome.models.v2.dna_client",
        "alphagenome.models.dna_client",
    ):
        try:
            dna_client = __import__(mod_path, fromlist=["create"])
            break
        except ImportError:
            continue

    if dna_client is None:
        try:
            from alphagenome.models.v2 import dna_client as dc_v2  # type: ignore
            dna_client = dc_v2
        except ImportError:
            try:
                from alphagenome.models import dna_client as dc_v1  # type: ignore
                dna_client = dc_v1
            except ImportError as exc:
                import alphagenome  # type: ignore
                import pkgutil
                mods = [m.name for m in pkgutil.walk_packages(alphagenome.__path__, "alphagenome.")]
                raise ImportError(f"{exc}; available={mods[:15]}") from exc

    output_type = getattr(dna_client, "OutputType", None)
    if output_type is None:
        for ot_mod in ("alphagenome.models.dna_output", "alphagenome.models.v2.dna_output"):
            try:
                mod = __import__(ot_mod, fromlist=["OutputType"])
                output_type = getattr(mod, "OutputType", None)
                if output_type is not None:
                    break
            except ImportError:
                continue

    return dna_client, output_type


def _resolve_supported_condition(
    client: Any,
    dna_client: Any,
    ontology_term: str,
    cell_state_id: str,
) -> Any:
    """Resolve best server-supported condition via multi-factor weighted scoring (CL + UBERON + keywords)."""
    fn = getattr(client, "supported_conditions", None)
    if not callable(fn):
        return ontology_term

    cache_key = str(id(type(client)))
    with _CONDITIONS_CACHE_LOCK:
        rows = _SUPPORTED_CONDITIONS_CACHE.get(cache_key)

    if rows is None:
        try:
            org = getattr(getattr(dna_client, "Organism", None), "HOMO_SAPIENS", None)
            df = fn(org) if org is not None else fn()
            if hasattr(df, "to_dict"):
                rows = df.to_dict(orient="records")
            elif isinstance(df, (list, tuple)):
                rows = list(df)
            else:
                rows = list(df)
            with _CONDITIONS_CACHE_LOCK:
                _SUPPORTED_CONDITIONS_CACHE[cache_key] = rows
        except Exception:
            return ontology_term

    if not rows:
        return ontology_term

    dual = CELL_STATE_ONTOLOGY_DUAL.get(cell_state_id, {})
    cl_term = dual.get("cl", "").lower()
    uberon_term = dual.get("uberon", ontology_term).lower()
    lineage = dual.get("lineage", "")
    cell_kws = _CELL_STATE_KEYWORDS.get(cell_state_id, ())
    lineage_kws = _LINEAGE_FALLBACK_KEYWORDS.get(lineage, ())

    best_score = 0
    best_value: Any = None

    for row in rows:
        if isinstance(row, dict):
            row_str = " ".join(str(v) for v in row.values()).lower()
            val = row.get("condition") or row.get("ontology_term") or next(iter(row.values()))
        else:
            row_str = str(row).lower()
            val = row

        has_cl = bool(cl_term and cl_term in row_str)
        has_uberon = bool(uberon_term and uberon_term in row_str)
        has_kw = any(kw in row_str for kw in cell_kws)
        has_lineage = any(kw in row_str for kw in lineage_kws)

        score = 0
        if has_cl and has_uberon:
            score += 10
        elif has_cl and has_kw:
            score += 6
        elif has_cl:
            score += 5
        if has_uberon and not has_cl:
            score += 4
        if has_kw:
            score += 2
        if has_lineage:
            score += 1

        if score > best_score:
            best_score = score
            best_value = val

    return best_value if best_score > 0 and best_value is not None else ontology_term


def _build_aligned_interval(
    genome_mod: Any,
    variant: Any,
    *,
    chrom: str,
    win_start: int,
    win_end: int,
    seq_len: int,
) -> tuple[Any, int, int]:
    """Construct a SEQUENCE_LENGTH_1MB genome.Interval centered on the adapter's 1 Mb window."""
    center = (win_start + win_end) // 2
    aligned_start = max(0, center - (seq_len // 2))
    aligned_end = aligned_start + seq_len

    interval_cls = getattr(genome_mod, "Interval", None)
    if interval_cls is not None:
        try:
            sig = inspect.signature(interval_cls)
            if "chromosome" in sig.parameters:
                return interval_cls(chromosome=chrom, start=aligned_start, end=aligned_end), aligned_start, aligned_end
            return interval_cls(chrom, aligned_start, aligned_end), aligned_start, aligned_end
        except Exception:
            pass

    interval = variant.reference_interval.resize(seq_len)
    return interval, int(getattr(interval, "start", aligned_start)), int(getattr(interval, "end", aligned_end))


def score_variant_with_official_sdk(
    client: Any,
    dna_client: Any,
    *,
    interval: Any,
    variant: Any,
    resolved_cond: Any,
    ontology_term: str,
    gene_symbol: Optional[str] = None,
) -> Optional[float]:
    """Defensively invoke client.score_variant() (GeneMask LFC / E2G / Splice) to extract gene-level LFC."""
    score_fn = getattr(client, "score_variant", None)
    if not callable(score_fn):
        return None
    try:
        sig = inspect.signature(score_fn)
        kwargs: dict[str, Any] = {}
        if "interval" in sig.parameters:
            kwargs["interval"] = interval
        if "variant" in sig.parameters:
            kwargs["variant"] = variant
        if "condition" in sig.parameters:
            kwargs["condition"] = resolved_cond
        elif "ontology_terms" in sig.parameters:
            kwargs["ontology_terms"] = [ontology_term]
        if "variant_scorers" in sig.parameters:
            scorers_mod = getattr(dna_client, "variant_scorers", None)
            default_scorers = getattr(scorers_mod, "RECOMMENDED_VARIANT_SCORERS", None)
            if default_scorers:
                kwargs["variant_scorers"] = list(default_scorers.values())[:2] if isinstance(default_scorers, dict) else default_scorers

        raw_scores = score_fn(**kwargs)
        items = raw_scores if isinstance(raw_scores, (list, tuple)) else [raw_scores]
        for item in items:
            arr = getattr(item, "X", None)
            if arr is None:
                arr = getattr(item, "values", item)
            np_vals = np.asarray(arr, dtype=np.float64).ravel()
            finite = np_vals[np.isfinite(np_vals)]
            if finite.size > 0:
                # Pick strongest magnitude finite gene-level score
                idx = int(np.argmax(np.abs(finite)))
                val = float(finite[idx])
                if math.isfinite(val):
                    return round(max(-4.5, min(4.5, val)), 4)
    except Exception:
        return None
    return None


def _call_official_sdk(
    *,
    api_key: str,
    chrom: str,
    pos: int,
    ref: str,
    alt: str,
    ontology_term: str,
    cell_state_id: str,
    win_start: int,
    win_end: int,
    positions: list[int],
    target_tss: Optional[int] = None,
    gene_start: Optional[int] = None,
    gene_end: Optional[int] = None,
    target_strand: Optional[str] = None,
    gene_symbol: Optional[str] = None,
    num_bins: int = 120,
) -> dict[str, Any]:
    """Synchronously invoke official alphagenome dna_client.predict_variant using pooled client."""
    from alphagenome.data import genome  # type: ignore

    dna_client, output_type = _import_dna_client_and_outputs()
    client = _get_or_create_dna_client(dna_client, api_key)

    var_sig = inspect.signature(genome.Variant)
    if "chromosome" in var_sig.parameters:
        variant = genome.Variant(
            chromosome=chrom,
            position=int(pos),
            reference_bases=ref,
            alternate_bases=alt,
        )
    else:
        variant = genome.Variant(chrom=chrom, position=int(pos), ref=ref, alt=alt)

    seq_len = getattr(dna_client, "SEQUENCE_LENGTH_1MB", 1_048_576)
    interval, iv_start, iv_end = _build_aligned_interval(
        genome,
        variant,
        chrom=chrom,
        win_start=win_start,
        win_end=win_end,
        seq_len=seq_len,
    )

    if output_type is None:
        output_type = getattr(client, "OutputType", None)

    desired_outputs: list[Any] = []
    if output_type is not None:
        for opt_name in ("RNA_SEQ", "ATAC", "DNASE", "CHIP_HISTONE"):
            opt = getattr(output_type, opt_name, None)
            if opt is not None and opt not in desired_outputs:
                desired_outputs.append(opt)

    resolved_cond = _resolve_supported_condition(client, dna_client, ontology_term, cell_state_id)
    pred_sig = inspect.signature(client.predict_variant)
    params = pred_sig.parameters

    kwargs: dict[str, Any] = {"interval": interval, "variant": variant}
    if desired_outputs and "requested_outputs" in params:
        kwargs["requested_outputs"] = desired_outputs
    if "condition" in params:
        kwargs["condition"] = resolved_cond
    elif "conditions" in params:
        kwargs["conditions"] = [resolved_cond]
    elif "ontology_terms" in params:
        kwargs["ontology_terms"] = [ontology_term]

    if "organism" in params and getattr(params["organism"], "default", inspect._empty) is inspect._empty:
        org = getattr(getattr(dna_client, "Organism", None), "HOMO_SAPIENS", None)
        if org is not None:
            kwargs["organism"] = org

    is_fallback_retry = False
    try:
        output = client.predict_variant(**kwargs)
    except Exception:
        is_fallback_retry = True
        if desired_outputs and "requested_outputs" in params:
            kwargs["requested_outputs"] = [desired_outputs[0]]
        if "ontology_terms" in params:
            kwargs["ontology_terms"] = ["UBERON:0000178"]
            resolved_cond = "UBERON:0000178 (fallback)"
        output = client.predict_variant(**kwargs)

    if isinstance(output, (list, tuple)) and output:
        output = output[0]

    ref_out = getattr(output, "reference", None)
    alt_out = getattr(output, "alternate", None)
    if ref_out is None or alt_out is None:
        raise RuntimeError("AlphaGenome SDK returned empty reference/alternate payload")

    rna_pair = _extract_track_pair(
        ref_out,
        alt_out,
        "rna_seq",
        num_bins=num_bins,
        strand_filter=target_strand,
        interval_start=iv_start,
        interval_end=iv_end,
        positions=positions,
    )
    atac_pair = _extract_track_pair(
        ref_out,
        alt_out,
        "atac",
        num_bins=num_bins,
        interval_start=iv_start,
        interval_end=iv_end,
        positions=positions,
    ) or _extract_track_pair(
        ref_out,
        alt_out,
        "dnase",
        num_bins=num_bins,
        interval_start=iv_start,
        interval_end=iv_end,
        positions=positions,
    )
    h3k27ac_pair = _extract_track_pair(
        ref_out,
        alt_out,
        "chip_histone",
        num_bins=num_bins,
        mark_filter="h3k27ac",
        interval_start=iv_start,
        interval_end=iv_end,
        positions=positions,
    )

    # Compute sdk_measured_log2_fc directly on unquantized high-resolution raw arrays
    measured_log2_fc: Optional[float] = None
    sdk_fc_source: Optional[str] = None

    if gene_start is not None and gene_end is not None and gene_end > gene_start:
        reg_start, reg_end = gene_start, gene_end
    elif target_tss is not None:
        reg_start, reg_end = max(iv_start, target_tss - 15_000), min(iv_end, target_tss + 15_000)
    else:
        reg_start, reg_end = max(iv_start, pos - 15_000), min(iv_end, pos + 15_000)

    raw_rna_fc = _compute_raw_region_log2_fc(
        getattr(ref_out, "rna_seq", None),
        getattr(alt_out, "rna_seq", None),
        interval_start=iv_start,
        interval_end=iv_end,
        region_start=reg_start,
        region_end=reg_end,
        strand_filter=target_strand,
    )
    if raw_rna_fc is not None:
        measured_log2_fc = raw_rna_fc
        sdk_fc_source = "rna_seq"
    else:
        sv_fc = score_variant_with_official_sdk(
            client,
            dna_client,
            interval=interval,
            variant=variant,
            resolved_cond=resolved_cond,
            ontology_term=ontology_term,
            gene_symbol=gene_symbol,
        )
        if sv_fc is not None:
            measured_log2_fc = sv_fc
            sdk_fc_source = "score_variant"
        else:
            atac_ref_td = getattr(ref_out, "atac", None) or getattr(ref_out, "dnase", None)
            atac_alt_td = getattr(alt_out, "atac", None) or getattr(alt_out, "dnase", None)
            raw_atac_fc = _compute_raw_region_log2_fc(
                atac_ref_td,
                atac_alt_td,
                interval_start=iv_start,
                interval_end=iv_end,
                region_start=max(iv_start, pos - 10_000),
                region_end=min(iv_end, pos + 10_000),
            )
            if raw_atac_fc is not None:
                measured_log2_fc = raw_atac_fc
                sdk_fc_source = "atac_seq"

    return {
        "ontology_term": str(resolved_cond),
        "rna_seq": rna_pair,
        "atac_seq": atac_pair,
        "h3k27ac": h3k27ac_pair,
        "measured_log2_fc": measured_log2_fc,
        "sdk_fc_source": sdk_fc_source,
        "is_fallback_retry": is_fallback_retry,
    }


def _sanitize_finite_list(values: list[Any], *, clamp_non_negative: bool = False) -> list[float]:
    out: list[float] = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.0
        if not math.isfinite(f):
            f = 0.0
        if clamp_non_negative and f < 0.0:
            f = 0.0
        out.append(round(f, 4))
    return out


def _merge_live_payload(
    base_prediction: dict[str, Any],
    live_payload: dict[str, Any],
    *,
    provenance: str,
    detail: str,
) -> dict[str, Any]:
    """Blend live or cached AlphaGenome SDK track outputs onto base prediction with full consistency."""
    merged = dict(base_prediction)
    tracks = dict(merged.get("tracks", {}))
    num_bins = len(tracks.get("positions", [])) or 120

    for track_key in ("rna_seq", "atac_seq", "h3k27ac"):
        sdk_track = live_payload.get(track_key)
        if (
            isinstance(sdk_track, dict)
            and len(sdk_track.get("ref", [])) == num_bins
            and len(sdk_track.get("alt", [])) == num_bins
        ):
            ref_vals = _sanitize_finite_list(sdk_track["ref"], clamp_non_negative=True)
            alt_vals = _sanitize_finite_list(sdk_track["alt"], clamp_non_negative=True)
            if max(alt_vals or [0.0]) > 0.0 or max(ref_vals or [0.0]) > 0.0:
                delta_vals = [round(a - r, 4) for a, r in zip(alt_vals, ref_vals)]
                tracks[track_key] = {"ref": ref_vals, "alt": alt_vals, "delta": delta_vals}

    merged["tracks"] = tracks
    merged["data_provenance"] = provenance
    merged["provenance_detail"] = detail
    if provenance in ("live_api", "cached_live"):
        merged["inference_mode"] = "cloud_api"

    sdk_fc = live_payload.get("measured_log2_fc")
    if isinstance(sdk_fc, (int, float)) and math.isfinite(float(sdk_fc)):
        clean_fc = round(float(sdk_fc), 4)
        merged["sdk_measured_log2_fc"] = clean_fc
        merged["sdk_fc_source"] = live_payload.get("sdk_fc_source") or "rna_seq"

        # For non-benchmark custom queries, synchronize target_gene, primary cell_state_effects & summary
        if not merged.get("case_id") and abs(clean_fc) > 0.05 and isinstance(merged.get("target_gene"), dict):
            tg = dict(merged["target_gene"])
            new_dir = "upregulation" if clean_fc >= 0 else "downregulation"
            tg["log2_fc"] = clean_fc
            tg["direction"] = new_dir
            merged["target_gene"] = tg

            if isinstance(merged.get("cell_state_effects"), list):
                synced_effects: list[dict[str, Any]] = []
                for cs in merged["cell_state_effects"]:
                    item = dict(cs)
                    if item.get("is_primary"):
                        item["log2_fc"] = clean_fc
                        item["direction"] = new_dir
                        ref_e = max(0.05, float(item.get("ref_expr", 2.0)))
                        item["alt_expr"] = round(ref_e * (2.0 ** clean_fc), 3)
                    synced_effects.append(item)
                merged["cell_state_effects"] = synced_effects

            if isinstance(merged.get("summary"), dict):
                summ = dict(merged["summary"])
                var_id = merged.get("variant", {}).get("variant_id", "")
                cs_label = merged.get("primary_cell_state", {}).get("label", "")
                dir_zh = "上調 (upregulation)" if new_dir == "upregulation" else "下調 (downregulation)"
                summ["headline"] = (
                    f"AlphaGenome SDK 實測變異 {var_id} 於 {cs_label} 驅動 "
                    f"{tg.get('symbol', '')} {dir_zh} ({clean_fc:+.2f} log2FC)"
                )
                merged["summary"] = summ

    return merged


def enrich_prediction_with_live_sdk(
    base_prediction: dict[str, Any],
    *,
    api_key: Optional[str],
    mode: str,
    timeout_sec: float = 18.0,
) -> dict[str, Any]:
    """Enrich prediction with cached or live official AlphaGenome SDK tracks using single-flight dedup."""
    result = dict(base_prediction)
    if mode != "cloud_api" or not is_valid_google_api_key(api_key):
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = (
            "高擬真 AlphaGenome 2 生物物理模擬引擎 (Biophysical Sim)"
        )
        return result

    variant = result.get("variant", {})
    chrom = str(variant.get("chrom", "chr21"))
    pos = int(variant.get("pos", 39099950))
    ref = str(variant.get("ref", "T"))
    alt = str(variant.get("alt", "C"))
    primary_state = str(result.get("primary_cell_state", {}).get("cell_state_id", "Inflammatory_Macrophage"))
    dual_meta = CELL_STATE_ONTOLOGY_DUAL.get(primary_state, {})
    ontology_term = dual_meta.get("uberon") or CELL_STATE_ONTOLOGY_MAP.get(primary_state, "UBERON:0000178")
    cl_term = dual_meta.get("cl", "")

    window = result.get("window", {})
    win_start = int(window.get("start", max(1, pos - 500_000)))
    win_end = int(window.get("end", win_start + 1_000_000))
    positions = list(result.get("tracks", {}).get("positions", []))
    num_bins = len(positions) or 120

    target_gene = result.get("target_gene", {})
    target_tss = target_gene.get("tss")
    target_strand = target_gene.get("strand")
    gene_symbol = str(target_gene.get("symbol", ""))
    gene_start: Optional[int] = None
    gene_end: Optional[int] = None
    for g in result.get("genes_in_window", []):
        if isinstance(g, dict) and g.get("is_target"):
            gene_start = int(g["start"])
            gene_end = int(g["end"])
            break

    cache_key = (
        f"ag2_live_v3:{chrom}:{pos}:{ref}:{alt}:{primary_state}:{ontology_term}:{win_start}:{win_end}:{num_bins}"
    )
    try:
        cached = get_cached_api_response(cache_key)
    except Exception:
        cached = None

    if cached is not None and cached.get("is_live"):
        cached_payload = cached["payload"]
        resolved_label = cached_payload.get("ontology_term") or ontology_term
        return _merge_live_payload(
            result,
            cached_payload,
            provenance="cached_live",
            detail=f"命中持久化真實推論快取 (Cached Live AlphaGenome API · {resolved_label})",
        )

    if not is_alphagenome_sdk_installed():
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = (
            "未偵測到 alphagenome Python SDK，目前使用高擬真生物物理模擬引擎 (Cloud Hybrid Fallback)"
        )
        return result

    # Single-flight deduplication: concurrent misses for same cache_key attach to one Future
    is_owner = False
    with _INFLIGHT_LOCK:
        existing_future = _INFLIGHT_FUTURES.get(cache_key)
        if existing_future is not None and not existing_future.done():
            future = existing_future
        else:
            future = _SDK_EXECUTOR.submit(
                _call_official_sdk,
                api_key=api_key or "",
                chrom=chrom,
                pos=pos,
                ref=ref,
                alt=alt,
                ontology_term=ontology_term,
                cell_state_id=primary_state,
                win_start=win_start,
                win_end=win_end,
                positions=positions,
                target_tss=int(target_tss) if target_tss is not None else None,
                gene_start=gene_start,
                gene_end=gene_end,
                target_strand=str(target_strand) if target_strand else None,
                gene_symbol=gene_symbol or None,
                num_bins=num_bins,
            )
            _INFLIGHT_FUTURES[cache_key] = future
            is_owner = True

    try:
        live_payload = future.result(timeout=timeout_sec)
        is_fallback_retry = bool(live_payload.get("is_fallback_retry"))
        if is_owner:
            ttl_hours = _FALLBACK_RETRY_TTL_HOURS if is_fallback_retry else _SDK_CACHE_TTL_HOURS
            try:
                set_cached_api_response(
                    cache_key,
                    source="alphagenome_live_sdk",
                    payload=live_payload,
                    gene_symbol=gene_symbol,
                    is_live=True,
                    ttl_hours=ttl_hours,
                )
            except Exception:
                pass
        resolved_label = live_payload.get("ontology_term") or (cl_term or ontology_term)
        cache_note = "降級重試短效快取 300s" if is_fallback_retry else "已寫入持久化快取"
        return _merge_live_payload(
            result,
            live_payload,
            provenance="live_api",
            detail=f"即時 AlphaGenome Official SDK 推論完成 ({resolved_label} · {cache_note})",
        )
    except FuturesTimeout:
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = (
            f"AlphaGenome Cloud API 連線逾時 ({timeout_sec:.0f}s)，已自動切換至高擬真模擬引擎"
        )
        return result
    except Exception as exc:
        err_msg = str(exc).splitlines()[0][:140]
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = (
            f"AlphaGenome Cloud API 回退保護 ({err_msg})，已安全切換至高擬真模擬引擎"
        )
        return result
    finally:
        if is_owner:
            with _INFLIGHT_LOCK:
                if _INFLIGHT_FUTURES.get(cache_key) is future:
                    _INFLIGHT_FUTURES.pop(cache_key, None)


def _parse_ism_matrix(raw_scores: Any, expected_len: int) -> Optional[list[dict[str, float]]]:
    """Parse score_ism_variants() output into per-position {A,C,G,T} score dicts, or None if invalid."""
    if raw_scores is None:
        return None
    candidate = raw_scores[0] if isinstance(raw_scores, (list, tuple)) and raw_scores else raw_scores
    matrix = getattr(candidate, "X", None)
    if matrix is None:
        matrix = getattr(candidate, "values", candidate)
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except Exception:
        return None

    if arr.ndim != 2:
        return None
    if arr.shape == (4, expected_len) and expected_len != 4:
        arr = arr.T
    if arr.shape != (expected_len, 4):
        return None

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(np.abs(arr))) <= 1e-9:
        return None

    parsed: list[dict[str, float]] = []
    for row in arr:
        parsed.append(
            {
                "A": round(float(row[0]), 4),
                "C": round(float(row[1]), 4),
                "G": round(float(row[2]), 4),
                "T": round(float(row[3]), 4),
            }
        )
    return parsed


def _call_official_ism_sdk(
    *,
    api_key: str,
    chrom: str,
    pos: int,
    window_bp: int,
    ontology_term: str,
    cell_state_id: str,
) -> Optional[dict[str, Any]]:
    """Invoke score_ism_variants() and extract concrete (L, 4) nucleotide attribution matrix."""
    from alphagenome.data import genome  # type: ignore

    dna_client, _ = _import_dna_client_and_outputs()
    client = _get_or_create_dna_client(dna_client, api_key)

    score_ism_fn = getattr(client, "score_ism_variants", None)
    if not callable(score_ism_fn):
        return None

    half = max(5, int(window_bp) // 2)
    expected_len = 2 * half + 1
    seq_len = getattr(dna_client, "SEQUENCE_LENGTH_100KB", 131_072)
    interval_cls = getattr(genome, "Interval", None)
    if interval_cls is None:
        return None

    sig = inspect.signature(interval_cls)
    if "chromosome" in sig.parameters:
        outer = interval_cls(chromosome=chrom, start=max(0, pos - seq_len // 2), end=max(seq_len, pos + seq_len // 2))
        ism_iv = interval_cls(chromosome=chrom, start=max(0, pos - half), end=pos + half + 1)
    else:
        outer = interval_cls(chrom, max(0, pos - seq_len // 2), max(seq_len, pos + seq_len // 2))
        ism_iv = interval_cls(chrom, max(0, pos - half), pos + half + 1)

    resolved_cond = _resolve_supported_condition(client, dna_client, ontology_term, cell_state_id)
    ism_sig = inspect.signature(score_ism_fn)
    kwargs: dict[str, Any] = {}
    if "interval" in ism_sig.parameters:
        kwargs["interval"] = outer
    if "ism_interval" in ism_sig.parameters:
        kwargs["ism_interval"] = ism_iv
    if "condition" in ism_sig.parameters:
        kwargs["condition"] = resolved_cond
    elif "ontology_terms" in ism_sig.parameters:
        kwargs["ontology_terms"] = [ontology_term]

    raw_scores = score_ism_fn(**kwargs)
    parsed_scores = _parse_ism_matrix(raw_scores, expected_len)
    if not parsed_scores:
        return None
    return {"ontology_term": str(resolved_cond), "position_scores": parsed_scores}


def _apply_live_ism_scores(result: dict[str, Any], position_scores: list[dict[str, float]]) -> bool:
    """Apply parsed live SDK ISM scores onto sequence_window; return True only if valid non-zero scores applied."""
    seq_window = result.get("sequence_window")
    if not isinstance(seq_window, list) or len(seq_window) != len(position_scores):
        return False

    updated: list[dict[str, Any]] = []
    any_nonzero = False
    for pos_entry, live_scores in zip(seq_window, position_scores):
        item = dict(pos_entry)
        ref_b = str(item.get("ref_base", "A"))
        cleaned = {
            base: 0.0 if base == ref_b else round(float(live_scores.get(base, 0.0)), 4)
            for base in ("A", "C", "G", "T")
        }
        max_abs = round(max(abs(v) for v in cleaned.values()), 4)
        if max_abs > 1e-6:
            any_nonzero = True
        item["scores"] = cleaned
        item["max_abs_score"] = max_abs
        updated.append(item)

    if not any_nonzero:
        return False
    result["sequence_window"] = updated
    return True


def enrich_ism_with_live_sdk(
    base_ism: dict[str, Any],
    *,
    api_key: Optional[str],
    mode: str,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Enrich ISM result with real score_ism_variants() matrix; never mislabel simulated scores as live_api."""
    result = dict(base_ism)
    if mode != "cloud_api" or not is_valid_google_api_key(api_key):
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = "高擬真 AlphaGenome 2 生物物理 ISM 模擬引擎 (Biophysical Sim)"
        return result

    if not is_alphagenome_sdk_installed():
        result["data_provenance"] = "simulated"
        result["provenance_detail"] = (
            "未偵測到 alphagenome Python SDK，ISM 鹼基歸因使用高擬真生物物理模擬引擎 (Cloud Hybrid Fallback)"
        )
        return result

    chrom = str(result.get("chrom", "chr21"))
    pos = int(result.get("pos", 39099950))
    window_bp = int(result.get("window_bp", 50))
    cell_state_id = str(result.get("cell_state_id", "Inflammatory_Macrophage"))
    ontology_term = CELL_STATE_ONTOLOGY_DUAL.get(cell_state_id, {}).get("uberon", "UBERON:0000178")
    cache_key = f"ag2_ism_v2:{chrom}:{pos}:{window_bp}:{cell_state_id}:{ontology_term}"

    try:
        cached = get_cached_api_response(cache_key)
    except Exception:
        cached = None

    if cached is not None and cached.get("is_live"):
        pos_scores = cached["payload"].get("position_scores")
        if isinstance(pos_scores, list) and _apply_live_ism_scores(result, pos_scores):
            resolved_label = cached["payload"].get("ontology_term", ontology_term)
            result["data_provenance"] = "cached_live"
            result["provenance_detail"] = f"命中持久化 ISM 真實推論快取 ({resolved_label})"
            result["inference_mode"] = "cloud_api"
            return result

    try:
        future = _SDK_EXECUTOR.submit(
            _call_official_ism_sdk,
            api_key=api_key or "",
            chrom=chrom,
            pos=pos,
            window_bp=window_bp,
            ontology_term=ontology_term,
            cell_state_id=cell_state_id,
        )
        ism_live = future.result(timeout=timeout_sec)
        if ism_live and isinstance(ism_live.get("position_scores"), list):
            if _apply_live_ism_scores(result, ism_live["position_scores"]):
                try:
                    set_cached_api_response(
                        cache_key,
                        source="alphagenome_live_ism",
                        payload=ism_live,
                        gene_symbol=str(result.get("gene_symbol", "")),
                        is_live=True,
                        ttl_hours=_SDK_CACHE_TTL_HOURS,
                    )
                except Exception:
                    pass
                result["data_provenance"] = "live_api"
                result["provenance_detail"] = (
                    f"即時 AlphaGenome Official SDK ISM 掃描完成 ({ism_live.get('ontology_term', ontology_term)})"
                )
                result["inference_mode"] = "cloud_api"
                return result
    except Exception:
        pass

    result["data_provenance"] = "simulated"
    result["provenance_detail"] = "AlphaGenome SDK ISM 端點未回傳可解析之非零分數矩陣，已安全維持高擬真模擬引擎"
    return result
