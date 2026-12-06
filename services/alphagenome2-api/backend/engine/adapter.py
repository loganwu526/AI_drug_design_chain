"""Hybrid AlphaGenome 2 inference adapter coordinating Simulation, Cloud API, and Local JAX modes."""

from __future__ import annotations

import csv
import io
import math
import os
import re
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from backend.engine.benchmark_cases import (
    BENCHMARK_CASES,
    CELL_STATE_ATLAS,
    CELL_STATE_BY_ID,
    CURATED_GENE_LOCI,
    GENE_TO_CASE_ID,
    RSID_TO_CASE_ID,
    RSID_TO_CURATED_GENE,
    compute_atlas_cosine_similarities,
)
from backend.engine.ism_engine import (
    build_motif_specs,
    simulate_perturbation,
    synthesize_ism_window,
)
from backend.engine.live_sdk import (
    _SDK_EXECUTOR,
    enrich_ism_with_live_sdk,
    enrich_prediction_with_live_sdk,
    is_alphagenome_sdk_installed,
    is_valid_google_api_key,
)
from backend.engine.local_jax import (
    LocalJaxBridge,
    is_jax_available,
    validate_checkpoint_path,
)
from backend.engine.schemas import (
    BenchmarkCaseSummary,
    EngineConfig,
    HaplotypeResponse,
    ISMResponse,
    ScRNAConditionRequest,
    ScRNAConditionResponse,
    VariantCompareResponse,
    VariantPredictionResponse,
    VariantQuery,
)
from backend.engine.simulation_engine import (
    BASES,
    CHROM_LIST,
    WINDOW_SIZE,
    normalize_base,
    normalize_chrom,
    parse_variant_string,
    seed_float,
    seed_int,
    synthesize_cell_state_effects,
    synthesize_e2g_links,
    synthesize_tracks,
)


_DEFAULT_API_KEY: Optional[str] = None
_ENV_FILE_PATH = Path(__file__).resolve().parents[2] / ".env"


def is_public_readonly_config() -> bool:
    """Return True when deployed in public hosted mode where server config is locked."""
    return os.getenv("ALPHAGENOME_PUBLIC_READONLY_CONFIG", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from workspace .env into os.environ if not already set."""
    if not _ENV_FILE_PATH.exists():
        return
    try:
        for raw_line in _ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            clean_key = key.strip()
            clean_val = val.strip().strip('"').strip("'")
            if clean_key and clean_key not in os.environ:
                os.environ[clean_key] = clean_val
    except OSError:
        pass


_load_dotenv_if_present()


def _mask_secret(secret: Optional[str]) -> Optional[str]:
    """Mask API key for safe display in configuration responses."""
    if not secret:
        return None
    clean = secret.strip()
    if len(clean) <= 6:
        return "*" * len(clean)
    return f"{clean[:3]}****{clean[-4:]}"


def _sanitize_tracks_finite(prediction: dict[str, Any]) -> dict[str, Any]:
    """Ensure all numeric track vectors and sdk_measured_log2_fc are finite JSON-safe floats."""
    tracks = prediction.get("tracks")
    if isinstance(tracks, dict):
        for key in ("rna_seq", "atac_seq", "h3k27ac"):
            mod = tracks.get(key)
            if isinstance(mod, dict):
                for sub in ("ref", "alt", "delta"):
                    vec = mod.get(sub)
                    if isinstance(vec, list):
                        mod[sub] = [
                            round(float(v), 4) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0
                            for v in vec
                        ]
    sdk_fc = prediction.get("sdk_measured_log2_fc")
    if sdk_fc is not None and not (isinstance(sdk_fc, (int, float)) and math.isfinite(float(sdk_fc))):
        prediction["sdk_measured_log2_fc"] = None
    return prediction


class AlphaGenome2Adapter:
    """Unified multi-modal inference adapter for AlphaGenome 2."""

    def __init__(self) -> None:
        _load_dotenv_if_present()
        self._lock = Lock()
        self._api_key: Optional[str] = (
            os.getenv("ALPHA_GENOME_API_KEY")
            or os.getenv("ALPHAGENOME_API_KEY")
            or _DEFAULT_API_KEY
        )
        env_mode = (os.getenv("ALPHA_GENOME_DEFAULT_MODE") or "").strip().lower()
        if env_mode in {"simulation", "cloud_api", "local_jax"}:
            self._mode: str = env_mode
        elif self._api_key and self._api_key.strip():
            self._mode = "cloud_api"
        else:
            self._mode = "simulation"
        self._vertex_project: Optional[str] = (
            os.getenv("ALPHA_GENOME_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT") or None
        )
        self._jax_checkpoint_path: Optional[str] = (
            os.getenv("ALPHA_GENOME_JAX_CHECKPOINT") or None
        )
        # Cached once at startup to avoid repeated disk find_spec I/O inside request lock
        self._sdk_available: bool = is_alphagenome_sdk_installed()
        self._jax_available: bool = is_jax_available()
        self._local_jax_bridge = LocalJaxBridge(self._jax_checkpoint_path)

    @staticmethod
    def _is_valid_google_ag_key(api_key: Optional[str]) -> bool:
        return is_valid_google_api_key(api_key)

    def _compute_runtime_status(self) -> tuple[str, bool, str]:
        """Pure in-memory runtime mode & status evaluation (no network or disk find_spec inside lock)."""
        if self._mode == "simulation":
            return (
                "simulation",
                False,
                "高擬真 AlphaGenome 2 生物物理模擬引擎就緒 (開箱即用 / Simulation)",
            )

        if self._mode == "cloud_api":
            has_key = bool(self._api_key and self._api_key.strip())
            masked = _mask_secret(self._api_key) or "****"
            is_google_key = self._is_valid_google_ag_key(self._api_key)

            if self._sdk_available and has_key:
                return (
                    "cloud_api",
                    False,
                    f"AlphaGenome 2 Cloud API (alphagenome.models.v2) 已就緒 ({masked})",
                )

            if is_google_key:
                return (
                    "cloud_api",
                    False,
                    f"AlphaGenome 2 Cloud API 已啟用並綁定金鑰 ({masked}) · Cloud Hybrid Bridge 協同推論就緒",
                )

            missing_parts: list[str] = []
            if not self._sdk_available:
                missing_parts.append("未安裝 alphagenome 套件")
            if not has_key:
                missing_parts.append("缺少 ALPHA_GENOME_API_KEY")
            elif not is_google_key:
                missing_parts.append("未提供有效 Google AlphaGenome API 金鑰")
            reason = "、".join(missing_parts)
            return (
                "simulation",
                True,
                f"Cloud API 條件未滿足 ({reason})，已優雅降級使用高擬真生物物理模擬引擎",
            )

        # local_jax
        ckpt_valid = validate_checkpoint_path(self._jax_checkpoint_path)
        if self._jax_available and ckpt_valid:
            return (
                "local_jax",
                False,
                f"Local JAX 本地權重模式已就緒 ({self._jax_checkpoint_path})",
            )

        missing_jax: list[str] = []
        if not self._jax_available:
            missing_jax.append("未安裝 JAX/Flax 執行環境")
        if not ckpt_valid:
            missing_jax.append("未指定或找不到有效 JAX 權重路徑")
        return (
            "simulation",
            True,
            f"Local JAX 模式條件未滿足 ({'、'.join(missing_jax)})，已優雅降級使用模擬引擎",
        )

    def get_config(self) -> dict[str, Any]:
        """Return current inference engine configuration and runtime status."""
        with self._lock:
            effective_mode, degraded, status_msg = self._compute_runtime_status()
            cfg = EngineConfig(
                mode=self._mode,  # type: ignore[arg-type]
                effective_mode=effective_mode,  # type: ignore[arg-type]
                api_key_configured=bool(self._api_key and self._api_key.strip()),
                api_key_masked=_mask_secret(self._api_key),
                vertex_project=self._vertex_project,
                jax_checkpoint_path=self._jax_checkpoint_path,
                sdk_available=self._sdk_available,
                jax_available=self._jax_available,
                degraded=degraded,
                config_locked=is_public_readonly_config(),
                status_message=status_msg,
            )
            return cfg.model_dump()

    def update_config(
        self,
        mode: Optional[str] = None,
        api_key: Optional[str] = None,
        vertex_project: Optional[str] = None,
        jax_checkpoint_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Hot-switch inference mode or credentials and return updated EngineConfig."""
        with self._lock:
            if mode is not None:
                normalized_mode = mode.strip().lower()
                if normalized_mode not in {"simulation", "cloud_api", "local_jax"}:
                    raise ValueError(
                        f"Unsupported inference mode '{mode}'. Choose simulation, cloud_api, or local_jax."
                    )
                self._mode = normalized_mode

            if api_key is not None:
                cleaned_key = api_key.strip()
                self._api_key = cleaned_key if cleaned_key else None

            if vertex_project is not None:
                cleaned_proj = vertex_project.strip()
                self._vertex_project = cleaned_proj if cleaned_proj else None

            if jax_checkpoint_path is not None:
                cleaned_ckpt = jax_checkpoint_path.strip()
                self._jax_checkpoint_path = cleaned_ckpt if cleaned_ckpt else None
                self._local_jax_bridge = LocalJaxBridge(self._jax_checkpoint_path)

        return self.get_config()

    def list_benchmark_cases(self) -> list[dict[str, Any]]:
        """Return summary metadata for all 4 curated disease benchmark cases."""
        summaries: list[dict[str, Any]] = []
        for case_id, case in BENCHMARK_CASES.items():
            primary_state = CELL_STATE_BY_ID[case["primary_cell_state_id"]]
            var = case["variant"]
            gene = case["target_gene"]
            item = BenchmarkCaseSummary(
                case_id=case_id,
                title=case["title"],
                disease=case["disease"],
                gene_symbol=gene["symbol"],
                variant_id=var["variant_id"],
                rsid=var["rsid"],
                chrom=var["chrom"],
                pos=var["pos"],
                ref=var["ref"],
                alt=var["alt"],
                primary_cell_state_id=primary_state["cell_state_id"],
                primary_cell_state_label=primary_state["label"],
                tissue=primary_state["tissue"],
                direction=gene["direction"],
                log2_fc=gene["log2_fc"],
                causal_prob=gene["causal_prob"],
                headline=case["summary"]["headline"],
            )
            summaries.append(item.model_dump())
        return summaries

    def _maybe_enrich_live(
        self,
        prediction: dict[str, Any],
        *,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Enrich prediction with live/cached AlphaGenome SDK or Local JAX outputs and sanitize."""
        with self._lock:
            has_override = bool(override_api_key and override_api_key.strip())
            effective_key = (override_api_key or "").strip() or self._api_key
            effective_mode = "cloud_api" if has_override else self._mode
            local_jax_bridge = self._local_jax_bridge

        if effective_mode == "local_jax" and local_jax_bridge.is_ready:
            enriched = local_jax_bridge.enrich_prediction(prediction)
        else:
            enriched = enrich_prediction_with_live_sdk(
                prediction,
                api_key=effective_key,
                mode=effective_mode,
            )

        # Ensure inference_mode and data_provenance stay semantically aligned
        if enriched.get("data_provenance") in ("live_api", "cached_live"):
            enriched["inference_mode"] = "cloud_api"
        return _sanitize_tracks_finite(enriched)

    def get_benchmark_case(
        self,
        case_id: str,
        *,
        cell_state_id: Optional[str] = None,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return full 1 Mb multi-modal prediction payload for a named benchmark case."""
        if case_id not in BENCHMARK_CASES:
            raise KeyError(f"Unknown benchmark case_id: {case_id}")
        base = self._build_benchmark_prediction(case_id, cell_state_id=cell_state_id)
        return self._maybe_enrich_live(base, override_api_key=override_api_key)

    def predict_variant(
        self,
        query: dict[str, Any] | VariantQuery | str,
        *,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Predict 1 Mb multi-modal regulatory tracks, E2G links, and 24 cell states."""
        base = self._predict_variant_base(query)
        return self._maybe_enrich_live(base, override_api_key=override_api_key)

    def _predict_variant_base(self, query: dict[str, Any] | VariantQuery | str) -> dict[str, Any]:
        """Generate base multi-modal prediction prior to live SDK enrichment."""
        if isinstance(query, str):
            q = VariantQuery(query=query)
        elif isinstance(query, VariantQuery):
            q = query
        elif isinstance(query, dict):
            q = VariantQuery.model_validate(query)
        else:
            raise TypeError("query must be a dict, VariantQuery, or str")

        if q.case_id and q.case_id in BENCHMARK_CASES:
            return self._build_benchmark_prediction(q.case_id, cell_state_id=q.cell_state_id)

        raw_text = (q.query or "").strip()
        if raw_text:
            if raw_text in BENCHMARK_CASES:
                return self._build_benchmark_prediction(raw_text, cell_state_id=q.cell_state_id)

            lower_text = raw_text.lower()
            if lower_text in RSID_TO_CASE_ID:
                return self._build_benchmark_prediction(
                    RSID_TO_CASE_ID[lower_text], cell_state_id=q.cell_state_id
                )

            upper_text = raw_text.upper()
            if upper_text in GENE_TO_CASE_ID and not (q.chrom and q.pos):
                return self._build_benchmark_prediction(
                    GENE_TO_CASE_ID[upper_text], cell_state_id=q.cell_state_id
                )

            parsed = parse_variant_string(raw_text)
            if parsed is not None:
                matched_case = self._match_benchmark_by_locus(parsed["chrom"], parsed["pos"])
                if matched_case and not q.gene_symbol:
                    return self._build_benchmark_prediction(
                        matched_case, cell_state_id=q.cell_state_id
                    )
                return self._build_custom_prediction(
                    chrom=parsed["chrom"],
                    pos=parsed["pos"],
                    ref=parsed["ref"],
                    alt=parsed["alt"],
                    rsid=q.rsid,
                    gene_symbol=q.gene_symbol,
                    cell_state_id=q.cell_state_id,
                    disease=q.disease,
                )

            if lower_text in RSID_TO_CURATED_GENE:
                gene_key = RSID_TO_CURATED_GENE[lower_text]
                return self._build_curated_gene_prediction(gene_key, q.cell_state_id, q.disease)

            if upper_text in CURATED_GENE_LOCI:
                return self._build_curated_gene_prediction(upper_text, q.cell_state_id, q.disease)

            if re.match(r"^rs\d+$", lower_text):
                return self._build_custom_prediction(
                    rsid=lower_text,
                    gene_symbol=q.gene_symbol,
                    cell_state_id=q.cell_state_id,
                    disease=q.disease,
                )

            clean_symbol = re.sub(r"[^A-Za-z0-9_\-]", "", upper_text) or "TARGET1"
            return self._build_custom_prediction(
                gene_symbol=clean_symbol,
                chrom=q.chrom,
                pos=q.pos,
                ref=q.ref,
                alt=q.alt,
                rsid=q.rsid,
                cell_state_id=q.cell_state_id,
                disease=q.disease,
            )

        if q.rsid:
            rs_lower = q.rsid.strip().lower()
            if rs_lower in RSID_TO_CASE_ID:
                return self._build_benchmark_prediction(
                    RSID_TO_CASE_ID[rs_lower], cell_state_id=q.cell_state_id
                )
            if rs_lower in RSID_TO_CURATED_GENE and not (q.chrom and q.pos):
                return self._build_curated_gene_prediction(
                    RSID_TO_CURATED_GENE[rs_lower], q.cell_state_id, q.disease
                )

        if q.variant_id:
            parsed_vid = parse_variant_string(q.variant_id)
            if parsed_vid:
                matched_case = self._match_benchmark_by_locus(parsed_vid["chrom"], parsed_vid["pos"])
                if matched_case and not q.gene_symbol:
                    return self._build_benchmark_prediction(
                        matched_case, cell_state_id=q.cell_state_id
                    )
                return self._build_custom_prediction(
                    chrom=parsed_vid["chrom"],
                    pos=parsed_vid["pos"],
                    ref=parsed_vid["ref"],
                    alt=parsed_vid["alt"],
                    rsid=q.rsid,
                    gene_symbol=q.gene_symbol,
                    cell_state_id=q.cell_state_id,
                    disease=q.disease,
                )

        if q.chrom and q.pos:
            norm_chrom = normalize_chrom(q.chrom)
            matched_case = self._match_benchmark_by_locus(norm_chrom, int(q.pos))
            if matched_case and (
                not q.gene_symbol
                or q.gene_symbol.upper() == BENCHMARK_CASES[matched_case]["target_gene"]["symbol"]
            ):
                return self._build_benchmark_prediction(
                    matched_case, cell_state_id=q.cell_state_id
                )
            return self._build_custom_prediction(
                chrom=norm_chrom,
                pos=int(q.pos),
                ref=q.ref,
                alt=q.alt,
                rsid=q.rsid,
                gene_symbol=q.gene_symbol,
                cell_state_id=q.cell_state_id,
                disease=q.disease,
            )

        if q.gene_symbol:
            gs = q.gene_symbol.strip().upper()
            if gs in GENE_TO_CASE_ID:
                return self._build_benchmark_prediction(
                    GENE_TO_CASE_ID[gs], cell_state_id=q.cell_state_id
                )
            if gs in CURATED_GENE_LOCI:
                return self._build_curated_gene_prediction(gs, q.cell_state_id, q.disease)
            return self._build_custom_prediction(
                gene_symbol=gs,
                rsid=q.rsid,
                cell_state_id=q.cell_state_id,
                disease=q.disease,
            )

        return self._build_benchmark_prediction("case_ibd_ets2", cell_state_id=q.cell_state_id)

    @staticmethod
    def _match_benchmark_by_locus(chrom: str, pos: int) -> Optional[str]:
        norm_c = normalize_chrom(chrom)
        for case_id, case in BENCHMARK_CASES.items():
            var = case["variant"]
            if var["chrom"] == norm_c and abs(var["pos"] - pos) <= 2:
                return case_id
        return None

    def _active_inference_label(self) -> tuple[str, str]:
        with self._lock:
            effective_mode, _, status_msg = self._compute_runtime_status()
            return effective_mode, status_msg

    def _build_benchmark_prediction(
        self,
        case_id: str,
        cell_state_id: Optional[str] = None,
    ) -> dict[str, Any]:
        case = BENCHMARK_CASES[case_id]
        effective_mode, status_msg = self._active_inference_label()
        var = case["variant"]
        gene = case["target_gene"]
        canonical_primary_id = case["primary_cell_state_id"]
        active_state_id = (
            cell_state_id if cell_state_id and cell_state_id in CELL_STATE_BY_ID else canonical_primary_id
        )
        active_state = CELL_STATE_BY_ID[active_state_id]

        window_center = case.get("window_center", var["pos"])
        win_start = max(1, window_center - (WINDOW_SIZE // 2))
        win_end = win_start + WINDOW_SIZE

        genes_in_window = [
            {
                **g,
                "is_target": g["symbol"] == gene["symbol"],
            }
            for g in case["genes_in_window"]
        ]

        cell_state_effects = synthesize_cell_state_effects(
            seed_key=f"{case_id}:cells",
            primary_cell_state_id=canonical_primary_id,
            primary_log2_fc=gene["log2_fc"],
            primary_causal_prob=gene["causal_prob"],
            primary_direction=gene["direction"],
            related_states=case.get("related_states", {}),
            active_override_state_id=active_state_id,
        )

        active_effect = next(
            (cs for cs in cell_state_effects if cs["cell_state_id"] == active_state_id),
            None,
        )
        track_log2_fc = active_effect["log2_fc"] if active_effect else gene["log2_fc"]
        track_direction = active_effect["direction"] if active_effect else gene["direction"]
        track_causal_prob = active_effect["causal_prob"] if active_effect else gene["causal_prob"]

        tracks = synthesize_tracks(
            seed_key=f"{case_id}:{var['variant_id']}:{active_state_id}",
            win_start=win_start,
            win_end=win_end,
            variant_pos=var["pos"],
            target_tss=gene["tss"],
            gene_start=gene["gene_start"],
            gene_end=gene["gene_end"],
            direction=track_direction,
            log2_fc=track_log2_fc,
            genes_in_window=genes_in_window,
        )

        e2g_links = synthesize_e2g_links(
            seed_key=f"{case_id}:e2g:{active_state_id}",
            variant_pos=var["pos"],
            target_gene=gene,
            genes_in_window=genes_in_window,
            primary_cell_state_id=active_state_id,
            direction=track_direction,
            log2_fc=track_log2_fc,
            causal_prob=track_causal_prob,
        )

        summary_payload = dict(case["summary"])
        if active_state_id != canonical_primary_id:
            dir_zh = "上調 (upregulation)" if track_direction == "upregulation" else "下調 (downregulation)"
            summary_payload["headline"] = (
                f"於切換狀態 {active_state['label']} 中，變異 {var['rsid'] or var['variant_id']} "
                f"驅動 {gene['symbol']} {dir_zh} ({track_log2_fc:+.2f} log2FC，因果機率 {track_causal_prob:.2f})"
            )

        payload = {
            "case_id": case_id,
            "title": case["title"],
            "disease": case["disease"],
            "inference_mode": effective_mode,
            "mode_status": status_msg,
            "variant": var,
            "window": {
                "chrom": var["chrom"],
                "start": win_start,
                "end": win_end,
                "window_size": WINDOW_SIZE,
            },
            "target_gene": {
                "symbol": gene["symbol"],
                "ensembl_id": gene["ensembl_id"],
                "tss": gene["tss"],
                "strand": gene["strand"],
                "biotype": gene["biotype"],
                "direction": track_direction,
                "log2_fc": track_log2_fc,
                "causal_prob": track_causal_prob,
            },
            "primary_cell_state": {
                "cell_state_id": active_state["cell_state_id"],
                "label": active_state["label"],
                "tissue": active_state["tissue"],
                "lineage": active_state["lineage"],
            },
            "tracks": tracks,
            "genes_in_window": genes_in_window,
            "e2g_links": e2g_links,
            "cell_state_effects": cell_state_effects,
            "summary": summary_payload,
        }
        return VariantPredictionResponse.model_validate(payload).model_dump()

    def _build_curated_gene_prediction(
        self,
        gene_symbol: str,
        cell_state_id: Optional[str] = None,
        disease: Optional[str] = None,
    ) -> dict[str, Any]:
        info = CURATED_GENE_LOCI[gene_symbol]
        dvar = info["default_variant"]
        chosen_state_id = (
            cell_state_id if cell_state_id in CELL_STATE_BY_ID else info["primary_cell_state_id"]
        )
        return self._build_custom_prediction(
            chrom=info["chrom"],
            pos=dvar["pos"],
            ref=dvar["ref"],
            alt=dvar["alt"],
            rsid=dvar["rsid"],
            consequence=dvar["consequence"],
            gene_symbol=info["symbol"],
            ensembl_id=info["ensembl_id"],
            tss=info["tss"],
            gene_start=info["gene_start"],
            gene_end=info["gene_end"],
            strand=info["strand"],
            nearby_genes=info["nearby_genes"],
            cell_state_id=chosen_state_id,
            disease=disease or info["disease"],
            fixed_direction=info["direction"],
            fixed_log2_fc=info["log2_fc"],
            fixed_causal_prob=info["causal_prob"],
        )

    def _build_custom_prediction(
        self,
        chrom: Optional[str] = None,
        pos: Optional[int] = None,
        ref: Optional[str] = None,
        alt: Optional[str] = None,
        rsid: Optional[str] = None,
        consequence: Optional[str] = None,
        gene_symbol: Optional[str] = None,
        ensembl_id: Optional[str] = None,
        tss: Optional[int] = None,
        gene_start: Optional[int] = None,
        gene_end: Optional[int] = None,
        strand: Optional[str] = None,
        nearby_genes: Optional[list[dict[str, Any]]] = None,
        cell_state_id: Optional[str] = None,
        disease: Optional[str] = None,
        fixed_direction: Optional[str] = None,
        fixed_log2_fc: Optional[float] = None,
        fixed_causal_prob: Optional[float] = None,
    ) -> dict[str, Any]:
        """Deterministically synthesize a biologically structured 1 Mb prediction for any gene or variant."""
        effective_mode, status_msg = self._active_inference_label()

        resolved_symbol = (gene_symbol or "").strip().upper()
        if resolved_symbol and resolved_symbol in CURATED_GENE_LOCI and not chrom and not pos:
            return self._build_curated_gene_prediction(resolved_symbol, cell_state_id, disease)

        seed_base = f"{resolved_symbol}:{chrom or ''}:{pos or ''}:{rsid or ''}"

        if not resolved_symbol:
            if rsid and rsid.lower() in RSID_TO_CURATED_GENE:
                resolved_symbol = RSID_TO_CURATED_GENE[rsid.lower()]
            else:
                resolved_symbol = f"LOC{seed_int(seed_base + ':sym', 100000, 999999)}"

        curated = CURATED_GENE_LOCI.get(resolved_symbol)
        resolved_chrom = normalize_chrom(
            chrom or (curated["chrom"] if curated else CHROM_LIST[seed_int(seed_base + ":chr", 0, 21)])
        )
        resolved_pos = max(
            1,
            int(
                pos
                or (
                    curated["default_variant"]["pos"]
                    if curated
                    else seed_int(seed_base + ":pos", 12_000_000, 98_000_000)
                )
            ),
        )
        resolved_ref = normalize_base(
            ref or (curated["default_variant"]["ref"] if curated else BASES[seed_int(seed_base + ":ref", 0, 3)])
        )
        default_alt = BASES[(BASES.index(resolved_ref) + 1) % 4]
        resolved_alt = normalize_base(
            alt or (curated["default_variant"]["alt"] if curated else default_alt),
            default_alt,
        )
        if resolved_alt == resolved_ref:
            resolved_alt = BASES[(BASES.index(resolved_ref) + 2) % 4]

        variant_id = f"{resolved_chrom}:{resolved_pos}:{resolved_ref}:{resolved_alt}"
        resolved_rsid = rsid or (curated["default_variant"]["rsid"] if curated else None)
        resolved_consequence = consequence or (
            curated["default_variant"]["consequence"] if curated else "cis_regulatory_enhancer_variant"
        )

        if tss is not None and gene_start is not None and gene_end is not None:
            resolved_tss = tss
            g_start = gene_start
            g_end = gene_end
            resolved_strand = strand or "+"
        elif curated is not None and abs(resolved_pos - curated["tss"]) < 450_000:
            resolved_tss = curated["tss"]
            g_start = curated["gene_start"]
            g_end = curated["gene_end"]
            resolved_strand = curated["strand"]
        else:
            offset_dir = -1 if seed_int(seed_base + ":dir_off", 0, 1) == 0 else 1
            dist = seed_int(seed_base + ":dist", 24_000, 140_000)
            resolved_strand = "+" if offset_dir == -1 else "-"
            body_len = seed_int(seed_base + ":len", 18_000, 68_000)
            if resolved_strand == "+":
                resolved_tss = max(100_000, resolved_pos - dist)
                g_start = resolved_tss
                g_end = resolved_tss + body_len
            else:
                resolved_tss = resolved_pos + dist
                g_end = resolved_tss
                g_start = max(50_000, resolved_tss - body_len)

        resolved_ensembl = ensembl_id or (
            curated["ensembl_id"]
            if curated
            else f"ENSG00000{seed_int(resolved_symbol + ':ens', 100000, 999999)}"
        )

        midpoint = (resolved_pos + resolved_tss) // 2
        win_start = max(1, midpoint - (WINDOW_SIZE // 2))
        win_end = win_start + WINDOW_SIZE

        if cell_state_id and cell_state_id in CELL_STATE_BY_ID:
            primary_state_id = cell_state_id
        elif curated:
            primary_state_id = curated["primary_cell_state_id"]
        else:
            primary_state_id = CELL_STATE_ATLAS[seed_int(seed_base + ":cell", 0, len(CELL_STATE_ATLAS) - 1)][
                "cell_state_id"
            ]
        primary_state = CELL_STATE_BY_ID[primary_state_id]

        if fixed_direction and fixed_log2_fc is not None and fixed_causal_prob is not None:
            direction = fixed_direction
            log2_fc = fixed_log2_fc
            causal_prob = fixed_causal_prob
        else:
            is_up = seed_float(seed_base + ":sign", 0.0, 1.0) >= 0.35
            direction = "upregulation" if is_up else "downregulation"
            mag = round(seed_float(seed_base + ":mag", 1.15, 2.55), 2)
            log2_fc = mag if is_up else -mag
            causal_prob = round(seed_float(seed_base + ":prob", 0.78, 0.94), 2)

        target_gene_entry = {
            "symbol": resolved_symbol,
            "ensembl_id": resolved_ensembl,
            "start": g_start,
            "end": g_end,
            "tss": resolved_tss,
            "strand": resolved_strand,
            "is_target": True,
        }
        genes_in_window: list[dict[str, Any]] = [target_gene_entry]
        if nearby_genes:
            for ng in nearby_genes:
                if win_start <= ng["tss"] <= win_end:
                    genes_in_window.append({**ng, "is_target": False})
        else:
            bystander_offsets = [-340_000, -185_000, 195_000, 355_000]
            for idx, boff in enumerate(bystander_offsets):
                b_start = max(win_start + 10_000, min(win_end - 40_000, midpoint + boff))
                if abs(b_start - resolved_tss) < 45_000:
                    continue
                b_len = seed_int(f"{seed_base}:blen:{idx}", 15_000, 42_000)
                b_strand = "+" if idx % 2 == 0 else "-"
                b_tss = b_start if b_strand == "+" else b_start + b_len
                genes_in_window.append(
                    {
                        "symbol": f"{resolved_symbol[:3]}N{idx + 1}",
                        "ensembl_id": f"ENSG00000{seed_int(seed_base + f':bens:{idx}', 100000, 999999)}",
                        "start": b_start,
                        "end": b_start + b_len,
                        "tss": b_tss,
                        "strand": b_strand,
                        "is_target": False,
                    }
                )
        genes_in_window.sort(key=lambda item: item["start"])

        tracks = synthesize_tracks(
            seed_key=f"{seed_base}:{variant_id}:{primary_state_id}",
            win_start=win_start,
            win_end=win_end,
            variant_pos=resolved_pos,
            target_tss=resolved_tss,
            gene_start=g_start,
            gene_end=g_end,
            direction=direction,
            log2_fc=log2_fc,
            genes_in_window=genes_in_window,
        )

        e2g_links = synthesize_e2g_links(
            seed_key=f"{seed_base}:e2g:{primary_state_id}",
            variant_pos=resolved_pos,
            target_gene={"symbol": resolved_symbol, "tss": resolved_tss},
            genes_in_window=genes_in_window,
            primary_cell_state_id=primary_state_id,
            direction=direction,
            log2_fc=log2_fc,
            causal_prob=causal_prob,
        )

        related_states: dict[str, float] = {}
        for cs in CELL_STATE_ATLAS:
            if cs["cell_state_id"] != primary_state_id and cs["lineage"] == primary_state["lineage"]:
                related_states[cs["cell_state_id"]] = round(log2_fc * 0.48, 2)

        cell_state_effects = synthesize_cell_state_effects(
            seed_key=f"{seed_base}:cells",
            primary_cell_state_id=primary_state_id,
            primary_log2_fc=log2_fc,
            primary_causal_prob=causal_prob,
            primary_direction=direction,
            related_states=related_states,
        )

        resolved_disease = disease or (curated["disease"] if curated else "Complex Immune / Genetic Trait")
        dir_zh = "上調 (upregulation)" if direction == "upregulation" else "下調 (downregulation)"
        action_zh = (
            "推薦評估小分子抑制劑、PROTAC 降解劑或 CRISPRi 增強子沉默策略；避免使用激動劑。"
            if direction == "upregulation"
            else "推薦評估小分子穩定劑/激動劑、CRISPRa 活化或 mRNA 補充療法；禁忌使用抑制劑。"
        )
        title = f"{resolved_symbol} ({variant_id}) — {primary_state['label']} 基因組調控分析"
        headline = (
            f"風險變異 {variant_id} 於 {primary_state['label']} 中驅動 {resolved_symbol} {dir_zh} ({log2_fc:+.2f} log2FC)"
        )
        mechanism = (
            f"AlphaGenome 2 序列模型預測變異 {resolved_chrom}:{resolved_pos} {resolved_ref}>{resolved_alt} "
            f"改變順式調控增強子活性並透過 E2G 染色質交互作用調節 {resolved_symbol} (TSS {resolved_tss:,}) 轉錄。"
        )

        payload = {
            "case_id": None,
            "title": title,
            "disease": resolved_disease,
            "inference_mode": effective_mode,
            "mode_status": status_msg,
            "variant": {
                "variant_id": variant_id,
                "chrom": resolved_chrom,
                "pos": resolved_pos,
                "ref": resolved_ref,
                "alt": resolved_alt,
                "rsid": resolved_rsid,
                "consequence": resolved_consequence,
            },
            "window": {
                "chrom": resolved_chrom,
                "start": win_start,
                "end": win_end,
                "window_size": WINDOW_SIZE,
            },
            "target_gene": {
                "symbol": resolved_symbol,
                "ensembl_id": resolved_ensembl,
                "tss": resolved_tss,
                "strand": resolved_strand,
                "biotype": "protein_coding",
                "direction": direction,
                "log2_fc": log2_fc,
                "causal_prob": causal_prob,
            },
            "primary_cell_state": {
                "cell_state_id": primary_state["cell_state_id"],
                "label": primary_state["label"],
                "tissue": primary_state["tissue"],
                "lineage": primary_state["lineage"],
            },
            "tracks": tracks,
            "genes_in_window": genes_in_window,
            "e2g_links": e2g_links,
            "cell_state_effects": cell_state_effects,
            "summary": {
                "headline": headline,
                "mechanism": mechanism,
                "recommended_action": action_zh,
                "confidence": causal_prob,
            },
        }
        return VariantPredictionResponse.model_validate(payload).model_dump()

    def run_ism_and_perturbation(
        self,
        variant_id: Optional[str] = None,
        chrom: Optional[str] = None,
        pos: Optional[int] = None,
        ref: Optional[str] = None,
        alt: Optional[str] = None,
        gene_symbol: str = "ETS2",
        cell_state_id: str = "Inflammatory_Macrophage",
        intervention_type: str = "CRISPRi",
        window_bp: int = 50,
        *,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run ±25 bp In Silico Mutagenesis (ISM), TF motif scanning, and CRISPRi/a rescue simulation."""
        effective_mode, _ = self._active_inference_label()
        norm_gene = (gene_symbol or "ETS2").strip().upper()

        # Use _predict_variant_base (NOT predict_variant) so coordinate lookup never triggers 18s live SDK
        if chrom is None or pos is None or ref is None or alt is None:
            seed_query: dict[str, Any] = {"gene_symbol": norm_gene}
            if variant_id:
                seed_query["variant_id"] = variant_id
            if chrom:
                seed_query["chrom"] = chrom
            if pos is not None:
                seed_query["pos"] = pos
            if ref:
                seed_query["ref"] = ref
            if alt:
                seed_query["alt"] = alt
            resolved_seed = self._predict_variant_base(seed_query)["variant"]
            chrom = chrom or resolved_seed["chrom"]
            pos = pos if pos is not None else int(resolved_seed["pos"])
            ref = ref or resolved_seed["ref"]
            alt = alt or resolved_seed["alt"]

        norm_chrom = normalize_chrom(chrom)
        norm_ref = normalize_base(ref, "T")
        norm_alt = normalize_base(alt, "C" if norm_ref != "C" else "T")
        resolved_vid = variant_id or f"{norm_chrom}:{pos}:{norm_ref}:{norm_alt}"
        resolved_cell = cell_state_id if cell_state_id in CELL_STATE_BY_ID else "Inflammatory_Macrophage"

        matched_case_id = self._match_benchmark_by_locus(norm_chrom, pos) or GENE_TO_CASE_ID.get(norm_gene)
        if matched_case_id and norm_gene == BENCHMARK_CASES[matched_case_id]["target_gene"]["symbol"]:
            case = BENCHMARK_CASES[matched_case_id]
            direction = case["target_gene"]["direction"]
            log2_fc = case["target_gene"]["log2_fc"]
            motif_specs = case["motifs"]
            nearby_genes = [g for g in case["genes_in_window"] if g["symbol"] != norm_gene]
        else:
            pred = self._predict_variant_base(
                {
                    "chrom": norm_chrom,
                    "pos": pos,
                    "ref": norm_ref,
                    "alt": norm_alt,
                    "gene_symbol": norm_gene,
                    "cell_state_id": resolved_cell,
                }
            )
            direction = pred["target_gene"]["direction"]
            log2_fc = pred["target_gene"]["log2_fc"]
            nearby_genes = [g for g in pred["genes_in_window"] if not g["is_target"]]
            motif_names = (
                CURATED_GENE_LOCI[norm_gene]["motifs"]
                if norm_gene in CURATED_GENE_LOCI
                else ["PU.1", "NF-kB", "CTCF", "AP-1"]
            )
            motif_specs = build_motif_specs(norm_gene, direction, motif_names)

        sequence_window, motif_hits = synthesize_ism_window(
            resolved_vid=resolved_vid,
            pos=pos,
            norm_ref=norm_ref,
            norm_alt=norm_alt,
            direction=direction,
            log2_fc=log2_fc,
            motif_specs=motif_specs,
            window_bp=window_bp,
        )

        perturbation_result = simulate_perturbation(
            seed_key=f"{resolved_vid}:{norm_gene}:{resolved_cell}",
            norm_gene=norm_gene,
            variant_pos=pos,
            direction=direction,
            log2_fc=log2_fc,
            intervention_type=intervention_type,
            nearby_genes=nearby_genes,
        )

        payload = {
            "variant_id": resolved_vid,
            "chrom": norm_chrom,
            "pos": pos,
            "ref": norm_ref,
            "alt": norm_alt,
            "gene_symbol": norm_gene,
            "cell_state_id": resolved_cell,
            "intervention_type": intervention_type,
            "window_bp": window_bp,
            "inference_mode": effective_mode,
            "sequence_window": sequence_window,
            "motif_hits": motif_hits,
            "perturbation_result": perturbation_result,
        }

        with self._lock:
            eff_key = (override_api_key or "").strip() or self._api_key
            eff_mode = "cloud_api" if (override_api_key and override_api_key.strip()) else self._mode
        enriched = enrich_ism_with_live_sdk(payload, api_key=eff_key, mode=eff_mode)
        return ISMResponse.model_validate(enriched).model_dump()

    def condition_custom_scrna(
        self,
        payload: dict[str, Any] | ScRNAConditionRequest,
        *,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Condition variant regulatory prediction on a custom few-shot scRNA-seq profile, CSV, or .h5ad."""
        req = (
            payload
            if isinstance(payload, ScRNAConditionRequest)
            else ScRNAConditionRequest.model_validate(payload)
        )
        effective_mode, _ = self._active_inference_label()

        parsed_markers = self._parse_scrna_markers(
            csv_text=req.csv_text,
            marker_expression=req.marker_expression,
            tissue=req.tissue,
        )

        # Vectorized cosine similarity using precomputed 24x28 NumPy matrix & shared-marker subset
        raw_sims, matched_marker_count = compute_atlas_cosine_similarities(parsed_markers)

        variant_query_payload: dict[str, Any] = {"gene_symbol": req.gene_symbol}
        if req.chrom:
            variant_query_payload["chrom"] = req.chrom
        if req.pos is not None:
            variant_query_payload["pos"] = req.pos
        if req.ref:
            variant_query_payload["ref"] = req.ref
        if req.alt:
            variant_query_payload["alt"] = req.alt

        # Use _predict_variant_base so atlas projection never triggers unintended default-state live SDK
        base_pred = self._predict_variant_base(variant_query_payload)
        resolved_var = base_pred["variant"]
        effects_by_id = {
            item["cell_state_id"]: item for item in base_pred["cell_state_effects"]
        }

        scored_states: list[dict[str, Any]] = []
        for cs, sim in zip(CELL_STATE_ATLAS, raw_sims):
            if req.tissue and req.tissue.strip().lower() in cs["tissue"].lower():
                sim = min(0.999, round(sim + 0.03, 4))
            eff = effects_by_id[cs["cell_state_id"]]
            scored_states.append(
                {
                    "cell_state_id": cs["cell_state_id"],
                    "label": cs["label"],
                    "tissue": cs["tissue"],
                    "lineage": cs["lineage"],
                    "cosine_similarity": sim,
                    "umap_x": cs["umap_x"],
                    "umap_y": cs["umap_y"],
                    "reference_log2_fc": eff["log2_fc"],
                }
            )

        scored_states.sort(key=lambda item: item["cosine_similarity"], reverse=True)
        top_matches = scored_states[:5]

        sims = [max(0.0, m["cosine_similarity"]) for m in top_matches]
        weights = [math.exp(s * 8.0) for s in sims]
        total_w = sum(weights) or 1.0
        proj_x = round(sum(m["umap_x"] * w for m, w in zip(top_matches, weights)) / total_w, 3)
        proj_y = round(sum(m["umap_y"] * w for m, w in zip(top_matches, weights)) / total_w, 3)

        top3 = top_matches[:3]
        w3 = [math.exp(max(0.0, m["cosine_similarity"]) * 10.0) for m in top3]
        sum_w3 = sum(w3) or 1.0

        pred_ref = sum(effects_by_id[m["cell_state_id"]]["ref_expr"] * w for m, w in zip(top3, w3)) / sum_w3
        pred_alt = sum(effects_by_id[m["cell_state_id"]]["alt_expr"] * w for m, w in zip(top3, w3)) / sum_w3
        pred_atac = sum(effects_by_id[m["cell_state_id"]]["atac_delta"] * w for m, w in zip(top3, w3)) / sum_w3
        pred_prob = sum(effects_by_id[m["cell_state_id"]]["causal_prob"] * w for m, w in zip(top3, w3)) / sum_w3
        pred_lfc = math.log2(max(pred_alt, 0.05) / max(pred_ref, 0.05))
        pred_dir = "upregulation" if pred_lfc >= 0 else "downregulation"

        closest = scored_states[0]
        data_provenance = "simulated"
        provenance_detail = "高擬真 AlphaGenome 2 生物物理單細胞條件化引擎 (Biophysical Sim)"

        # When official SDK is installed + cloud_api active, condition live SDK on matched closest_state_id
        with self._lock:
            eff_key = (override_api_key or "").strip() or self._api_key
            eff_mode = "cloud_api" if (override_api_key and override_api_key.strip()) else self._mode
            sdk_installed = self._sdk_available

        if sdk_installed and eff_mode == "cloud_api" and self._is_valid_google_ag_key(eff_key):
            cond_pred = self._predict_variant_base(
                {**variant_query_payload, "cell_state_id": closest["cell_state_id"]}
            )
            enriched_cond = enrich_prediction_with_live_sdk(
                cond_pred,
                api_key=eff_key,
                mode=eff_mode,
            )
            data_provenance = enriched_cond.get("data_provenance", "simulated")
            provenance_detail = enriched_cond.get("provenance_detail", provenance_detail)
            sdk_fc = enriched_cond.get("sdk_measured_log2_fc")
            if data_provenance in ("live_api", "cached_live"):
                effective_mode = "cloud_api"
                if isinstance(sdk_fc, (int, float)) and math.isfinite(float(sdk_fc)):
                    pred_lfc = round(0.5 * pred_lfc + 0.5 * float(sdk_fc), 4)
                    pred_alt = round(pred_ref * (2.0 ** pred_lfc), 3)
                    pred_dir = "upregulation" if pred_lfc >= 0 else "downregulation"

        direction_zh = "上調" if pred_dir == "upregulation" else "下調"
        interp = (
            f"自訂單細胞圖譜「{req.profile_name}」與參考狀態 {closest['label']} 餘弦相似度最高 "
            f"(cos={closest['cosine_similarity']:.3f}，共同比對 {matched_marker_count} 個標記基因)，"
            f"AlphaGenome 2 Few-Shot 條件化預測目標基因 {req.gene_symbol.upper()} 呈現 "
            f"{direction_zh} ({pred_lfc:+.2f} log2FC，因果機率 {pred_prob:.2f})。"
        )

        response_payload = {
            "profile_name": req.profile_name,
            "tissue": req.tissue,
            "gene_symbol": req.gene_symbol.upper(),
            "inference_mode": effective_mode,
            "data_provenance": data_provenance,
            "provenance_detail": provenance_detail,
            "matched_marker_count": matched_marker_count,
            "variant": {
                "variant_id": resolved_var["variant_id"],
                "chrom": resolved_var["chrom"],
                "pos": resolved_var["pos"],
                "ref": resolved_var["ref"],
                "alt": resolved_var["alt"],
            },
            "parsed_markers": parsed_markers,
            "projected_umap": {"umap_x": proj_x, "umap_y": proj_y},
            "matched_reference_states": scored_states,
            "predicted_target_effect": {
                "gene_symbol": req.gene_symbol.upper(),
                "profile_name": req.profile_name,
                "tissue": req.tissue,
                "ref_expr": round(pred_ref, 3),
                "alt_expr": round(pred_alt, 3),
                "log2_fc": round(pred_lfc, 4),
                "atac_delta": round(pred_atac, 3),
                "causal_prob": round(min(0.99, max(0.01, pred_prob)), 4),
                "direction": pred_dir,
                "closest_state_id": closest["cell_state_id"],
                "closest_state_label": closest["label"],
                "top_similarity": closest["cosine_similarity"],
                "interpretation": interp,
            },
        }
        return ScRNAConditionResponse.model_validate(response_payload).model_dump()

    def compare_variants(
        self,
        queries: list[dict[str, Any] | VariantQuery | str],
        *,
        cell_state_id: Optional[str] = None,
        override_api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run side-by-side fine-mapping comparison across multiple candidate variants."""
        if not queries:
            raise ValueError("queries must contain at least one variant query")

        raw_items: list[dict[str, Any]] = []
        for q in queries[:20]:
            if isinstance(q, str):
                q_dict: dict[str, Any] = {"query": q}
            elif isinstance(q, VariantQuery):
                q_dict = q.model_dump(exclude_none=True)
            else:
                q_dict = dict(q)
            if cell_state_id and not q_dict.get("cell_state_id"):
                q_dict["cell_state_id"] = cell_state_id

            pred = self.predict_variant(q_dict, override_api_key=override_api_key)
            var = pred["variant"]
            tg = pred["target_gene"]
            raw_items.append(
                {
                    "variant_id": var["variant_id"],
                    "gene_symbol": tg["symbol"],
                    "chrom": var["chrom"],
                    "pos": var["pos"],
                    "ref": var["ref"],
                    "alt": var["alt"],
                    "primary_cell_state_id": pred["primary_cell_state"]["cell_state_id"],
                    "direction": tg["direction"],
                    "log2_fc": tg["log2_fc"],
                    "causal_prob": tg["causal_prob"],
                    "data_provenance": pred.get("data_provenance", "simulated"),
                    "sdk_measured_log2_fc": pred.get("sdk_measured_log2_fc"),
                    "headline": pred["summary"]["headline"],
                }
            )

        raw_items.sort(key=lambda x: (x["causal_prob"], abs(x["log2_fc"])), reverse=True)
        ranked_items = [{**item, "rank": idx + 1} for idx, item in enumerate(raw_items)]
        top = ranked_items[0]
        summary = (
            f"共比較 {len(ranked_items)} 個候選變異，最高因果優先變異為 {top['variant_id']} "
            f"（目標基因 {top['gene_symbol']}，log2FC={top['log2_fc']:+.2f}，因果機率 {top['causal_prob']:.2f}）。"
        )
        return VariantCompareResponse.model_validate(
            {
                "items": ranked_items,
                "top_causal_variant_id": top["variant_id"],
                "summary": summary,
            }
        ).model_dump()

    def predict_haplotype(
        self,
        variants: list[dict[str, Any] | VariantQuery | str],
        *,
        gene_symbol: Optional[str] = None,
        cell_state_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Estimate combined cis-regulatory effect and pairwise epistasis across a multi-variant haplotype."""
        if len(variants) < 2:
            raise ValueError("predict_haplotype requires at least 2 variants")

        preds: list[dict[str, Any]] = []
        for v in variants[:10]:
            if isinstance(v, str):
                q_dict: dict[str, Any] = {"query": v}
            elif isinstance(v, VariantQuery):
                q_dict = v.model_dump(exclude_none=True)
            else:
                q_dict = dict(v)
            if gene_symbol and not q_dict.get("gene_symbol"):
                q_dict["gene_symbol"] = gene_symbol
            if cell_state_id and not q_dict.get("cell_state_id"):
                q_dict["cell_state_id"] = cell_state_id
            preds.append(self._predict_variant_base(q_dict))

        resolved_gene = (gene_symbol or preds[0]["target_gene"]["symbol"]).upper()
        resolved_cell = (
            cell_state_id
            if cell_state_id in CELL_STATE_BY_ID
            else preds[0]["primary_cell_state"]["cell_state_id"]
        )
        variant_ids = [p["variant"]["variant_id"] for p in preds]
        indiv_fcs = [float(p["target_gene"]["log2_fc"]) for p in preds]
        additive_fc = round(sum(indiv_fcs), 4)

        # Pairwise distance-decayed cis-epistasis interaction model (stronger when variants sit in same enhancer)
        epistasis_sum = 0.0
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                vi, vj = preds[i]["variant"], preds[j]["variant"]
                if vi["chrom"] != vj["chrom"]:
                    continue
                dist_bp = abs(int(vi["pos"]) - int(vj["pos"]))
                coupling = math.exp(-dist_bp / 15_000.0)
                same_sign = (indiv_fcs[i] * indiv_fcs[j]) >= 0
                mag = math.sqrt(abs(indiv_fcs[i] * indiv_fcs[j]))
                if same_sign:
                    # Cooperative TF recruitment synergy (or sub-additive saturation when very close)
                    sign_dir = 1.0 if indiv_fcs[i] >= 0 else -1.0
                    epistasis_sum += sign_dir * 0.22 * coupling * mag
                else:
                    # Opposing variants partially buffer each other
                    epistasis_sum += -0.15 * coupling * mag

        epistasis_delta = round(max(-1.5, min(1.5, epistasis_sum)), 4)
        combined_fc = round(max(-4.5, min(4.5, additive_fc + epistasis_delta)), 4)
        combined_dir = "upregulation" if combined_fc >= 0 else "downregulation"

        # Independent noisy-OR causal probability bounded to [0.01, 0.99]
        not_causal = 1.0
        for p in preds:
            not_causal *= 1.0 - float(p["target_gene"]["causal_prob"])
        combined_prob = round(min(0.99, max(0.01, 1.0 - not_causal)), 4)

        if abs(epistasis_delta) < 0.08:
            interaction_type = "additive"
            inter_zh = "近線性疊加 (additive)"
        elif (epistasis_delta * additive_fc) > 0:
            interaction_type = "synergistic"
            inter_zh = "協同增強上位性 (synergistic cis-epistasis)"
        else:
            interaction_type = "antagonistic"
            inter_zh = "拮抗緩衝上位性 (antagonistic cis-epistasis)"

        interpretation = (
            f"單倍型組合 ({' + '.join(variant_ids)}) 於 {resolved_cell} 中對 {resolved_gene} 展現"
            f"{inter_zh}：線性加成 {additive_fc:+.2f}，順式交互增量 {epistasis_delta:+.2f}，"
            f"綜合預測 {combined_fc:+.2f} log2FC（因果機率 {combined_prob:.2f}）。"
        )

        return HaplotypeResponse.model_validate(
            {
                "gene_symbol": resolved_gene,
                "cell_state_id": resolved_cell,
                "variant_ids": variant_ids,
                "individual_log2_fcs": [round(x, 4) for x in indiv_fcs],
                "additive_log2_fc": additive_fc,
                "epistasis_delta": epistasis_delta,
                "combined_log2_fc": combined_fc,
                "combined_direction": combined_dir,
                "combined_causal_prob": combined_prob,
                "interaction_type": interaction_type,
                "interpretation": interpretation,
            }
        ).model_dump()

    def warm_benchmark_cache(self, *, override_api_key: Optional[str] = None) -> dict[str, Any]:
        """Non-blocking background warmup of all 4 benchmark cases into persistent SQLite cache."""
        with self._lock:
            eff_key = (override_api_key or "").strip() or self._api_key
            eff_mode = "cloud_api" if (override_api_key and override_api_key.strip()) else self._mode
            sdk_installed = self._sdk_available

        if eff_mode != "cloud_api" or not is_valid_google_api_key(eff_key) or not sdk_installed:
            return {
                "scheduled": False,
                "cases": [],
                "reason": "simulation_or_sdk_unavailable",
            }

        scheduled_cases = list(BENCHMARK_CASES.keys())

        def _warm_one(cid: str) -> None:
            try:
                self.get_benchmark_case(cid, override_api_key=eff_key)
            except Exception:
                pass

        for cid in scheduled_cases:
            _SDK_EXECUTOR.submit(_warm_one, cid)

        return {
            "scheduled": True,
            "cases": scheduled_cases,
            "reason": "submitted_to_background_executor",
        }

    @staticmethod
    def _parse_scrna_markers(
        csv_text: Optional[str],
        marker_expression: Optional[dict[str, float]],
        tissue: str,
    ) -> dict[str, float]:
        """Parse long or wide scRNA-seq CSV text and merge with explicit marker dictionary."""
        markers: dict[str, float] = {}

        if csv_text and csv_text.strip():
            raw_lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
            if raw_lines:
                sample = raw_lines[0]
                delimiter = "\t" if "\t" in sample else (";" if ";" in sample else ",")
                rows = list(csv.reader(io.StringIO("\n".join(raw_lines)), delimiter=delimiter))
                rows = [[cell.strip() for cell in row] for row in rows if any(c.strip() for c in row)]

                if rows:
                    first_row = rows[0]
                    is_header_wide = False
                    if len(rows) >= 2 and len(first_row) >= 2:
                        try:
                            numeric_count = 0
                            for cell in rows[1][1:]:
                                try:
                                    float(cell)
                                    numeric_count += 1
                                except ValueError:
                                    pass
                            first_col_is_num = False
                            try:
                                float(rows[1][0])
                                first_col_is_num = True
                            except ValueError:
                                pass
                            if numeric_count >= 1 and (len(first_row) > 2 or first_col_is_num):
                                is_header_wide = True
                        except IndexError:
                            pass

                    if is_header_wide:
                        headers = [h.upper() for h in first_row]
                        sums: dict[str, float] = {}
                        counts: dict[str, int] = {}
                        for data_row in rows[1:]:
                            for col_idx, header in enumerate(headers):
                                if col_idx >= len(data_row):
                                    continue
                                if header in {"CELL_ID", "BARCODE", "CELL", "ID", "SAMPLE", ""}:
                                    continue
                                try:
                                    val = float(data_row[col_idx])
                                    if math.isfinite(val):
                                        sums[header] = sums.get(header, 0.0) + val
                                        counts[header] = counts.get(header, 0) + 1
                                except ValueError:
                                    continue
                        for g_name, total in sums.items():
                            markers[g_name] = round(total / counts[g_name], 4)
                    else:
                        for row in rows:
                            if len(row) >= 2:
                                g_name = row[0].upper()
                                if g_name in {"GENE", "GENE_SYMBOL", "MARKER", "SYMBOL"}:
                                    continue
                                try:
                                    val = float(row[1])
                                    if math.isfinite(val):
                                        markers[g_name] = val
                                except ValueError:
                                    continue
                            elif len(row) == 1 and ("=" in row[0] or ":" in row[0]):
                                sep = "=" if "=" in row[0] else ":"
                                k, v = row[0].split(sep, 1)
                                try:
                                    val = float(v.strip())
                                    if math.isfinite(val):
                                        markers[k.strip().upper()] = val
                                except ValueError:
                                    continue

        if marker_expression:
            for k, v in marker_expression.items():
                val = float(v)
                if math.isfinite(val):
                    markers[str(k).strip().upper()] = val

        if not markers:
            t_lower = (tissue or "").lower()
            if "brain" in t_lower or "microglia" in t_lower:
                markers = {"APOE": 8.5, "TREM2": 8.2, "P2RY12": 4.2}
            elif "pancrea" in t_lower or "islet" in t_lower:
                markers = {"INS": 7.8, "MAFA": 6.4}
            elif "tumor" in t_lower or "lymph" in t_lower:
                markers = {"PDCD1": 8.6, "HAVCR2": 8.1, "TOX": 8.4}
            else:
                markers = {"SPP1": 8.2, "IL1B": 8.0, "CD14": 7.1, "TNF": 6.8}

        return markers


_ADAPTER_INSTANCE: Optional[AlphaGenome2Adapter] = None
_ADAPTER_LOCK = Lock()


def get_adapter() -> AlphaGenome2Adapter:
    """Return the process-wide AlphaGenome2Adapter singleton."""
    global _ADAPTER_INSTANCE
    if _ADAPTER_INSTANCE is None:
        with _ADAPTER_LOCK:
            if _ADAPTER_INSTANCE is None:
                _ADAPTER_INSTANCE = AlphaGenome2Adapter()
    return _ADAPTER_INSTANCE
