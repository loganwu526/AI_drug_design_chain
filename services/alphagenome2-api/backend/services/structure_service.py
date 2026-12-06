"""AlphaFold 3D protein structure retrieval, UniProt resolution, and druggable pocket annotation."""

from __future__ import annotations

import atexit
import base64
import math
import re
import threading
import time
from typing import Any, Optional
from urllib.parse import urlparse
import zlib

import httpx

from backend.db.storage import get_cached_api_response, set_cached_api_response

_STRUCT_CLIENT_LOCK = threading.Lock()
_STRUCT_HTTP_CLIENT: httpx.Client | None = None

_STRUCT_CIRCUIT_LOCK = threading.Lock()
_STRUCT_CIRCUITS: dict[str, tuple[int, float]] = {}
_STRUCT_CIRCUIT_THRESHOLD = 3
_STRUCT_CIRCUIT_OPEN_SEC = 60.0

_NEG_CACHE_TTL_HOURS = 0.25  # 15 minutes
_RES_RANGE_RE = re.compile(r"(\d+)\s*[-–]\s*[A-Za-z]?(\d+)")


def _get_struct_client() -> httpx.Client:
    global _STRUCT_HTTP_CLIENT
    with _STRUCT_CLIENT_LOCK:
        if _STRUCT_HTTP_CLIENT is None or _STRUCT_HTTP_CLIENT.is_closed:
            _STRUCT_HTTP_CLIENT = httpx.Client(
                timeout=httpx.Timeout(4.0, connect=2.5),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        return _STRUCT_HTTP_CLIENT


def close_http_clients() -> None:
    """Explicitly close structure HTTP connection pool (for FastAPI lifespan shutdown)."""
    global _STRUCT_HTTP_CLIENT
    with _STRUCT_CLIENT_LOCK:
        if _STRUCT_HTTP_CLIENT is not None and not _STRUCT_HTTP_CLIENT.is_closed:
            _STRUCT_HTTP_CLIENT.close()
        _STRUCT_HTTP_CLIENT = None


atexit.register(close_http_clients)


def _struct_get(url: str, *, params: Optional[dict[str, Any]] = None, timeout: Optional[float] = None) -> httpx.Response:
    host = urlparse(url).netloc.lower()
    now = time.monotonic()
    if host:
        with _STRUCT_CIRCUIT_LOCK:
            entry = _STRUCT_CIRCUITS.get(host)
            if entry is not None and entry[1] > now:
                raise httpx.ConnectError(f"Circuit breaker open for {host}")
    client = _get_struct_client()
    try:
        kwargs: dict[str, Any] = {}
        if params is not None:
            kwargs["params"] = params
        if timeout is not None:
            kwargs["timeout"] = timeout
        resp = client.get(url, **kwargs)
        if host:
            with _STRUCT_CIRCUIT_LOCK:
                if resp.status_code >= 500:
                    cnt, _ = _STRUCT_CIRCUITS.get(host, (0, 0.0))
                    cnt += 1
                    _STRUCT_CIRCUITS[host] = (cnt, now + _STRUCT_CIRCUIT_OPEN_SEC if cnt >= _STRUCT_CIRCUIT_THRESHOLD else 0.0)
                else:
                    _STRUCT_CIRCUITS.pop(host, None)
        return resp
    except (httpx.TimeoutException, httpx.HTTPError):
        if host:
            with _STRUCT_CIRCUIT_LOCK:
                cnt, _ = _STRUCT_CIRCUITS.get(host, (0, 0.0))
                cnt += 1
                _STRUCT_CIRCUITS[host] = (cnt, now + _STRUCT_CIRCUIT_OPEN_SEC if cnt >= _STRUCT_CIRCUIT_THRESHOLD else 0.0)
        raise

_CURATED_PROTEINS: dict[str, dict[str, Any]] = {
    "ETS2": {
        "uniprot_id": "P15036",
        "protein_name": "Protein C-ets-2",
        "length": 469,
        "mean_plddt": 78.4,
        "pocket_score": 68.0,
        "domains": [
            {"name": "Pointed (PNT) Domain", "start": 74, "end": 168, "druggability": "Moderate (PPI interface)"},
            {"name": "ETS DNA-Binding Domain", "start": 359, "end": 443, "druggability": "Challenging (PROTAC / Allosteric)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "R394-K412", "volume_a3": 340, "type": "DNA-binding cleft / PROTAC E3 degron site"},
            {"pocket_id": "P2", "residues": "L102-Y139", "volume_a3": 420, "type": "PNT oligomerization groove"},
        ],
    },
    "BIN1": {
        "uniprot_id": "O00499",
        "protein_name": "Myc box-dependent-interacting protein 1",
        "length": 593,
        "mean_plddt": 74.2,
        "pocket_score": 61.5,
        "domains": [
            {"name": "N-BAR Membrane-Curvature Domain", "start": 1, "end": 239, "druggability": "Moderate"},
            {"name": "SH3 Domain", "start": 521, "end": 593, "druggability": "High (Peptidomimetic / Allosteric)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "D536-W589", "volume_a3": 310, "type": "SH3 Tau/Dynamin binding pocket"},
        ],
    },
    "TCF7L2": {
        "uniprot_id": "Q9NQB0",
        "protein_name": "Transcription factor 7-like 2",
        "length": 619,
        "mean_plddt": 69.8,
        "pocket_score": 56.0,
        "domains": [
            {"name": "Beta-Catenin Binding Domain", "start": 1, "end": 53, "druggability": "PPI Interface"},
            {"name": "HMG Box DNA-Binding Domain", "start": 350, "end": 418, "druggability": "Low (Nuclear TF)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "L18-E45", "volume_a3": 290, "type": "Beta-catenin stabilization pocket"},
        ],
    },
    "TOX": {
        "uniprot_id": "O94900",
        "protein_name": "Thymocyte selection-associated HMG box protein",
        "length": 526,
        "mean_plddt": 71.6,
        "pocket_score": 62.0,
        "domains": [
            {"name": "HMG Box Domain", "start": 258, "end": 326, "druggability": "PROTAC / Epigenetic axis"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "K264-Y312", "volume_a3": 315, "type": "HMG minor-groove pocket"},
        ],
    },
    "PDCD1": {
        "uniprot_id": "Q15116",
        "protein_name": "Programmed cell death protein 1 (PD-1)",
        "length": 288,
        "mean_plddt": 84.5,
        "pocket_score": 92.0,
        "domains": [
            {"name": "Ig-like V-type Extracellular Domain", "start": 35, "end": 145, "druggability": "Very High (mAb / Small Molecule)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "Y68-E136", "volume_a3": 510, "type": "PD-L1 interaction ectodomain"},
        ],
    },
    "TREM2": {
        "uniprot_id": "Q9NZC2",
        "protein_name": "Triggering receptor expressed on myeloid cells 2",
        "length": 230,
        "mean_plddt": 85.1,
        "pocket_score": 88.0,
        "domains": [
            {"name": "Ig-like V-type Ectodomain", "start": 19, "end": 134, "druggability": "Very High (Agonist mAb / Stalk-stabilizer)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "R47-H157", "volume_a3": 465, "type": "Ligand-binding & ADAM10/17 cleavage stalk"},
        ],
    },
    "IL23R": {
        "uniprot_id": "Q5VWK5",
        "protein_name": "Interleukin-23 receptor",
        "length": 629,
        "mean_plddt": 81.2,
        "pocket_score": 89.5,
        "domains": [
            {"name": "Fibronectin Type-III Cytokine Ectodomain", "start": 24, "end": 325, "druggability": "Very High (Oral Peptide / mAb)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "W114-Y216", "volume_a3": 540, "type": "IL-23 p19 cytokine binding pocket"},
        ],
    },
    "NOD2": {
        "uniprot_id": "Q9HC29",
        "protein_name": "Nucleotide-binding oligomerization domain-containing protein 2",
        "length": 1040,
        "mean_plddt": 86.7,
        "pocket_score": 84.0,
        "domains": [
            {"name": "CARD1/2 Domains", "start": 28, "end": 220, "druggability": "Moderate"},
            {"name": "NACHT ATPase Domain", "start": 273, "end": 577, "druggability": "High (ATP-competitive / Allosteric)"},
            {"name": "Leucine-Rich Repeat (LRR)", "start": 744, "end": 1020, "druggability": "High (MDP sensing pocket)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "G284-D379", "volume_a3": 495, "type": "NACHT nucleotide-binding cleft"},
        ],
    },
    "APOE": {
        "uniprot_id": "P02649",
        "protein_name": "Apolipoprotein E",
        "length": 317,
        "mean_plddt": 87.9,
        "pocket_score": 76.0,
        "domains": [
            {"name": "LDL-Receptor Binding 4-Helix Bundle", "start": 44, "end": 185, "druggability": "High (Structure Corrector)"},
            {"name": "Lipid-Binding C-terminal Domain", "start": 225, "end": 299, "druggability": "Moderate"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "R61-E109", "volume_a3": 410, "type": "ApoE4 domain-interaction pocket"},
        ],
    },
    "PCSK9": {
        "uniprot_id": "Q8NBP7",
        "protein_name": "Proprotein convertase subtilisin/kexin type 9",
        "length": 692,
        "mean_plddt": 90.4,
        "pocket_score": 94.0,
        "domains": [
            {"name": "Peptidase S8 Catalytic Domain", "start": 153, "end": 449, "druggability": "Very High (mAb / siRNA / Oral Macrocycle)"},
            {"name": "EGF-A LDLR Interface", "start": 367, "end": 381, "druggability": "Very High"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "D367-F379", "volume_a3": 560, "type": "LDLR EGF-A binding surface"},
        ],
    },
    "TNF": {
        "uniprot_id": "P01375",
        "protein_name": "Tumor necrosis factor",
        "length": 233,
        "mean_plddt": 89.2,
        "pocket_score": 95.0,
        "domains": [
            {"name": "TNF Homotrimer Ectodomain", "start": 77, "end": 233, "druggability": "Very High (Approved mAb / Trimer Stabilizer)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "Y135-L196", "volume_a3": 580, "type": "Trimer center allosteric inhibitor pocket"},
        ],
    },
    "JAK1": {
        "uniprot_id": "P23458",
        "protein_name": "Tyrosine-protein kinase JAK1",
        "length": 1154,
        "mean_plddt": 88.6,
        "pocket_score": 96.5,
        "domains": [
            {"name": "FERM / SH2 Domain", "start": 34, "end": 544, "druggability": "Moderate"},
            {"name": "JH2 Pseudokinase Domain", "start": 583, "end": 855, "druggability": "High (Allosteric)"},
            {"name": "JH1 Catalytic Kinase Domain", "start": 875, "end": 1153, "druggability": "Very High (ATP-Pocket)"},
        ],
        "pockets": [
            {"pocket_id": "P1", "residues": "L881-D1021", "volume_a3": 610, "type": "JH1 ATP-competitive hinge pocket"},
        ],
    },
}


def _encode_pdb_cache_payload(pdb_text: str) -> dict[str, Any]:
    compressed = zlib.compress(pdb_text.encode("utf-8"), level=6)
    return {
        "pdb_zlib_b64": base64.b64encode(compressed).decode("ascii"),
        "encoding": "zlib+b64",
    }


def _decode_pdb_cache_payload(payload: dict[str, Any]) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    if payload.get("pdb_zlib_b64"):
        try:
            raw = base64.b64decode(str(payload["pdb_zlib_b64"]).encode("ascii"))
            return zlib.decompress(raw).decode("utf-8", errors="replace")
        except Exception:
            return None
    if payload.get("pdb_text"):
        return str(payload["pdb_text"])
    return None


def _parse_pdb_ca_residues(pdb_text: str) -> dict[int, tuple[float, float, float, float]]:
    """Parse primary-chain CA atom coordinates and B-factor (pLDDT), filtering altLoc/insertions."""
    per_chain: dict[str, dict[int, tuple[float, float, float, float]]] = {}
    first_chain: Optional[str] = None
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 66:
            continue
        if line[12:16].strip() != "CA":
            continue
        alt_loc = line[16]
        if alt_loc not in (" ", "A"):
            continue
        if line[26] != " ":
            continue
        chain_id = line[21].strip() or "A"
        if first_chain is None:
            first_chain = chain_id
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            bfactor = float(line[60:66].strip())
        except ValueError:
            continue
        chain_map = per_chain.setdefault(chain_id, {})
        if res_seq not in chain_map:
            chain_map[res_seq] = (x, y, z, bfactor)

    if not per_chain:
        return {}
    if "A" in per_chain:
        return per_chain["A"]
    return per_chain[first_chain] if first_chain in per_chain else next(iter(per_chain.values()))


def _split_contiguous_segments(sorted_ids: list[int], max_gap: int = 2) -> list[list[int]]:
    """Split residue numbers into contiguous polypeptide segments (avoiding missing loops)."""
    if not sorted_ids:
        return []
    segments: list[list[int]] = [[sorted_ids[0]]]
    for rid in sorted_ids[1:]:
        if rid - segments[-1][-1] <= max_gap:
            segments[-1].append(rid)
        else:
            segments.append([rid])
    return segments


def _infer_high_confidence_pocket(
    ca_residues: dict[int, tuple[float, float, float, float]],
) -> tuple[dict[str, Any], float]:
    """Identify highest-confidence contiguous structured segment from real PDB CA B-factors."""
    if not ca_residues:
        return (
            {
                "pocket_id": "P1",
                "residues": "Residues 88-142",
                "volume_a3": 360,
                "type": "Predicted surface cleft",
                "verified_in_pdb": False,
            },
            65.0,
        )

    sorted_ids = sorted(ca_residues.keys())
    segments = _split_contiguous_segments(sorted_ids, max_gap=2)
    longest_seg = max(segments, key=len)
    window = min(35, max(8, len(longest_seg) // 4))

    best_mean = -1.0
    best_slice = longest_seg[: min(window, len(longest_seg))]
    for seg in segments:
        seg_win = min(window, len(seg))
        if seg_win < 4:
            continue
        for i in range(0, len(seg) - seg_win + 1):
            chunk = seg[i : i + seg_win]
            mean_b = sum(ca_residues[r][3] for r in chunk) / len(chunk)
            if mean_b > best_mean:
                best_mean = mean_b
                best_slice = chunk

    if best_mean < 0.0:
        best_mean = sum(ca_residues[r][3] for r in best_slice) / len(best_slice)

    cx = sum(ca_residues[r][0] for r in best_slice) / len(best_slice)
    cy = sum(ca_residues[r][1] for r in best_slice) / len(best_slice)
    cz = sum(ca_residues[r][2] for r in best_slice) / len(best_slice)
    pocket_score = round(min(94.0, max(45.0, best_mean * 0.92)), 1)
    est_vol = int(round(280 + len(best_slice) * 6.5))
    return (
        {
            "pocket_id": "P1",
            "residues": f"Residues {best_slice[0]}-{best_slice[-1]}",
            "volume_a3": est_vol,
            "type": "PDB high-pLDDT structured core pocket",
            "mean_plddt": round(best_mean, 1),
            "centroid": {"x": round(cx, 2), "y": round(cy, 2), "z": round(cz, 2)},
            "residue_count": len(best_slice),
            "verified_in_pdb": True,
        },
        pocket_score,
    )


def _enrich_pockets_from_pdb(
    pockets: list[dict[str, Any]],
    ca_residues: dict[int, tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Validate pocket residue ranges against real PDB CA coordinates and compute centroid/pLDDT."""
    if not ca_residues:
        return [dict(p) for p in pockets]

    enriched: list[dict[str, Any]] = []
    for p in pockets:
        item = dict(p)
        m = _RES_RANGE_RE.search(str(item.get("residues", "")))
        matched_coords: list[tuple[float, float, float, float]] = []
        if m:
            start_r, end_r = int(m.group(1)), int(m.group(2))
            lo, hi = min(start_r, end_r), max(start_r, end_r)
            matched_coords = [
                coords for res_id, coords in ca_residues.items() if lo <= res_id <= hi
            ]
        if matched_coords:
            n = len(matched_coords)
            item["mean_plddt"] = round(sum(c[3] for c in matched_coords) / n, 1)
            item["centroid"] = {
                "x": round(sum(c[0] for c in matched_coords) / n, 2),
                "y": round(sum(c[1] for c in matched_coords) / n, 2),
                "z": round(sum(c[2] for c in matched_coords) / n, 2),
            }
            item["residue_count"] = n
            item["verified_in_pdb"] = True
        else:
            item["verified_in_pdb"] = False
        enriched.append(item)
    return enriched


def _resolve_uniprot_id(gene_symbol: str) -> tuple[Optional[str], str, int]:
    """Resolve human reviewed UniProt accession for arbitrary genes with negative caching."""
    clean = gene_symbol.strip().upper()
    if clean in _CURATED_PROTEINS:
        info = _CURATED_PROTEINS[clean]
        return info["uniprot_id"], info["protein_name"], int(info["length"])

    cache_key = f"uniprot_gene_v1:{clean}"
    cached = get_cached_api_response(cache_key)
    if cached is not None:
        p = cached["payload"]
        if p.get("not_found"):
            return None, f"{clean} Target Protein", 420
        return p.get("uniprot_id"), str(p.get("protein_name", clean)), int(p.get("length", 420))

    try:
        resp = _struct_get(
            "https://rest.uniprot.org/uniprotkb/search",
            params={
                "query": f"gene_exact:{clean} AND organism_id:9606 AND reviewed:true",
                "fields": "accession,protein_name,length",
                "format": "json",
                "size": 1,
            },
        )
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                top = results[0]
                acc = top.get("accession")
                pname = (
                    top.get("proteinDescription", {})
                    .get("recommendedName", {})
                    .get("fullName", {})
                    .get("value")
                    or clean
                )
                length = int(top.get("sequence", {}).get("length", 420))
                payload = {"uniprot_id": acc, "protein_name": pname, "length": length}
                set_cached_api_response(
                    cache_key, source="uniprot_rest", payload=payload, gene_symbol=clean, is_live=True, ttl_hours=168.0
                )
                return acc, pname, length
            set_cached_api_response(
                cache_key,
                source="uniprot_rest_404",
                payload={"not_found": True},
                gene_symbol=clean,
                is_live=False,
                ttl_hours=_NEG_CACHE_TTL_HOURS,
            )
        elif resp.status_code == 404:
            set_cached_api_response(
                cache_key,
                source="uniprot_rest_404",
                payload={"not_found": True},
                gene_symbol=clean,
                is_live=False,
                ttl_hours=_NEG_CACHE_TTL_HOURS,
            )
    except Exception:
        pass

    return None, f"{clean} Target Protein", 420


def _get_cached_pdb_text(uniprot_id: Optional[str]) -> Optional[str]:
    if not uniprot_id or uniprot_id == "UNMAPPED":
        return None
    cached = get_cached_api_response(f"alphafold_pdb_v1:{uniprot_id}")
    if cached is None:
        return None
    return _decode_pdb_cache_payload(cached["payload"])


def get_target_structure_metadata(gene_symbol: str) -> dict[str, Any]:
    """Return AlphaFold DB structure metadata, pLDDT score, domains, and PDB-verified pockets."""
    clean = gene_symbol.strip().upper()
    curated = _CURATED_PROTEINS.get(clean)
    uniprot_id, protein_name, length = _resolve_uniprot_id(clean)

    af_entry: Optional[dict[str, Any]] = None
    data_source = "curated_fallback"

    if uniprot_id:
        cache_key = f"alphafold_meta_v1:{uniprot_id}"
        cached = get_cached_api_response(cache_key)
        if cached is not None:
            if not cached["payload"].get("not_found"):
                af_entry = cached["payload"]
                data_source = "alphafold_db_cached" if cached.get("is_live") else "curated_fallback"
        else:
            try:
                resp = _struct_get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}")
                if resp.status_code == 200:
                    items = resp.json()
                    if isinstance(items, list) and items:
                        af_entry = items[0]
                        set_cached_api_response(
                            cache_key,
                            source="alphafold_ebi",
                            payload=af_entry,
                            gene_symbol=clean,
                            is_live=True,
                            ttl_hours=168.0,
                        )
                        data_source = "alphafold_db_live"
                elif resp.status_code == 404:
                    set_cached_api_response(
                        cache_key,
                        source="alphafold_ebi_404",
                        payload={"not_found": True},
                        gene_symbol=clean,
                        is_live=False,
                        ttl_hours=_NEG_CACHE_TTL_HOURS,
                    )
            except Exception:
                af_entry = None

    pdb_url = (
        af_entry.get("pdbUrl")
        if af_entry
        else (f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v4.pdb" if uniprot_id else None)
    )
    cif_url = af_entry.get("cifUrl") if af_entry else None
    pae_url = af_entry.get("paeImageUrl") if af_entry else None

    # Enrich pockets and global pLDDT from cached real PDB if already downloaded
    cached_pdb = _get_cached_pdb_text(uniprot_id)
    ca_residues = _parse_pdb_ca_residues(cached_pdb) if cached_pdb else {}

    pdb_mean_plddt = (
        round(sum(c[3] for c in ca_residues.values()) / len(ca_residues), 1)
        if ca_residues
        else None
    )
    mean_plddt = float(
        (af_entry or {}).get("globalMetricValue")
        or pdb_mean_plddt
        or (curated or {}).get("mean_plddt")
        or 79.5
    )

    domains = (curated or {}).get(
        "domains",
        [
            {"name": "Predicted Functional Core Domain", "start": 45, "end": max(180, length - 60), "druggability": "Moderate"},
        ],
    )

    if curated is not None:
        pockets = _enrich_pockets_from_pdb(curated["pockets"], ca_residues)
        pocket_score = float(curated["pocket_score"])
    elif ca_residues:
        inferred_pocket, pocket_score = _infer_high_confidence_pocket(ca_residues)
        pockets = [inferred_pocket]
    else:
        pockets = [
            {"pocket_id": "P1", "residues": "Residues 88-142", "volume_a3": 360, "type": "Predicted surface cleft"},
        ]
        pocket_score = 65.0

    return {
        "gene_symbol": clean,
        "uniprot_id": uniprot_id or "UNMAPPED",
        "protein_name": protein_name,
        "sequence_length": int((af_entry or {}).get("sequenceEnd") or (len(ca_residues) if ca_residues else length)),
        "mean_plddt": round(mean_plddt, 1),
        "pocket_druggability_score": round(pocket_score, 1),
        "alphafold_version": int((af_entry or {}).get("latestVersion") or 4),
        "pdb_url": pdb_url,
        "cif_url": cif_url,
        "pae_image_url": pae_url,
        "alphafold_page_url": f"https://alphafold.ebi.ac.uk/entry/{uniprot_id}" if uniprot_id else "https://alphafold.ebi.ac.uk",
        "domains": domains,
        "pockets": pockets,
        "data_source": data_source,
    }


def _generate_synthetic_ribbon_pdb(gene_symbol: str, length: int = 96) -> str:
    """Generate a valid fallback alpha-helical + domain-fold PDB for offline rendering."""
    lines = [f"HEADER    ALPHAGENOME2 STRUCTURAL FALLBACK      {gene_symbol[:10]:<10}"]
    atom_idx = 1
    ca_residues = min(110, max(48, length // 4))
    for i in range(1, ca_residues + 1):
        t = i * 0.42
        radius = 8.5 + 3.0 * math.sin(i * 0.14)
        x = radius * math.cos(t) + (14.0 if i > ca_residues // 2 else -12.0)
        y = radius * math.sin(t)
        z = (i - ca_residues / 2.0) * 1.15
        plddt = round(72.0 + 22.0 * math.sin(i * 0.25) ** 2, 2)
        aa = ["ALA", "LEU", "VAL", "GLU", "ARG", "LYS", "SER", "GLY"][i % 8]
        for atom_name, dx, dy in (("N", -0.8, 0.2), ("CA", 0.0, 0.0), ("C", 0.9, -0.2), ("O", 1.3, 0.6)):
            lines.append(
                f"ATOM  {atom_idx:5d}  {atom_name:<3s} {aa} A{i:4d}    "
                f"{x + dx:8.3f}{y + dy:8.3f}{z:8.3f}  1.00{plddt:6.2f}           {atom_name[0]}"
            )
            atom_idx += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def get_verified_pockets_for_pdb(gene_symbol: str, pdb_text: str) -> list[dict[str, Any]]:
    """Compute PDB-verified pocket annotations and 3D centroids directly from PDB coordinates."""
    clean = gene_symbol.strip().upper()
    ca_residues = _parse_pdb_ca_residues(pdb_text)
    curated = _CURATED_PROTEINS.get(clean)
    if curated is not None:
        return _enrich_pockets_from_pdb(curated["pockets"], ca_residues)
    if ca_residues:
        inferred, _ = _infer_high_confidence_pocket(ca_residues)
        return [inferred]
    return [
        {"pocket_id": "P1", "residues": "Residues 88-142", "volume_a3": 360, "type": "Predicted surface cleft", "verified_in_pdb": False}
    ]


def fetch_target_pdb_text(gene_symbol: str) -> dict[str, Any]:
    """Fetch and zlib-cache AlphaFold PDB coordinates for 3D WebGL viewer, with guaranteed fallback."""
    meta = get_target_structure_metadata(gene_symbol)
    uniprot_id = meta["uniprot_id"]
    pdb_url = meta.get("pdb_url")

    if uniprot_id and uniprot_id != "UNMAPPED":
        cache_key = f"alphafold_pdb_v1:{uniprot_id}"
        cached = get_cached_api_response(cache_key)
        if cached is not None:
            if cached["payload"].get("not_found"):
                pdb_text = _generate_synthetic_ribbon_pdb(meta["gene_symbol"], meta["sequence_length"])
                return {
                    "gene_symbol": meta["gene_symbol"],
                    "uniprot_id": uniprot_id,
                    "source": "synthetic_fallback",
                    "pdb_text": pdb_text,
                    "verified_pockets": get_verified_pockets_for_pdb(meta["gene_symbol"], pdb_text),
                }
            decoded_pdb = _decode_pdb_cache_payload(cached["payload"])
            if decoded_pdb:
                return {
                    "gene_symbol": meta["gene_symbol"],
                    "uniprot_id": uniprot_id,
                    "source": "alphafold_pdb_cached",
                    "pdb_text": decoded_pdb,
                    "verified_pockets": get_verified_pockets_for_pdb(meta["gene_symbol"], decoded_pdb),
                }

        if pdb_url:
            try:
                resp = _struct_get(pdb_url, timeout=6.0)
                if resp.status_code == 200 and "ATOM" in resp.text:
                    set_cached_api_response(
                        cache_key,
                        source="alphafold_pdb",
                        payload=_encode_pdb_cache_payload(resp.text),
                        gene_symbol=meta["gene_symbol"],
                        is_live=True,
                        ttl_hours=168.0,
                    )
                    return {
                        "gene_symbol": meta["gene_symbol"],
                        "uniprot_id": uniprot_id,
                        "source": "alphafold_pdb_live",
                        "pdb_text": resp.text,
                        "verified_pockets": get_verified_pockets_for_pdb(meta["gene_symbol"], resp.text),
                    }
                if resp.status_code == 404:
                    set_cached_api_response(
                        cache_key,
                        source="alphafold_pdb_404",
                        payload={"not_found": True},
                        gene_symbol=meta["gene_symbol"],
                        is_live=False,
                        ttl_hours=_NEG_CACHE_TTL_HOURS,
                    )
            except Exception:
                pass

    fallback_pdb = _generate_synthetic_ribbon_pdb(meta["gene_symbol"], meta["sequence_length"])
    return {
        "gene_symbol": meta["gene_symbol"],
        "uniprot_id": uniprot_id,
        "source": "synthetic_fallback",
        "pdb_text": fallback_pdb,
        "verified_pockets": get_verified_pockets_for_pdb(meta["gene_symbol"], fallback_pdb),
    }
