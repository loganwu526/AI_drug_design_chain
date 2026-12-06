"""Synchronous external chemical and structural database fetchers (RCSB PDB, AlphaFold DB, PubChem)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from modules.chem_utils import DATA_TARGETS_DIR

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_MAX_PDB_BYTES = 15 * 1024 * 1024  # 15 MB
_MIN_ATOM_COUNT = 10
_HTTP_TIMEOUT = httpx.Timeout(25.0, connect=10.0)
_USER_AGENT = "AI-Docking-Platform/1.0 (httpx synchronous client)"

_RCSB_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.pdb"
_ALPHAFOLD_API_TEMPLATE = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
_PUBCHEM_API_TEMPLATE = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query}/property/"
    "IsomericSMILES,CanonicalSMILES,MolecularFormula,MolecularWeight/JSON"
)


def _validate_safe_id(raw_id: str, label: str = "ID") -> str:
    """Validate identifier against path traversal and restrict to [A-Za-z0-9_-]{1,32}, uppercased."""
    text = (raw_id or "").strip()
    if (
        not text
        or ".." in text
        or "/" in text
        or "\\" in text
        or "\x00" in text
        or not _SAFE_ID_RE.fullmatch(text)
    ):
        raise ValueError(
            f"Invalid {label}: {raw_id!r} (allowed: A-Za-z0-9_-, length 1..32, no path separators)"
        )
    return text.upper()


def _validate_pdb_content(pdb_content: str, source_label: str) -> int:
    """Verify PDB payload size <= 15 MB and at least 10 valid ATOM records; return ATOM count."""
    raw_bytes = pdb_content.encode("utf-8", errors="replace")
    if len(raw_bytes) > _MAX_PDB_BYTES:
        raise ValueError(f"{source_label} PDB content exceeds maximum allowed size of 15 MB")

    atom_count = sum(
        1
        for ln in pdb_content.splitlines()
        if ln.startswith("ATOM") and len(ln) >= 54
    )
    if atom_count < _MIN_ATOM_COUNT:
        raise ValueError(
            f"Invalid PDB structure from {source_label}: at least {_MIN_ATOM_COUNT} ATOM records required (found {atom_count})"
        )
    return atom_count


def _save_target_pdb(filename_stem: str, pdb_content: str) -> str:
    """Safely persist PDB text under DATA_TARGETS_DIR with parent directory containment check."""
    DATA_TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    targets_root = DATA_TARGETS_DIR.resolve()
    target_path = (targets_root / f"{filename_stem}.pdb").resolve()
    if target_path.parent != targets_root:
        raise ValueError(f"Unsafe target path escapes {targets_root}")
    target_path.write_text(pdb_content, encoding="utf-8")
    return str(target_path)


def fetch_rcsb_pdb(pdb_id: str, save: bool = True) -> dict[str, Any]:
    """Fetch a receptor crystal structure in PDB format from RCSB PDB synchronously."""
    clean_id = _validate_safe_id(pdb_id, label="pdb_id")
    url = _RCSB_URL_TEMPLATE.format(pdb_id=clean_id)

    try:
        with httpx.Client(
            timeout=_HTTP_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()
            if len(resp.content) > _MAX_PDB_BYTES:
                raise ValueError(f"RCSB PDB '{clean_id}' exceeds maximum allowed size of 15 MB")
            pdb_content = resp.text
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 404:
            raise ValueError(f"RCSB PDB '{clean_id}' not found (HTTP 404)") from exc
        raise RuntimeError(f"RCSB PDB request failed for '{clean_id}' (HTTP {status})") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Network error fetching RCSB PDB '{clean_id}': {exc}") from exc

    atom_count = _validate_pdb_content(pdb_content, f"RCSB {clean_id}")
    saved_path = _save_target_pdb(clean_id, pdb_content) if save else None

    return {
        "pdb_id": clean_id,
        "source": "rcsb",
        "atom_count": atom_count,
        "saved_path": saved_path,
        "pdb_content": pdb_content,
    }


def fetch_alphafold_pdb(uniprot_id: str, save: bool = True) -> dict[str, Any]:
    """Fetch a predicted protein structure from AlphaFold DB API synchronously."""
    clean_id = _validate_safe_id(uniprot_id, label="uniprot_id")
    api_url = _ALPHAFOLD_API_TEMPLATE.format(uniprot_id=clean_id)

    try:
        with httpx.Client(
            timeout=_HTTP_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
        ) as client:
            meta_resp = client.get(api_url)
            meta_resp.raise_for_status()
            payload = meta_resp.json()

            if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
                raise ValueError(f"AlphaFold prediction not found for UniProt ID '{clean_id}'")

            entry = payload[0]
            pdb_url = str(entry.get("pdbUrl") or "").strip()
            if not pdb_url.startswith("https://"):
                raise ValueError(
                    f"AlphaFold entry for '{clean_id}' does not provide a valid HTTPS pdbUrl"
                )

            pdb_resp = client.get(pdb_url)
            pdb_resp.raise_for_status()
            if len(pdb_resp.content) > _MAX_PDB_BYTES:
                raise ValueError(
                    f"AlphaFold PDB for '{clean_id}' exceeds maximum allowed size of 15 MB"
                )
            pdb_content = pdb_resp.text
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 404:
            raise ValueError(f"AlphaFold prediction for '{clean_id}' not found (HTTP 404)") from exc
        raise RuntimeError(f"AlphaFold API failed for '{clean_id}' (HTTP {status})") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Network error fetching AlphaFold PDB '{clean_id}': {exc}") from exc

    atom_count = _validate_pdb_content(pdb_content, f"AlphaFold {clean_id}")
    out_id = f"AF_{clean_id}"
    saved_path = _save_target_pdb(out_id, pdb_content) if save else None

    return {
        "pdb_id": out_id,
        "uniprot_id": clean_id,
        "entry_id": entry.get("entryId"),
        "uniprot_accession": entry.get("uniprotAccession") or clean_id,
        "source": "alphafold",
        "atom_count": atom_count,
        "saved_path": saved_path,
        "pdb_content": pdb_content,
    }


def fetch_pubchem_smiles(query: str) -> dict[str, Any]:
    """Resolve a compound name to PubChem CID, SMILES, formula, and molecular weight synchronously."""
    clean_query = (query or "").strip()
    if not clean_query or len(clean_query) > 256 or "\x00" in clean_query:
        raise ValueError("Compound query must be a non-empty string up to 256 characters")

    encoded = quote(clean_query, safe="")
    url = _PUBCHEM_API_TEMPLATE.format(query=encoded)

    try:
        with httpx.Client(
            timeout=_HTTP_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
        ) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                raise ValueError(f"Compound '{clean_query}' not found in PubChem")
            resp.raise_for_status()
            data = resp.json()
    except ValueError:
        raise
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"PubChem request failed for '{clean_query}' (HTTP {exc.response.status_code})"
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Network error querying PubChem for '{clean_query}': {exc}") from exc

    if not isinstance(data, dict) or "Fault" in data:
        fault_msg = data.get("Fault", {}).get("Message") if isinstance(data, dict) else None
        raise ValueError(fault_msg or f"Compound '{clean_query}' not found in PubChem")

    props = data.get("PropertyTable", {}).get("Properties", [])
    if not isinstance(props, list) or not props or not isinstance(props[0], dict):
        raise ValueError(f"Compound '{clean_query}' not found in PubChem")

    prop = props[0]
    smiles = (
        prop.get("IsomericSMILES")
        or prop.get("SMILES")
        or prop.get("CanonicalSMILES")
        or prop.get("ConnectivitySMILES")
    )
    canonical = (
        prop.get("CanonicalSMILES")
        or prop.get("ConnectivitySMILES")
        or smiles
    )
    if not smiles:
        raise ValueError(f"PubChem returned no SMILES for '{clean_query}'")

    raw_mw = prop.get("MolecularWeight")
    try:
        mw: float | None = round(float(raw_mw), 3) if raw_mw is not None else None
    except (TypeError, ValueError):
        mw = None

    return {
        "query": clean_query,
        "cid": prop.get("CID"),
        "name": clean_query,
        "smiles": str(smiles),
        "canonical_smiles": str(canonical),
        "formula": prop.get("MolecularFormula"),
        "mw": mw,
    }
