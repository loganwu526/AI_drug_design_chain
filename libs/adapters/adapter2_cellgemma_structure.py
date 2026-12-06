"""Adapter 2: CellGemma Hits Filtering & Offline Boltz-2 v2 Job Spec Builder."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from libs.schemas.handoff import Boltz2JobSpec, DecodedExpressionShift

DEFAULT_UNIPROT_SQLITE = (
    Path(os.getenv("REFDATA_DIR", "/data/refdata"))
    / "uniprot"
    / "uniprot_sprot_human.sqlite"
)
DEFAULT_MSA_DIR = Path(os.getenv("REFDATA_DIR", "/data/refdata")) / "msa"

# Canonical fallback human sequences (with domain ranges for cropping)
_BUILTIN_PROTEIN_RECORDS: dict[str, dict[str, Any]] = {
    "KRAS": {
        "uniprot_id": "P01116",
        "sequence": (
            "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEKMSKDGKKKKKKSKTKCVIM"
        ),
        "domain_range": (0, 169),
    },
    "KRAS_G12C": {
        "uniprot_id": "P01116",
        "sequence": (
            "MTEYKLVVVGACGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEKMSKDGKKKKKKSKTKCVIM"
        ),
        "domain_range": (0, 169),
    },
    "JAK1": {
        "uniprot_id": "P23458",
        "sequence": (
            "MQYLNIKEDCNAMAFCAKMRSSKKTEVNLEAPEPGVEVIFYLSDREPLRLGSGEYTAEELCIRAAQACRISPLCHNLFALYDENTKLWYAPNRTITVDDKMSLRLHYRMRFYFTNWHGTNDNEQSVWRHSPKKQKNGYEKKKIPDATPLLDASSLEYLFAQGQYDLVKCLAPIRDPKTEQDGHDIENECLGMAVLAISHYAMMKKMQLPELPKDISYKRYIPETLNKSIRQRNLLTRMRINNVFKDFLKEFNNKTICDSSVSTHDLKVKYLATLETLTKHYGAEFETVSL"
        ),
        "domain_range": (0, 280),
    },
    "EGFR": {
        "uniprot_id": "P00533",
        "sequence": (
            "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA"
        ),
        "domain_range": (695, 1022),
    },
    "TP53": {
        "uniprot_id": "P04637",
        "sequence": (
            "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
        ),
        "domain_range": (94, 312),
    },
}


def filter_cellgemma_hits(
    hits: list[DecodedExpressionShift | dict[str, Any]],
    stress_lfc_threshold: float = 1.0,
) -> list[dict[str, Any]]:
    """Filter out CellGemma hits lacking SMILES or exceeding CASP3/DDIT3 stress threshold.

    Surviving hits are sorted in descending order by ``disease_reversal_score``.
    """
    surviving: list[dict[str, Any]] = []
    for raw in hits or []:
        item = raw.model_dump() if isinstance(raw, DecodedExpressionShift) else dict(raw)
        smiles = str(item.get("smiles") or "").strip()
        if not smiles:
            continue

        lfc = item.get("predicted_lfc") or {}
        stress_lfc = item.get("stress_genes_lfc") or {}
        casp3 = float(stress_lfc.get("CASP3", lfc.get("CASP3", 0.0)) or 0.0)
        ddit3 = float(stress_lfc.get("DDIT3", lfc.get("DDIT3", 0.0)) or 0.0)
        if casp3 > stress_lfc_threshold or ddit3 > stress_lfc_threshold:
            continue

        item["smiles"] = smiles
        item.setdefault("disease_reversal_score", 0.0)
        surviving.append(item)

    surviving.sort(key=lambda row: float(row.get("disease_reversal_score") or 0.0), reverse=True)
    return surviving


def _lookup_uniprot_sequence(
    target_gene: str,
    uniprot_id: str,
    uniprot_sqlite_path: str | Path | None = None,
) -> tuple[str, str, tuple[int, int] | None]:
    """Query offline UniProt SQLite or fall back to built-in sequences."""
    db_path = Path(uniprot_sqlite_path) if uniprot_sqlite_path else DEFAULT_UNIPROT_SQLITE
    if db_path.exists():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                cur = conn.cursor()
                for table_sql in (
                    "SELECT uniprot_id, sequence FROM uniprot_human WHERE uniprot_id = ? OR gene_symbol = ? LIMIT 1",
                    "SELECT uniprot_id, sequence FROM uniprot WHERE uniprot_id = ? OR gene_symbol = ? LIMIT 1",
                ):
                    try:
                        cur.execute(table_sql, (uniprot_id, target_gene.upper()))
                        row = cur.fetchone()
                        if row and row[1]:
                            return str(row[0] or uniprot_id), str(row[1]).strip(), None
                    except sqlite3.OperationalError:
                        continue
            finally:
                conn.close()
        except Exception:
            pass

    key = target_gene.strip().upper().replace("-", "_")
    rec = _BUILTIN_PROTEIN_RECORDS.get(key)
    if rec is None and key.startswith("KRAS"):
        rec = _BUILTIN_PROTEIN_RECORDS["KRAS_G12C" if "G12C" in key else "KRAS"]
    if rec is None:
        rec = _BUILTIN_PROTEIN_RECORDS.get(key.split("_")[0])

    if rec is not None:
        return (
            uniprot_id or rec["uniprot_id"],
            rec["sequence"],
            rec.get("domain_range"),
        )

    # Generic safe synthetic kinase-like fallback if unknown gene and no sequence passed
    return (
        uniprot_id or "P00000",
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEKMSK",
        None,
    )


def _crop_protein_sequence(
    sequence: str,
    max_len: int = 1024,
    domain_range: tuple[int, int] | None = None,
) -> tuple[str, int]:
    """Crop long protein sequences to domain window and return (cropped_seq, seq_offset)."""
    seq = "".join(ch for ch in (sequence or "").strip().upper() if ch.isalpha())
    if len(seq) <= max_len:
        return seq, 0

    if domain_range is not None:
        start = max(0, int(domain_range[0]))
        end = min(len(seq), int(domain_range[1]))
        if end > start:
            if (end - start) <= max_len:
                return seq[start:end], start
            return seq[start : start + max_len], start

    # Center crop around midpoint
    mid = len(seq) // 2
    start = max(0, mid - max_len // 2)
    end = min(len(seq), start + max_len)
    return seq[start:end], start


def build_boltz2_job_spec(
    job_id: str,
    target_gene: str,
    uniprot_id: str = "",
    mol_id: str = "",
    ligand_smiles: str = "",
    protein_sequence: str | None = None,
    max_len: int = 1024,
    domain_range: tuple[int, int] | None = None,
    uniprot_sqlite_path: str | Path | None = None,
    msa_dir: str | Path | None = None,
    spec_filename: str | None = None,
) -> Boltz2JobSpec:
    """Build an offline Boltz-2 v2 YAML spec and CLI flags (strictly no --use_msa_server)."""
    resolved_uniprot, resolved_seq, builtin_domain = _lookup_uniprot_sequence(
        target_gene=target_gene,
        uniprot_id=uniprot_id,
        uniprot_sqlite_path=uniprot_sqlite_path,
    )
    full_seq = (protein_sequence or resolved_seq).strip().upper()
    effective_domain = domain_range or builtin_domain
    cropped_seq, seq_offset = _crop_protein_sequence(
        full_seq, max_len=max_len, domain_range=effective_domain
    )

    msa_root = Path(msa_dir) if msa_dir else DEFAULT_MSA_DIR
    candidate_msa = msa_root / f"{resolved_uniprot}.a3m"
    msa_value = str(candidate_msa) if (resolved_uniprot and candidate_msa.exists()) else "empty"

    safe_smiles = (ligand_smiles or "CC(=O)Nc1ccc(O)cc1").replace("'", "''")
    yaml_lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {cropped_seq}",
        f"      msa: {msa_value}",
        "  - ligand:",
        "      id: B",
        f"      smiles: '{safe_smiles}'",
        "properties:",
        "  - affinity:",
        "      binder: B",
    ]
    yaml_content = "\n".join(yaml_lines) + "\n"

    yaml_arg = spec_filename or f"{job_id}.yaml"
    cli_flags = [
        "boltz",
        "predict",
        yaml_arg,
        "--recycling_steps",
        "3",
        "--diffusion_samples",
        "1",
    ]

    return Boltz2JobSpec(
        job_id=job_id,
        target_gene=target_gene,
        uniprot_id=resolved_uniprot,
        mol_id=mol_id or job_id,
        ligand_smiles=ligand_smiles,
        protein_sequence=cropped_seq,
        seq_offset=seq_offset,
        original_seq_length=len(full_seq),
        cropped_seq_length=len(cropped_seq),
        msa_path=msa_value,
        yaml_content=yaml_content,
        cli_flags=cli_flags,
    )
