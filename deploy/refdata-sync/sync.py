"""Offline Reference Database Sync & Minimal Seeder for AI Drug Design Chain (/data/refdata).

Supports:
  - ``--mode seed-minimal`` (``build_minimal_refdata``): Zero-network deterministic seeding
    of HGNC/Ensembl 20k parquet, UniProt SQLite + FASTA, ChEMBL-34 SMILES SQLite,
    CellGemma ExpressionDecoder calibration weights, AiZynthFinder offline config,
    DDI KB provenance placeholders, and SHA-256 ``manifest.json``.
  - ``--mode full-sync``: Synchronous ``httpx.Client`` download & checksum verification
    skeleton for air-gapped staging hosts (``refdata-sync`` DMZ profile).
  - ``--mode verify``: Offline SHA-256 verification against ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

# Canonical human genes required by Adapter 1 and disease/safety panels
_CORE_GENES: list[tuple[str, str, str, float]] = [
    ("ENSG00000133703", "KRAS", "protein_coding", 1.0),
    ("ENSG00000146648", "EGFR", "protein_coding", 2.0),
    ("ENSG00000162434", "JAK1", "protein_coding", 3.0),
    ("ENSG00000157557", "ETS2", "protein_coding", 4.0),
    ("ENSG00000232810", "TNF", "protein_coding", 5.0),
    ("ENSG00000125538", "IL1B", "protein_coding", 6.0),
    ("ENSG00000141510", "TP53", "protein_coding", 7.0),
    ("ENSG00000111640", "GAPDH", "protein_coding", 8.0),
    ("ENSG00000075624", "ACTB", "protein_coding", 9.0),
    ("ENSG00000164305", "CASP3", "protein_coding", 10.0),
    ("ENSG00000175197", "DDIT3", "protein_coding", 11.0),
    ("ENSG00000204389", "HSPA1A", "protein_coding", 12.0),
    ("ENSG00000124762", "CDKN1A", "protein_coding", 13.0),
    ("ENSG00000168610", "STAT3", "protein_coding", 14.0),
    ("ENSG00000109320", "NFKB1", "protein_coding", 15.0),
    ("ENSG00000169032", "MAP2K1", "protein_coding", 16.0),
    ("ENSG00000100030", "MAPK1", "protein_coding", 17.0),
    ("ENSG00000130203", "APOE", "protein_coding", 18.0),
    ("ENSG00000095970", "TREM2", "protein_coding", 19.0),
    ("ENSG00000188389", "PDCD1", "protein_coding", 20.0),
    ("ENSG00000136717", "BIN1", "protein_coding", 21.0),
    ("ENSG00000148737", "TCF7L2", "protein_coding", 22.0),
    ("ENSG00000089157", "RPLP0", "protein_coding", 23.0),
    ("ENSG00000166710", "B2M", "protein_coding", 24.0),
    ("ENSG00000206503", "HLA-A", "protein_coding", 25.0),
    ("ENSG00000234745", "HLA-B", "protein_coding", 26.0),
    ("ENSG00000173039", "RELA", "protein_coding", 27.0),
    ("ENSG00000177606", "JUN", "protein_coding", 28.0),
    ("ENSG00000170345", "FOS", "protein_coding", 29.0),
    ("ENSG00000169429", "CXCL8", "protein_coding", 30.0),
    ("ENSG00000108691", "CCL2", "protein_coding", 31.0),
    ("ENSG00000277632", "CCL3", "protein_coding", 32.0),
    ("ENSG00000136244", "IL6", "protein_coding", 33.0),
    ("ENSG00000162711", "NLRP3", "protein_coding", 34.0),
    ("ENSG00000073756", "PTGS2", "protein_coding", 35.0),
    ("ENSG00000171791", "BCL2", "protein_coding", 36.0),
    ("ENSG00000128272", "ATF4", "protein_coding", 37.0),
    ("ENSG00000112715", "VEGFA", "protein_coding", 38.0),
    ("ENSG00000157764", "BRAF", "protein_coding", 39.0),
    ("ENSG00000121879", "PIK3CA", "protein_coding", 40.0),
    ("ENSG00000142208", "AKT1", "protein_coding", 41.0),
    ("ENSG00000198793", "MTOR", "protein_coding", 42.0),
    ("ENSG00000141736", "ERBB2", "protein_coding", 43.0),
    ("ENSG00000105976", "MET", "protein_coding", 44.0),
    ("ENSG00000171094", "ALK", "protein_coding", 45.0),
    ("ENSG00000047936", "ROS1", "protein_coding", 46.0),
    ("ENSG00000165731", "RET", "protein_coding", 47.0),
    ("ENSG00000135446", "CDK4", "protein_coding", 48.0),
    ("ENSG00000105810", "CDK6", "protein_coding", 49.0),
    ("ENSG00000143799", "PARP1", "protein_coding", 50.0),
    ("ENSG00000136997", "MYC", "protein_coding", 51.0),
    ("ENSG00000171862", "PTEN", "protein_coding", 52.0),
    ("ENSG00000139687", "RB1", "protein_coding", 53.0),
    ("ENSG00000012048", "BRCA1", "protein_coding", 54.0),
    ("ENSG00000139618", "BRCA2", "protein_coding", 55.0),
    ("ENSG00000136634", "IL10", "protein_coding", 56.0),
    ("ENSG00000105329", "TGFB1", "protein_coding", 57.0),
    ("ENSG00000111537", "IFNG", "protein_coding", 58.0),
    ("ENSG00000100453", "GZMB", "protein_coding", 59.0),
    ("ENSG00000180644", "PRF1", "protein_coding", 60.0),
    ("ENSG00000120217", "CD274", "protein_coding", 61.0),
    ("ENSG00000165025", "SYK", "protein_coding", 62.0),
    ("ENSG00000113161", "HMGCR", "protein_coding", 63.0),
    ("ENSG00000130164", "LDLR", "protein_coding", 64.0),
    ("ENSG00000169174", "PCSK9", "protein_coding", 65.0),
    ("ENSG00000132170", "PPARG", "protein_coding", 66.0),
    ("ENSG00000118785", "SPP1", "protein_coding", 67.0),
    ("ENSG00000169432", "SCN9A", "protein_coding", 68.0),
    ("ENSG00000151012", "SLC7A11", "protein_coding", 69.0),
    ("ENSG00000148773", "MKI67", "protein_coding", 70.0),
    ("ENSG00000131747", "TOP2A", "protein_coding", 71.0),
    ("ENSG00000117399", "CDC20", "protein_coding", 72.0),
    ("ENSG00000178999", "AURKB", "protein_coding", 73.0),
    ("ENSG00000145386", "CCNA2", "protein_coding", 74.0),
    ("ENSG00000110092", "CCND1", "protein_coding", 75.0),
    ("ENSG00000134057", "CCNB1", "protein_coding", 76.0),
    ("ENSG00000126458", "RRAS", "protein_coding", 77.0),
    ("ENSG00000101412", "E2F1", "protein_coding", 78.0),
    ("ENSG00000105173", "CCNE1", "protein_coding", 79.0),
    ("ENSG00000100401", "RANGAP1", "protein_coding", 80.0),
    ("ENSG00000140968", "IRF8", "protein_coding", 81.0),
    ("ENSG00000115415", "STAT1", "protein_coding", 82.0),
    ("ENSG00000170581", "STAT2", "protein_coding", 83.0),
    ("ENSG00000168394", "TAP1", "protein_coding", 84.0),
    ("ENSG00000110848", "CD69", "protein_coding", 85.0),
    ("ENSG00000163599", "CTLA4", "protein_coding", 86.0),
    ("ENSG00000181847", "TIGIT", "protein_coding", 87.0),
    ("ENSG00000089692", "LAG3", "protein_coding", 88.0),
    ("ENSG00000149294", "NCAM1", "protein_coding", 89.0),
    ("ENSG00000160712", "IL6R", "protein_coding", 90.0),
    ("ENSG00000138685", "FGF2", "protein_coding", 91.0),
    ("ENSG00000113578", "FGF1", "protein_coding", 92.0),
    ("ENSG00000106688", "SLC1A1", "protein_coding", 93.0),
    ("ENSG00000120129", "DUSP1", "protein_coding", 94.0),
    ("ENSG00000139318", "DUSP6", "protein_coding", 95.0),
    ("ENSG00000108179", "PPIF", "protein_coding", 96.0),
    ("ENSG00000137193", "PIM1", "protein_coding", 97.0),
    ("ENSG00000136158", "SPRY2", "protein_coding", 98.0),
    ("ENSG00000172057", "ORAI1", "protein_coding", 99.0),
    ("ENSG00000146072", "TNFRSF21", "protein_coding", 100.0),
    ("ENSG00000067182", "TNFRSF1A", "protein_coding", 101.0),
    ("ENSG00000185624", "P4HB", "protein_coding", 102.0),
]

_UNIPROT_SEED_RECORDS: list[dict[str, Any]] = [
    {
        "uniprot_id": "P01116",
        "entry_name": "RASK_HUMAN",
        "gene_symbol": "KRAS",
        "protein_name": "GTPase KRas",
        "sequence": (
            "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG"
            "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDL"
            "PSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEKMSKDGKKKKKK"
            "SKTKCVIM"
        ),
        "domain_ranges": [[0, 169]],
    },
    {
        "uniprot_id": "P23458",
        "entry_name": "JAK1_HUMAN",
        "gene_symbol": "JAK1",
        "protein_name": "Tyrosine-protein kinase JAK1",
        "sequence": (
            "MQYLNIKEDCNAMAFCAKMRSSKKTEVNLEAPEPGVEVIFYLSDREPLRLGSGEYTAEEL"
            "CIRAAQACRISPLCHNLFALYDENTKLWYAPNRTITVDDKMSLRLHYRMRFYFTNWHGTN"
            "DNEQSVWRHSPKKQKNGYEKKKIPDATPLLDASSLEYLFAQGQYDLVKCLAPIRDPKTEQ"
            "DGHDIENECLGMAVLAISHYAMMKKMQLPELPKDISYKRYIPETLNKSIRQRNLLTRMRI"
            "NNVFKDFLKEFNNKTICDSSVSTHDLKVKYLATLETLTKHYGAEFETVSL"
        ),
        "domain_ranges": [[0, 280]],
    },
    {
        "uniprot_id": "P00533",
        "entry_name": "EGFR_HUMAN",
        "gene_symbol": "EGFR",
        "protein_name": "Epidermal growth factor receptor",
        "sequence": (
            "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEV"
            "VLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALA"
            "VLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDF"
            "QNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGC"
            "TGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYV"
            "VTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFK"
            "NCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAF"
            "ENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKL"
            "FGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCN"
            "LLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVM"
            "GENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVV"
            "ALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGS"
            "GAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGI"
            "CLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAA"
            "RNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSY"
            "GVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPK"
            "FRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQ"
            "QGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTED"
            "SIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLN"
            "TVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRV"
            "APQSSEFIGA"
        ),
        "domain_ranges": [[695, 1022]],
    },
    {
        "uniprot_id": "P04637",
        "entry_name": "P53_HUMAN",
        "gene_symbol": "TP53",
        "protein_name": "Cellular tumor antigen p53",
        "sequence": (
            "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"
            "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
            "SVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHE"
            "RCSDSSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCN"
            "SSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHEL"
            "PPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEP"
            "GGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
        ),
        "domain_ranges": [[94, 312]],
    },
]

_CHEMBL_SEED_MOLECULES: list[dict[str, str]] = [
    {
        "chembl_id": "CHEMBL4594452",
        "pref_name": "SOTORASIB",
        "canonical_smiles": "C=CC(=O)N1CCN(c2nc(=O)n(-c3c(C)cccc3Cl)c3nc(N4CC(C)CC4)ncc23)CC1",
        "inchikey": "JXNBQULNWRRVRD-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL4650317",
        "pref_name": "ADAGRASIB",
        "canonical_smiles": "C=CC(=O)N1CCN(c2nc(OCC3CCCN3C)nc3c2cnn3-c2cccc(O)c2F)CC1",
        "inchikey": "ZBNVWTJQJHKGTH-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL4297185",
        "pref_name": "UPADACITINIB",
        "canonical_smiles": "CC[C@@H]1CN(C(=O)NCC(F)(F)F)C[C@@H]1c1cnc2cnc3[nH]ccc3n12",
        "inchikey": "WYQFJHHDOKWYKX-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL3353410",
        "pref_name": "OSIMERTINIB",
        "canonical_smiles": "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        "inchikey": "DUYJMQFFLRBFDF-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL939",
        "pref_name": "GEFITINIB",
        "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "inchikey": "XGALLCVXEZPNRQ-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL221959",
        "pref_name": "TOFACITINIB",
        "canonical_smiles": "CC1CCN(C(=O)CC#N)CC1N(C)c1ncnc2[nH]ccc12",
        "inchikey": "UJLAWZQYESVARM-UHFFFAOYSA-N",
    },
    {
        "chembl_id": "CHEMBL1789941",
        "pref_name": "RUXOLITINIB",
        "canonical_smiles": "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1",
        "inchikey": "HFGSUIXQMWRYIX-UHFFFAOYSA-N",
    },
]

_DECODER_PROFILES: dict[str, dict[str, Any]] = {
    "tahoe": {
        "scale_factor": 1.00,
        "decay_rate": 0.72,
        "bias": 0.0,
        "gene_weights": {
            "TNF": 1.48,
            "IL1B": 1.44,
            "IL6": 1.38,
            "KRAS": 1.52,
            "EGFR": 1.46,
            "JAK1": 1.41,
            "ETS2": 1.35,
            "STAT3": 1.29,
            "NFKB1": 1.31,
            "MAPK1": 1.24,
            "MAP2K1": 1.21,
            "TP53": 1.18,
            "CDKN1A": 1.12,
            "IL10": 1.15,
            "CASP3": 1.32,
            "DDIT3": 1.28,
            "HSPA1A": 1.16,
            "GAPDH": 0.65,
            "ACTB": 0.62,
        },
    },
    "l1000": {
        "scale_factor": 0.92,
        "decay_rate": 0.68,
        "bias": 0.02,
        "gene_weights": {
            "TNF": 1.36,
            "IL1B": 1.33,
            "KRAS": 1.40,
            "EGFR": 1.35,
            "JAK1": 1.30,
            "ETS2": 1.25,
            "STAT3": 1.22,
            "NFKB1": 1.20,
            "TP53": 1.10,
            "CASP3": 1.25,
            "DDIT3": 1.21,
            "GAPDH": 0.60,
        },
    },
    "k562": {
        "scale_factor": 0.96,
        "decay_rate": 0.70,
        "bias": 0.0,
        "gene_weights": {
            "KRAS": 1.45,
            "EGFR": 1.38,
            "JAK1": 1.36,
            "STAT3": 1.32,
            "MYC": 1.42,
            "CCND1": 1.28,
            "TP53": 1.16,
            "CDKN1A": 1.14,
            "CASP3": 1.29,
            "DDIT3": 1.24,
            "GAPDH": 0.63,
        },
    },
    "norman": {
        "scale_factor": 1.04,
        "decay_rate": 0.74,
        "bias": -0.01,
        "gene_weights": {
            "KRAS": 1.56,
            "EGFR": 1.49,
            "JAK1": 1.44,
            "ETS2": 1.39,
            "MAPK1": 1.30,
            "MAP2K1": 1.27,
            "TP53": 1.20,
            "CASP3": 1.34,
            "DDIT3": 1.30,
            "GAPDH": 0.68,
        },
    },
}

_FULL_SYNC_ENDPOINTS: dict[str, dict[str, str]] = {
    "gencode_hgnc_tsv": {
        "url": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
        "dest": "gencode/hgnc_complete_set.tsv",
    },
    "uniprot_human_fasta": {
        "url": "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=(organism_id:9606)+AND+(reviewed:true)",
        "dest": "uniprot/human_proteome.fasta.gz",
    },
    "aizynth_uspto_model": {
        "url": "https://figshare.com/ndownloader/files/23086454",
        "dest": "aizynth/uspto_model.onnx",
    },
    "aizynth_uspto_templates": {
        "url": "https://figshare.com/ndownloader/files/23086457",
        "dest": "aizynth/uspto_templates.csv.gz",
    },
    "aizynth_zinc_stock": {
        "url": "https://figshare.com/ndownloader/files/23086469",
        "dest": "aizynth/zinc_stock.hdf5",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_gencode_parquet(target_root: Path, total_rows: int = 20000) -> Path:
    out_path = target_root / "gencode" / "hgnc_ensembl_20k.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ensembl_ids: list[str] = []
    hgnc_symbols: list[str] = []
    gene_biotypes: list[str] = []
    mean_ranks: list[float] = []

    seen_sym: set[str] = set()
    for ens_id, sym, biotype, rank in _CORE_GENES:
        ensembl_ids.append(ens_id)
        hgnc_symbols.append(sym)
        gene_biotypes.append(biotype)
        mean_ranks.append(float(rank))
        seen_sym.add(sym)

    idx = len(_CORE_GENES) + 1
    while len(ensembl_ids) < total_rows:
        sym = f"HGNCSEED{idx:05d}"
        if sym not in seen_sym:
            ensembl_ids.append(f"ENSG{90000000000 + idx}")
            hgnc_symbols.append(sym)
            gene_biotypes.append("protein_coding")
            mean_ranks.append(float(idx))
            seen_sym.add(sym)
        idx += 1

    table = pa.table(
        {
            "ensembl_id": pa.array(ensembl_ids, type=pa.string()),
            "hgnc_symbol": pa.array(hgnc_symbols, type=pa.string()),
            "gene_biotype": pa.array(gene_biotypes, type=pa.string()),
            "mean_global_rank": pa.array(mean_ranks, type=pa.float64()),
        }
    )
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def _write_uniprot_assets(target_root: Path) -> tuple[Path, Path]:
    uniprot_dir = target_root / "uniprot"
    uniprot_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = uniprot_dir / "uniprot_sprot_human.sqlite"
    fasta_path = uniprot_dir / "human_proteome.fasta"

    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.execute(
            """
            CREATE TABLE uniprot_entries (
                uniprot_id TEXT PRIMARY KEY,
                gene_symbol TEXT NOT NULL,
                sequence TEXT NOT NULL,
                length INTEGER NOT NULL,
                domain_ranges_json TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_uniprot_gene ON uniprot_entries(gene_symbol)")
        # Compatibility views for Adapter 2 (_lookup_uniprot_sequence queries uniprot_human / uniprot)
        conn.execute(
            """
            CREATE VIEW uniprot_human AS
            SELECT uniprot_id, gene_symbol, sequence, length, domain_ranges_json
            FROM uniprot_entries
            """
        )
        conn.execute(
            """
            CREATE VIEW uniprot AS
            SELECT uniprot_id, gene_symbol, sequence, length, domain_ranges_json
            FROM uniprot_entries
            """
        )

        fasta_lines: list[str] = []
        for rec in _UNIPROT_SEED_RECORDS:
            seq = rec["sequence"].strip().upper()
            conn.execute(
                """
                INSERT INTO uniprot_entries
                    (uniprot_id, gene_symbol, sequence, length, domain_ranges_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec["uniprot_id"],
                    rec["gene_symbol"],
                    seq,
                    len(seq),
                    json.dumps(rec["domain_ranges"]),
                ),
            )
            fasta_lines.append(
                f">sp|{rec['uniprot_id']}|{rec['entry_name']} {rec['protein_name']} "
                f"OS=Homo sapiens OX=9606 GN={rec['gene_symbol']} PE=1 SV=1"
            )
            for pos in range(0, len(seq), 60):
                fasta_lines.append(seq[pos : pos + 60])

        conn.commit()
    finally:
        conn.close()

    fasta_path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    return sqlite_path, fasta_path


def _write_chembl_sqlite(target_root: Path) -> Path:
    chembl_dir = target_root / "chembl"
    chembl_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = chembl_dir / "chembl_34_smiles.sqlite"

    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.execute(
            """
            CREATE TABLE chembl_molecules (
                chembl_id TEXT PRIMARY KEY,
                pref_name TEXT NOT NULL,
                canonical_smiles TEXT NOT NULL,
                inchikey TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_chembl_pref_name ON chembl_molecules(pref_name)")
        for mol in _CHEMBL_SEED_MOLECULES:
            conn.execute(
                """
                INSERT INTO chembl_molecules
                    (chembl_id, pref_name, canonical_smiles, inchikey)
                VALUES (?, ?, ?, ?)
                """,
                (
                    mol["chembl_id"],
                    mol["pref_name"],
                    mol["canonical_smiles"],
                    mol["inchikey"],
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return sqlite_path


def _write_cellgemma_decoders(target_root: Path) -> list[Path]:
    written: list[Path] = []
    decoders_root = target_root / "models" / "cellgemma-decoders"
    for decoder_name, profile in _DECODER_PROFILES.items():
        dec_dir = decoders_root / decoder_name
        dec_dir.mkdir(parents=True, exist_ok=True)
        weights_path = dec_dir / "weights.json"
        payload = {
            "decoder": decoder_name,
            "version": "1.0.0",
            "scale_factor": profile["scale_factor"],
            "decay_rate": profile["decay_rate"],
            "bias": profile["bias"],
            "default_magnitude": 1.65,
            "min_magnitude": 0.25,
            "stress_genes": ["CASP3", "DDIT3", "HSPA1A", "ATF4"],
            "gene_weights": profile["gene_weights"],
        }
        weights_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(weights_path)

        # Compatibility flat mapping for Adapter 1 gene_lfc_weights.json
        compat_path = dec_dir / "gene_lfc_weights.json"
        compat_path.write_text(
            json.dumps(profile["gene_weights"], indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(compat_path)
    return written


def _write_aizynth_and_ddi_assets(target_root: Path) -> list[Path]:
    written: list[Path] = []
    az_dir = target_root / "aizynth"
    az_dir.mkdir(parents=True, exist_ok=True)
    config_path = az_dir / "config.yml"
    config_yaml = """# Offline AiZynthFinder configuration (air-gapped container paths)
search:
  max_transforms: 5
  time_limit: 60
  iteration_limit: 100
  return_first: false
expansion:
  uspto:
    - /data/refdata/aizynth/uspto_model.onnx
    - /data/refdata/aizynth/uspto_templates.csv.gz
stock:
  zinc: /data/refdata/aizynth/zinc_stock.hdf5
filter:
  uspto: /data/refdata/aizynth/uspto_filter_model.onnx
"""
    config_path.write_text(config_yaml, encoding="utf-8")
    written.append(config_path)

    ddi_dir = target_root / "ddi_kb"
    ddi_dir.mkdir(parents=True, exist_ok=True)
    ddi_meta_path = ddi_dir / "sources.json"
    ddi_meta = {
        "schema_version": "1.0",
        "offline_mode": True,
        "nhi_chronic_medications": 50,
        "cyp_transporter_enzymes": [
            "CYP1A2",
            "CYP2B6",
            "CYP2C8",
            "CYP2C9",
            "CYP2C19",
            "CYP2D6",
            "CYP3A4",
            "UGT1A1",
            "P-gp",
            "BCRP",
        ],
        "verification": "seed-minimal-placeholder",
    }
    ddi_meta_path.write_text(json.dumps(ddi_meta, indent=2) + "\n", encoding="utf-8")
    written.append(ddi_meta_path)

    for sub in ("pdb", "alphafold", "msa", "hf_cache"):
        (target_root / sub).mkdir(parents=True, exist_ok=True)

    return written


def write_manifest(target_dir: str | Path, mode: str = "seed-minimal") -> dict[str, Any]:
    """Compute SHA-256 checksums for all files under ``target_dir`` and write ``manifest.json``."""
    root = Path(target_dir)
    manifest_path = root / "manifest.json"
    files_meta: dict[str, dict[str, Any]] = {}

    for item in sorted(root.rglob("*")):
        if not item.is_file() or item.resolve() == manifest_path.resolve():
            continue
        rel = item.relative_to(root).as_posix()
        files_meta[rel] = {
            "sha256": _sha256_file(item),
            "size_bytes": item.stat().st_size,
        }

    manifest = {
        "schema_version": "1.0",
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files_meta),
        "files": files_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(target_dir: str | Path) -> dict[str, Any]:
    """Verify every file listed in ``manifest.json`` matches its recorded SHA-256 digest."""
    root = Path(target_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found under {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_meta = manifest.get("files") or {}

    mismatches: list[str] = []
    missing: list[str] = []
    verified = 0
    for rel, info in files_meta.items():
        fp = root / rel
        if not fp.exists():
            missing.append(rel)
            continue
        actual = _sha256_file(fp)
        if actual != info.get("sha256"):
            mismatches.append(rel)
        else:
            verified += 1

    return {
        "ok": not missing and not mismatches,
        "verified_count": verified,
        "missing": missing,
        "mismatches": mismatches,
    }


def build_minimal_refdata(target_dir: str | Path) -> dict[str, Any]:
    """Build deterministic zero-network minimal offline reference datasets under ``target_dir``."""
    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    parquet_path = _write_gencode_parquet(root)
    uniprot_sqlite, uniprot_fasta = _write_uniprot_assets(root)
    chembl_sqlite = _write_chembl_sqlite(root)
    decoder_paths = _write_cellgemma_decoders(root)
    extra_paths = _write_aizynth_and_ddi_assets(root)
    manifest = write_manifest(root, mode="seed-minimal")

    return {
        "status": "ok",
        "mode": "seed-minimal",
        "target_dir": str(root),
        "gencode_parquet": str(parquet_path),
        "uniprot_sqlite": str(uniprot_sqlite),
        "uniprot_fasta": str(uniprot_fasta),
        "chembl_sqlite": str(chembl_sqlite),
        "decoder_files": [str(p) for p in decoder_paths],
        "config_files": [str(p) for p in extra_paths],
        "manifest_path": str(root / "manifest.json"),
        "file_count": manifest["file_count"],
    }


def run_full_sync(target_dir: str | Path, dry_run: bool = False) -> dict[str, Any]:
    """Download/verify full reference datasets via synchronous ``httpx.Client``."""
    import httpx

    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    if dry_run:
        return {
            "status": "dry_run",
            "mode": "full-sync",
            "target_dir": str(root),
            "sources": _FULL_SYNC_ENDPOINTS,
        }

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for name, spec in _FULL_SYNC_ENDPOINTS.items():
            dest = root / spec["dest"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with client.stream("GET", spec["url"]) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            fh.write(chunk)
                results[name] = {"status": "downloaded", "path": str(dest), "size_bytes": dest.stat().st_size}
            except Exception as exc:
                results[name] = {"status": "error", "error": str(exc), "url": spec["url"]}

    manifest = write_manifest(root, mode="full-sync")
    return {
        "status": "completed",
        "mode": "full-sync",
        "target_dir": str(root),
        "results": results,
        "manifest_path": str(root / "manifest.json"),
        "file_count": manifest["file_count"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI Drug Design Chain /data/refdata offline sync tool")
    parser.add_argument(
        "--mode",
        choices=("seed-minimal", "full-sync", "verify"),
        default=os.getenv("SYNC_MODE", "seed-minimal"),
        help="Execution mode (default: seed-minimal)",
    )
    parser.add_argument(
        "--target",
        default=os.getenv("REFDATA_DIR", "/data/refdata"),
        help="Target reference data directory (default: /data/refdata)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only inspect sources for full-sync")
    args = parser.parse_args(argv)

    if args.mode == "seed-minimal":
        summary = build_minimal_refdata(args.target)
    elif args.mode == "full-sync":
        summary = run_full_sync(args.target, dry_run=args.dry_run)
    else:
        summary = verify_manifest(args.target)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
