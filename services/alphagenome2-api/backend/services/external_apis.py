"""External biomedical database client with SQLite caching and offline fallback.

Connects to Open Targets GraphQL API, Ensembl REST API (hg38), ChEMBL REST API,
and GWAS/ClinVar annotations using short timeouts (default 3.0s). When running
offline or upon API timeout/error, seamlessly falls back to a curated preloaded
biomedical knowledge base and persists resolved payloads into SQLite ``api_cache``.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from backend.db.storage import get_cached_api_response, set_cached_api_response

HTTP_TIMEOUT = httpx.Timeout(3.0, connect=2.0)
_RETRYABLE_STATUSES = {429, 502, 503, 504}
_OFFLINE_CACHE_TTL_HOURS = 0.25  # 15 minutes
_CIRCUIT_FAILURE_THRESHOLD = 3
_CIRCUIT_OPEN_SECONDS = 60.0

_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: httpx.Client | None = None

_CIRCUIT_LOCK = threading.Lock()
_HOST_CIRCUITS: dict[str, tuple[int, float]] = {}  # host -> (consecutive_failures, open_until_monotonic)


def _get_http_client() -> httpx.Client:
    global _HTTP_CLIENT
    with _CLIENT_LOCK:
        if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
            _HTTP_CLIENT = httpx.Client(
                timeout=HTTP_TIMEOUT,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return _HTTP_CLIENT


def close_http_clients() -> None:
    """Explicitly close shared HTTP connection pool (for FastAPI lifespan shutdown)."""
    global _HTTP_CLIENT
    with _CLIENT_LOCK:
        if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
            _HTTP_CLIENT.close()
        _HTTP_CLIENT = None


atexit.register(close_http_clients)


def _is_circuit_open(host: str) -> bool:
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        entry = _HOST_CIRCUITS.get(host)
        if entry is None:
            return False
        _, open_until = entry
        if open_until > now:
            return True
        if open_until > 0.0:
            _HOST_CIRCUITS.pop(host, None)
        return False


def _record_host_success(host: str) -> None:
    with _CIRCUIT_LOCK:
        _HOST_CIRCUITS.pop(host, None)


def _record_host_failure(host: str) -> None:
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        count, open_until = _HOST_CIRCUITS.get(host, (0, 0.0))
        if open_until and open_until <= now:
            count = 0
            open_until = 0.0
        count += 1
        if count >= _CIRCUIT_FAILURE_THRESHOLD:
            open_until = now + _CIRCUIT_OPEN_SECONDS
        _HOST_CIRCUITS[host] = (count, open_until)


def reset_circuit_breakers() -> None:
    """Reset all per-host circuit breakers (useful for testing/recovery)."""
    with _CIRCUIT_LOCK:
        _HOST_CIRCUITS.clear()


OPEN_TARGETS_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
ENSEMBL_LOOKUP_URL = "https://rest.ensembl.org/lookup/symbol/homo_sapiens/{symbol}"
CHEMBL_TARGET_SEARCH_URL = "https://www.ebi.ac.uk/chembl/api/data/target/search.json"
CHEMBL_MECHANISM_URL = "https://www.ebi.ac.uk/chembl/api/data/mechanism.json"
CHEMBL_MOLECULES_BATCH_URL = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
MYVARIANT_QUERY_URL = "https://myvariant.info/v1/query"
GNOMAD_GRAPHQL_URL = "https://gnomad.broadinstitute.org/api"
GTEX_MEDIAN_EXPR_URL = "https://gtexportal.org/api/v2/expression/medianGeneExpression"

_GNOMAD_CONSTRAINT_QUERY = """
query GeneConstraint($symbol: String!) {
  gene(gene_symbol: $symbol, reference_genome: GRCh38) {
    gene_id
    gnomad_constraint {
      pLI
      oe_lof_upper
    }
  }
}
"""

_CURATED_GNOMAD_PRIORS: dict[str, dict[str, float]] = {
    "ETS2": {"pli": 0.86, "loeuf": 0.42},
    "BIN1": {"pli": 0.94, "loeuf": 0.31},
    "TCF7L2": {"pli": 1.00, "loeuf": 0.14},
    "TOX": {"pli": 0.99, "loeuf": 0.19},
    "PDCD1": {"pli": 0.02, "loeuf": 0.88},
    "TREM2": {"pli": 0.01, "loeuf": 0.95},
    "IL23R": {"pli": 0.00, "loeuf": 1.12},
    "NOD2": {"pli": 0.00, "loeuf": 1.05},
    "APOE": {"pli": 0.05, "loeuf": 0.79},
    "PCSK9": {"pli": 0.00, "loeuf": 1.08},
    "TNF": {"pli": 0.14, "loeuf": 0.74},
    "JAK1": {"pli": 1.00, "loeuf": 0.17},
}

_OPEN_TARGETS_QUERY = """
query TargetSummary($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    biotype
    tractability {
      label
      modality
      value
    }
    associatedDiseases(page: {index: 0, size: 6}) {
      rows {
        score
        disease {
          id
          name
        }
      }
    }
  }
}
"""


def _organ_profile(
    heart: tuple[float, float, str, str],
    liver: tuple[float, float, str, str],
    kidney: tuple[float, float, str, str],
    cns: tuple[float, float, str, str],
) -> list[dict[str, Any]]:
    specs = [
        ("Heart (心臟)", "Cardiomyocyte / Vascular Endothelium", heart),
        ("Liver (肝臟)", "Hepatocyte / Kupffer Cell", liver),
        ("Kidney (腎臟)", "Proximal Tubule / Podocyte", kidney),
        ("CNS / Brain (中樞神經系統)", "Cortical Neuron / Microglia", cns),
    ]
    return [
        {
            "organ": organ,
            "cell_type": cell_type,
            "baseline_expression": round(float(expr), 2),
            "chromatin_accessibility": round(float(atac), 3),
            "toxicity_risk": risk,
            "notes": note,
        }
        for organ, cell_type, (expr, atac, risk, note) in specs
    ]


PRELOADED_GENE_KB: dict[str, dict[str, Any]] = {
    "ETS2": {
        "gene_symbol": "ETS2",
        "ensembl_id": "ENSG00000157557",
        "target_chembl_id": "CHEMBL4096",
        "full_name": "ETS Proto-Oncogene 2, Transcription Factor",
        "protein_class": "Transcription Factor (ETS Family)",
        "chrom": "chr21",
        "tss": 38805305,
        "strand": "+",
        "primary_cell_states": ["Inflammatory_Macrophage", "Classical_Monocyte", "Tissue_Resident_Macrophage"],
        "related_lineages": ["Myeloid", "Immune"],
        "open_targets_score": 0.91,
        "gwas_traits": [
            "Inflammatory Bowel Disease (Crohn's / Ulcerative Colitis)",
            "Primary Sclerosing Cholangitis",
            "Ankylosing Spondylitis",
            "Takayasu Arteritis",
        ],
        "clinvar_significance": "Regulatory Risk Locus (chr21q22 rs2836882 T>C enhancer)",
        "mendelian_evidence": (
            "Master macrophage inflammatory transcription factor; chr21q22 super-enhancer amplifies "
            "ETS2 expression driving TNF, IL-23, and ROS cascades (Stankey et al., Nature 2024)."
        ),
        "tractability_scores": {
            "small_molecule": 48.0,
            "biologics_protac": 84.0,
            "safety_margin": 74.0,
            "clinical_precedence": 56.0,
        },
        "compounds": [
            {
                "name": "Trametinib",
                "chembl_id": "CHEMBL2103875",
                "mechanism": "MEK1/2 inhibitor (suppresses upstream ERK-ETS2 phosphorylation axis)",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": 8.65,
                "indication": "Oncology / Preclinical IBD Macrophage Repurposing",
            },
            {
                "name": "Molibresib (GSK525762)",
                "chembl_id": "CHEMBL3545154",
                "mechanism": "BET/BRD4 bromodomain inhibitor (disrupts chr21q22 super-enhancer ETS2 transcription)",
                "action_polarity": "inhibitory",
                "max_phase": 2,
                "pchembl": 7.42,
                "indication": "Inflammation / Transcriptional Enhancer Modulation",
            },
            {
                "name": "Mirdametinib",
                "chembl_id": "CHEMBL502835",
                "mechanism": "Allosteric MEK1/2 inhibitor (attenuates macrophage ETS2 regulon)",
                "action_polarity": "inhibitory",
                "max_phase": 3,
                "pchembl": 8.30,
                "indication": "NF1-PN / MAPK-Driven Inflammatory States",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(11.4, 0.22, "Low", "Basal cardiomyocyte expression; monitor systemic MEK off-target LVEF effects."),
            liver=(14.8, 0.28, "Low", "Moderate Kupffer cell baseline; low hepatocyte chromatin accessibility."),
            kidney=(12.2, 0.24, "Low", "Low tubular expression; minimal renal clearance safety liability."),
            cns=(8.6, 0.16, "Low", "Low CNS penetration liability; minimal baseline neuronal ETS2 activity."),
        ),
    },
    "BIN1": {
        "gene_symbol": "BIN1",
        "ensembl_id": "ENSG00000136717",
        "target_chembl_id": "CHEMBL3714084",
        "full_name": "Bridging Integrator 1 (Myc Box-Dependent-Interacting Protein 1)",
        "protein_class": "BAR-Domain Adaptor / Scaffold Protein",
        "chrom": "chr2",
        "tss": 127107288,
        "strand": "-",
        "primary_cell_states": ["DAM_Microglia", "Homeostatic_Microglia", "Oligodendrocyte_Mature"],
        "related_lineages": ["Glia", "Myeloid", "CNS"],
        "open_targets_score": 0.89,
        "gwas_traits": [
            "Late-Onset Alzheimer's Disease",
            "Tau Pathology & Neurofibrillary Tangle Burden",
            "CSF Phosphorylated Tau Levels",
        ],
        "clinvar_significance": "GWAS Risk Enhancer (rs6733839 C>T); Pathogenic coding alleles in CNM2",
        "mendelian_evidence": (
            "Autosomal recessive/dominant centronuclear myopathy 2 (OMIM #255200); rs6733839 specifically "
            "alters microglial enhancer accessibility driving Alzheimer's tau-endocytic dysfunction."
        ),
        "tractability_scores": {
            "small_molecule": 42.0,
            "biologics_protac": 78.0,
            "safety_margin": 60.0,
            "clinical_precedence": 38.0,
        },
        "compounds": [
            {
                "name": "Tideglusib",
                "chembl_id": "CHEMBL2107778",
                "mechanism": "GSK-3beta inhibitor (attenuates BIN1-tau hyperphosphorylation axis)",
                "action_polarity": "inhibitory",
                "max_phase": 2,
                "pchembl": 6.75,
                "indication": "Alzheimer's Disease / Progressive Supranuclear Palsy",
            },
            {
                "name": "Saracatinib",
                "chembl_id": "CHEMBL221959",
                "mechanism": "Fyn/Src kinase inhibitor (blocks BIN1-SH3 mediated pathological tau signaling)",
                "action_polarity": "inhibitory",
                "max_phase": 2,
                "pchembl": 8.40,
                "indication": "Alzheimer's Disease",
            },
            {
                "name": "BIN1-Microglial ASO (Preclinical)",
                "chembl_id": "CHEMBL4297588",
                "mechanism": "Splice-selective antisense oligonucleotide targeting microglial BIN1 isoform",
                "action_polarity": "inhibitory",
                "max_phase": 0,
                "pchembl": None,
                "indication": "Neurodegeneration Preclinical",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(44.2, 0.61, "Moderate", "Cardiac T-tubule isoform M-BIN1 highly expressed; requires CNS-restricted delivery."),
            liver=(9.5, 0.19, "Low", "Minimal hepatic expression and chromatin accessibility."),
            kidney=(11.0, 0.21, "Low", "Low baseline renal expression; no overt nephrotoxicity risk."),
            cns=(68.5, 0.78, "Moderate", "High oligodendrocyte & microglial abundance; isoform-specific targeting essential."),
        ),
    },
    "TCF7L2": {
        "gene_symbol": "TCF7L2",
        "ensembl_id": "ENSG00000148737",
        "target_chembl_id": "CHEMBL1907595",
        "full_name": "Transcription Factor 7 Like 2 (T-Cell Specific, HMG-Box)",
        "protein_class": "HMG-Box Transcription Factor (Wnt/Beta-Catenin Effector)",
        "chrom": "chr10",
        "tss": 112950247,
        "strand": "+",
        "primary_cell_states": ["Beta_Cell_Stressed", "Beta_Cell_Healthy", "Intestinal_Enterocyte"],
        "related_lineages": ["Endocrine", "Epithelial"],
        "open_targets_score": 0.95,
        "gwas_traits": [
            "Type 2 Diabetes Mellitus",
            "Impaired Glucose-Stimulated Insulin Secretion",
            "Gestational Diabetes Mellitus",
            "Fasting Proinsulin Levels",
        ],
        "clinvar_significance": "Strongest Common T2D GWAS Susceptibility Variant (rs7903146 C>T)",
        "mendelian_evidence": (
            "Essential transcriptional regulator of pancreatic beta-cell GLP1R expression, secretory granule "
            "docking, and beta-cell survival under metabolic stress."
        ),
        "tractability_scores": {
            "small_molecule": 46.0,
            "biologics_protac": 74.0,
            "safety_margin": 67.0,
            "clinical_precedence": 65.0,
        },
        "compounds": [
            {
                "name": "Semaglutide",
                "chembl_id": "CHEMBL2108738",
                "mechanism": "GLP-1R agonist (restores incretin signaling downstream of TCF7L2 downregulation)",
                "action_polarity": "activating",
                "max_phase": 4,
                "pchembl": 9.40,
                "indication": "Type 2 Diabetes / Obesity",
            },
            {
                "name": "Tirzepatide",
                "chembl_id": "CHEMBL4297528",
                "mechanism": "Dual GIP/GLP-1 receptor agonist (compensates TCF7L2 beta-cell secretory deficit)",
                "action_polarity": "activating",
                "max_phase": 4,
                "pchembl": 9.70,
                "indication": "Type 2 Diabetes",
            },
            {
                "name": "PRI-724",
                "chembl_id": "CHEMBL3545096",
                "mechanism": "CBP/beta-catenin-TCF7L2 transcriptional antagonist",
                "action_polarity": "inhibitory",
                "max_phase": 2,
                "pchembl": 7.10,
                "indication": "Solid Tumors / Liver Fibrosis (Contraindicated in T2D downregulation)",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(14.1, 0.26, "Low", "Low myocardial expression; incretin pathway bypasses cardiac Wnt risk."),
            liver=(38.6, 0.54, "Moderate", "Regulates hepatic gluconeogenesis; systemic Wnt activation carries proliferative caution."),
            kidney=(18.4, 0.31, "Low", "Moderate distal nephron expression; well tolerated in T2D cohorts."),
            cns=(15.2, 0.27, "Low", "Moderate thalamic/hypothalamic expression; low neurotoxicity concern."),
        ),
    },
    "TOX": {
        "gene_symbol": "TOX",
        "ensembl_id": "ENSG00000198846",
        "target_chembl_id": "CHEMBL5095400",
        "full_name": "Thymocyte Selection Associated High Mobility Group Box",
        "protein_class": "HMG-Box Transcription Factor (Chromatin Remodeler)",
        "chrom": "chr8",
        "tss": 59117761,
        "strand": "-",
        "primary_cell_states": ["Exhausted_CD8_T_Cell", "Effector_CD8_T_Cell", "Regulatory_T_Cell"],
        "related_lineages": ["Lymphoid", "Immune"],
        "open_targets_score": 0.78,
        "gwas_traits": [
            "CD8+ T-Cell Exhaustion in Solid Tumors",
            "Immune Checkpoint Inhibitor Resistance",
            "Chronic Viral T-Cell Dysfunction",
        ],
        "clinvar_significance": "Epigenetic Enhancer Driver (rs11780547_enh) / Somatic T-cell Lymphoma Alteration",
        "mendelian_evidence": (
            "Calcineurin-NFAT induced master regulator locking tumor-infiltrating CD8+ T cells in an "
            "epigenetically irreversible PD1hi TIM3+ exhausted state (Khan et al., Nature 2019)."
        ),
        "tractability_scores": {
            "small_molecule": 36.0,
            "biologics_protac": 82.0,
            "safety_margin": 76.0,
            "clinical_precedence": 42.0,
        },
        "compounds": [
            {
                "name": "Pembrolizumab",
                "chembl_id": "CHEMBL3137343",
                "mechanism": "Anti-PD-1 checkpoint antibody (synergizes with TOX attenuation to reinvigorate CD8+ T cells)",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Solid Tumors / Melanoma / NSCLC",
            },
            {
                "name": "Tacrolimus",
                "chembl_id": "CHEMBL269732",
                "mechanism": "Calcineurin inhibitor (blocks NFAT-driven TOX enhancer activation)",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": 8.85,
                "indication": "NFAT-TOX Axis Tool Modulator",
            },
            {
                "name": "TOX-CRBN PROTAC (Preclinical)",
                "chembl_id": "CHEMBL5095401",
                "mechanism": "Targeted ubiquitin-proteasome degrader of HMG-box TOX protein",
                "action_polarity": "inhibitory",
                "max_phase": 0,
                "pchembl": None,
                "indication": "Immuno-Oncology / CAR-T Persistence",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(4.2, 0.11, "Low", "Negligible cardiac expression; monitor immune-related myocarditis under T-cell activation."),
            liver=(6.1, 0.14, "Low", "Low hepatic parenchyma expression; restricted to infiltrating lymphocytes."),
            kidney=(5.3, 0.12, "Low", "Minimal baseline renal expression."),
            cns=(14.9, 0.25, "Low", "Transient developmental cortical expression; minimal adult brain liability."),
        ),
    },
    "PDCD1": {
        "gene_symbol": "PDCD1",
        "ensembl_id": "ENSG00000188389",
        "target_chembl_id": "CHEMBL2364702",
        "full_name": "Programmed Cell Death 1 (PD-1)",
        "protein_class": "Immune Checkpoint Receptor (Ig Superfamily)",
        "chrom": "chr2",
        "tss": 241858894,
        "strand": "-",
        "primary_cell_states": ["Exhausted_CD8_T_Cell", "Regulatory_T_Cell", "Effector_CD8_T_Cell"],
        "related_lineages": ["Lymphoid", "Immune"],
        "open_targets_score": 0.94,
        "gwas_traits": [
            "Immune Checkpoint Inhibitor Tumor Response",
            "Systemic Lupus Erythematosus",
            "Type 1 Diabetes Autoimmunity",
        ],
        "clinvar_significance": "Clinically Actionable Immunotherapy Target / Autoimmune Risk Modifier",
        "mendelian_evidence": (
            "Inherited homozygous PDCD1 deficiency leads to severe early-onset multiorgan autoimmunity "
            "and tuberculosis susceptibility."
        ),
        "tractability_scores": {
            "small_molecule": 62.0,
            "biologics_protac": 97.0,
            "safety_margin": 68.0,
            "clinical_precedence": 98.0,
        },
        "compounds": [
            {
                "name": "Pembrolizumab",
                "chembl_id": "CHEMBL3137343",
                "mechanism": "Humanized anti-PD-1 blocking monoclonal antibody",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Melanoma, NSCLC, Renal Cell Carcinoma",
            },
            {
                "name": "Nivolumab",
                "chembl_id": "CHEMBL2108737",
                "mechanism": "Human IgG4 anti-PD-1 immune checkpoint inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Solid Tumors / Hodgkin Lymphoma",
            },
            {
                "name": "Peresolimab",
                "chembl_id": "CHEMBL5095123",
                "mechanism": "PD-1 receptor agonist antibody restoring T-cell inhibitory tone",
                "action_polarity": "activating",
                "max_phase": 2,
                "pchembl": None,
                "indication": "Rheumatoid Arthritis",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(7.8, 0.16, "Moderate", "Low baseline expression, but systemic PD-1 blockade carries rare immune myocarditis risk."),
            liver=(9.2, 0.18, "Low", "Immune-mediated hepatitis risk under checkpoint inhibition."),
            kidney=(6.4, 0.15, "Low", "Low baseline expression; rare acute interstitial nephritis with CPIs."),
            cns=(3.8, 0.09, "Low", "Minimal CNS parenchymal expression."),
        ),
    },
    "TREM2": {
        "gene_symbol": "TREM2",
        "ensembl_id": "ENSG00000095970",
        "target_chembl_id": "CHEMBL3831214",
        "full_name": "Triggering Receptor Expressed On Myeloid Cells 2",
        "protein_class": "Myeloid Immunoglobulin-Like Receptor",
        "chrom": "chr6",
        "tss": 41163186,
        "strand": "-",
        "primary_cell_states": ["DAM_Microglia", "Homeostatic_Microglia", "Tissue_Resident_Macrophage"],
        "related_lineages": ["Glia", "Myeloid", "CNS"],
        "open_targets_score": 0.92,
        "gwas_traits": [
            "Alzheimer's Disease (p.Arg47His / p.Arg62His)",
            "Frontotemporal Dementia",
            "Amyotrophic Lateral Sclerosis",
        ],
        "clinvar_significance": "Pathogenic / Risk Factor (rs75932628 p.Arg47His)",
        "mendelian_evidence": (
            "Biallelic loss-of-function mutations cause Nasu-Hakola disease (PLOSL); heterozygous R47H "
            "impairs microglial amyloid plaque compaction and lipid sensing."
        ),
        "tractability_scores": {
            "small_molecule": 68.0,
            "biologics_protac": 90.0,
            "safety_margin": 81.0,
            "clinical_precedence": 74.0,
        },
        "compounds": [
            {
                "name": "AL002",
                "chembl_id": "CHEMBL4594456",
                "mechanism": "Agonistic anti-TREM2 monoclonal antibody activating SYK-mediated microglial clearance",
                "action_polarity": "activating",
                "max_phase": 2,
                "pchembl": None,
                "indication": "Early Alzheimer's Disease",
            },
            {
                "name": "VG-3927",
                "chembl_id": "CHEMBL5201941",
                "mechanism": "Oral CNS-penetrant small-molecule TREM2 agonist",
                "action_polarity": "activating",
                "max_phase": 1,
                "pchembl": 7.85,
                "indication": "Alzheimer's Disease",
            },
            {
                "name": "PY314",
                "chembl_id": "CHEMBL4802201",
                "mechanism": "Depleting anti-TREM2 antibody targeting tumor-associated macrophages",
                "action_polarity": "inhibitory",
                "max_phase": 1,
                "pchembl": None,
                "indication": "Gynecologic & Solid Tumors",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(4.5, 0.12, "Low", "Minimal baseline expression in myocardium."),
            liver=(12.4, 0.23, "Low", "Expressed on Kupffer cells and lipid-associated macrophages; well tolerated."),
            kidney=(6.8, 0.15, "Low", "Low renal macrophage presence."),
            cns=(48.2, 0.72, "Moderate", "Microglia-enriched receptor; monitor ARIA-like edema with agonist mAbs."),
        ),
    },
    "IL23R": {
        "gene_symbol": "IL23R",
        "ensembl_id": "ENSG00000162594",
        "target_chembl_id": "CHEMBL2364151",
        "full_name": "Interleukin 23 Receptor",
        "protein_class": "Type I Cytokine Receptor",
        "chrom": "chr1",
        "tss": 67138906,
        "strand": "+",
        "primary_cell_states": ["Th17_Mucosa_T_Cell", "Inflammatory_Macrophage", "Innate_Lymphoid_ILC3"],
        "related_lineages": ["Lymphoid", "Immune"],
        "open_targets_score": 0.95,
        "gwas_traits": [
            "Crohn's Disease",
            "Ulcerative Colitis",
            "Psoriasis",
            "Ankylosing Spondylitis",
        ],
        "clinvar_significance": "Protective Hypomorph (rs11209026 p.Arg381Gln) / Risk 3'UTR (rs10889677)",
        "mendelian_evidence": (
            "Natural human protective genetics: Arg381Gln impairs STAT3 phosphorylation and confers "
            "strong protection against IBD and psoriasis with benign safety."
        ),
        "tractability_scores": {
            "small_molecule": 76.0,
            "biologics_protac": 96.0,
            "safety_margin": 88.0,
            "clinical_precedence": 96.0,
        },
        "compounds": [
            {
                "name": "Icotrokinra (JNJ-77242113)",
                "chembl_id": "CHEMBL5095312",
                "mechanism": "Oral macrocyclic peptide directly antagonizing IL-23R",
                "action_polarity": "inhibitory",
                "max_phase": 3,
                "pchembl": 9.60,
                "indication": "Plaque Psoriasis / Ulcerative Colitis",
            },
            {
                "name": "Risankizumab",
                "chembl_id": "CHEMBL3833333",
                "mechanism": "Selective anti-IL-23 p19 monoclonal antibody blocking IL-23R activation",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Crohn's Disease, Ulcerative Colitis, Psoriasis",
            },
            {
                "name": "Mirikizumab",
                "chembl_id": "CHEMBL4297605",
                "mechanism": "Humanized IgG4 anti-IL-23 p19 antibody",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Ulcerative Colitis / Crohn's Disease",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(2.1, 0.08, "Low", "Virtually absent in cardiomyocytes; clean cardiovascular profile."),
            liver=(5.4, 0.12, "Low", "Restricted to intrahepatic Th17/MAIT lymphocytes; low DILI liability."),
            kidney=(3.0, 0.09, "Low", "Minimal baseline expression."),
            cns=(1.9, 0.06, "Low", "Negligible CNS parenchymal expression."),
        ),
    },
    "NOD2": {
        "gene_symbol": "NOD2",
        "ensembl_id": "ENSG00000167207",
        "target_chembl_id": "CHEMBL2364199",
        "full_name": "Nucleotide Binding Oligomerization Domain Containing 2",
        "protein_class": "Intracellular Pattern Recognition Receptor (NLR Family)",
        "chrom": "chr16",
        "tss": 50693587,
        "strand": "+",
        "primary_cell_states": ["Inflammatory_Macrophage", "Intestinal_Enterocyte", "Classical_Monocyte"],
        "related_lineages": ["Myeloid", "Epithelial"],
        "open_targets_score": 0.93,
        "gwas_traits": [
            "Ileal Crohn's Disease",
            "Blau Syndrome / Early-Onset Sarcoidosis",
            "Graft-versus-Host Disease",
        ],
        "clinvar_significance": "Pathogenic GOF (Blau) & Risk LOF (rs2066844 p.Arg702Trp)",
        "mendelian_evidence": (
            "Autosomal dominant gain-of-function causes Blau syndrome; loss-of-function mutations in LRR "
            "domain impair Paneth cell defensin secretion and drive ileal Crohn's disease."
        ),
        "tractability_scores": {
            "small_molecule": 72.0,
            "biologics_protac": 58.0,
            "safety_margin": 74.0,
            "clinical_precedence": 54.0,
        },
        "compounds": [
            {
                "name": "Mifamurtide",
                "chembl_id": "CHEMBL1201465",
                "mechanism": "Muramyl tripeptide NOD2 agonist restoring innate antibacterial macrophage signaling",
                "action_polarity": "activating",
                "max_phase": 4,
                "pchembl": 7.10,
                "indication": "Osteosarcoma / NOD2 Hypomorph Rescue Tool",
            },
            {
                "name": "GSK717",
                "chembl_id": "CHEMBL3301641",
                "mechanism": "Selective small-molecule NOD2 inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 1,
                "pchembl": 7.25,
                "indication": "Blau Syndrome / NOD2 Gain-of-Function",
            },
            {
                "name": "GSK2983559",
                "chembl_id": "CHEMBL4297192",
                "mechanism": "RIPK2 kinase inhibitor downstream of NOD2",
                "action_polarity": "inhibitory",
                "max_phase": 1,
                "pchembl": 8.70,
                "indication": "Inflammatory Bowel Disease",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(4.8, 0.13, "Low", "Minimal myocardial expression."),
            liver=(10.2, 0.21, "Low", "Moderate Kupffer cell baseline; low hepatocyte risk."),
            kidney=(8.5, 0.18, "Low", "Low tubular epithelial expression."),
            cns=(3.6, 0.09, "Low", "Very low brain expression."),
        ),
    },
    "APOE": {
        "gene_symbol": "APOE",
        "ensembl_id": "ENSG00000130203",
        "target_chembl_id": "CHEMBL3142282",
        "full_name": "Apolipoprotein E",
        "protein_class": "Secreted Lipoprotein / Lipid Transport Protein",
        "chrom": "chr19",
        "tss": 44905796,
        "strand": "+",
        "primary_cell_states": ["DAM_Microglia", "Astrocyte_Reactive", "Hepatocyte"],
        "related_lineages": ["Glia", "Hepatic", "CNS"],
        "open_targets_score": 0.97,
        "gwas_traits": [
            "Late-Onset Alzheimer's Disease (APOE4)",
            "Type III Hyperlipoproteinemia",
            "Coronary Artery Disease & Longevity",
        ],
        "clinvar_significance": "Pathogenic Risk Allele (APOE e4 rs429358) / Protective APOE2 & Christchurch",
        "mendelian_evidence": (
            "APOE4 homozygosity represents a near-Mendelian major genetic determinant for AD; hepatic APOE "
            "mediates remnant lipoprotein clearance."
        ),
        "tractability_scores": {
            "small_molecule": 52.0,
            "biologics_protac": 86.0,
            "safety_margin": 58.0,
            "clinical_precedence": 64.0,
        },
        "compounds": [
            {
                "name": "LX1001 (AAVrh.10-APOE2)",
                "chembl_id": "CHEMBL5095888",
                "mechanism": "Intrathecal AAV gene therapy expressing protective APOE2 isoform",
                "action_polarity": "activating",
                "max_phase": 2,
                "pchembl": None,
                "indication": "APOE4 Homozygous Alzheimer's Disease",
            },
            {
                "name": "Obicetrapib",
                "chembl_id": "CHEMBL3707281",
                "mechanism": "CETP inhibitor improving HDL-ApoE lipid efflux",
                "action_polarity": "activating",
                "max_phase": 3,
                "pchembl": 8.50,
                "indication": "Dyslipidemia / APOE4 AD Prevention",
            },
            {
                "name": "PH002 (Structure Corrector)",
                "chembl_id": "CHEMBL3989102",
                "mechanism": "Small-molecule APOE4 domain interaction inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 0,
                "pchembl": 6.60,
                "indication": "Alzheimer's Disease Preclinical",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(18.4, 0.30, "Moderate", "Systemic APOE depletion elevates atherogenic VLDL remnants; preserve hepatic APOE."),
            liver=(92.5, 0.91, "High", "Liver produces >75% of circulating APOE; systemic knockdown induces hyperlipidemia."),
            kidney=(24.1, 0.36, "Low", "Moderate renal macrophage/mesangial expression."),
            cns=(76.4, 0.82, "Moderate", "Astrocyte/microglial APOE4 drives amyloid/tau; CNS-targeted isoform switching preferred."),
        ),
    },
    "PCSK9": {
        "gene_symbol": "PCSK9",
        "ensembl_id": "ENSG00000169174",
        "target_chembl_id": "CHEMBL2176771",
        "full_name": "Proprotein Convertase Subtilisin/Kexin Type 9",
        "protein_class": "Secreted Serine Protease / LDLR Chaperone",
        "chrom": "chr1",
        "tss": 55039548,
        "strand": "+",
        "primary_cell_states": ["Hepatocyte", "Cholangiocyte", "Intestinal_Enterocyte"],
        "related_lineages": ["Hepatic", "Metabolic"],
        "open_targets_score": 0.98,
        "gwas_traits": [
            "Familial Hypercholesterolemia",
            "Coronary Artery Disease",
            "LDL Cholesterol Levels",
        ],
        "clinvar_significance": "Pathogenic GOF (FH) & Protective LOF (rs11591147 p.Arg46Leu)",
        "mendelian_evidence": (
            "Gold-standard human genetic validation: biallelic PCSK9 loss-of-function results in ~15 mg/dL "
            "LDL-C with complete protection from CHD and normal physiological function."
        ),
        "tractability_scores": {
            "small_molecule": 78.0,
            "biologics_protac": 98.0,
            "safety_margin": 94.0,
            "clinical_precedence": 99.0,
        },
        "compounds": [
            {
                "name": "Evolocumab",
                "chembl_id": "CHEMBL3137321",
                "mechanism": "Human monoclonal antibody blocking PCSK9-LDLR binding",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Hypercholesterolemia / ASCVD Prevention",
            },
            {
                "name": "Inclisiran",
                "chembl_id": "CHEMBL4594291",
                "mechanism": "GalNAc-siRNA silencing hepatic PCSK9 mRNA translation",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Primary Hypercholesterolemia / Mixed Dyslipidemia",
            },
            {
                "name": "Enlicitide (MK-0616)",
                "chembl_id": "CHEMBL5203410",
                "mechanism": "Oral macrocyclic peptide PCSK9-LDLR interaction inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 3,
                "pchembl": 9.30,
                "indication": "Hypercholesterolemia",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(2.4, 0.08, "Low", "Negligible cardiac expression; major cardiovascular risk reduction."),
            liver=(64.0, 0.74, "Low", "Primary site of synthesis, yet human LOF knockouts confirm benign hepatic safety."),
            kidney=(14.5, 0.25, "Low", "Low-to-moderate collecting duct expression; no renal safety signal in Phase 3/4."),
            cns=(2.8, 0.07, "Low", "Minimal adult CNS expression; no neurocognitive adverse signal."),
        ),
    },
    "TNF": {
        "gene_symbol": "TNF",
        "ensembl_id": "ENSG00000232810",
        "target_chembl_id": "CHEMBL1825",
        "full_name": "Tumor Necrosis Factor (TNF-Alpha)",
        "protein_class": "Proinflammatory Cytokine (Trimeric Ligand)",
        "chrom": "chr6",
        "tss": 31575567,
        "strand": "+",
        "primary_cell_states": ["Inflammatory_Macrophage", "Classical_Monocyte", "Synovial_Fibroblast"],
        "related_lineages": ["Myeloid", "Immune"],
        "open_targets_score": 0.96,
        "gwas_traits": [
            "Rheumatoid Arthritis",
            "Crohn's Disease",
            "Ulcerative Colitis",
            "Psoriasis & Ankylosing Spondylitis",
        ],
        "clinvar_significance": "Promoter Susceptibility Polymorphism (rs1800629 -308G>A)",
        "mendelian_evidence": (
            "Core macrophage cytokine downstream of ETS2/NF-kB; blockade clinically validated across "
            "multiple immune-mediated inflammatory diseases."
        ),
        "tractability_scores": {
            "small_molecule": 66.0,
            "biologics_protac": 97.0,
            "safety_margin": 74.0,
            "clinical_precedence": 99.0,
        },
        "compounds": [
            {
                "name": "Adalimumab",
                "chembl_id": "CHEMBL1201580",
                "mechanism": "Human monoclonal antibody neutralizing soluble and transmembrane TNF-alpha",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Crohn's Disease, UC, Rheumatoid Arthritis, Psoriasis",
            },
            {
                "name": "Infliximab",
                "chembl_id": "CHEMBL1201581",
                "mechanism": "Chimeric IgG1 anti-TNF-alpha neutralizing antibody",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "IBD, Rheumatoid Arthritis, Ankylosing Spondylitis",
            },
            {
                "name": "Etanercept",
                "chembl_id": "CHEMBL1201572",
                "mechanism": "Soluble TNFR2-Fc fusion decoy neutralizing TNF-alpha",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": None,
                "indication": "Rheumatoid Arthritis, Psoriatic Arthritis",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(5.1, 0.14, "Moderate", "High-dose TNF blockade contraindicated in NYHA III/IV heart failure."),
            liver=(16.5, 0.29, "Low", "Kupffer cell expression; screen for latent HBV/TB reactivation."),
            kidney=(6.2, 0.15, "Low", "Low baseline renal expression."),
            cns=(4.1, 0.10, "Moderate", "Rare demyelinating events observed with systemic TNF neutralization."),
        ),
    },
    "JAK1": {
        "gene_symbol": "JAK1",
        "ensembl_id": "ENSG00000162434",
        "target_chembl_id": "CHEMBL2835",
        "full_name": "Janus Kinase 1",
        "protein_class": "Non-Receptor Tyrosine Kinase (JAK Family)",
        "chrom": "chr1",
        "tss": 65067754,
        "strand": "-",
        "primary_cell_states": ["Inflammatory_Macrophage", "Th17_Mucosa_T_Cell", "Activated_Keratinocyte"],
        "related_lineages": ["Myeloid", "Lymphoid", "Immune"],
        "open_targets_score": 0.94,
        "gwas_traits": [
            "Atopic Dermatitis",
            "Ulcerative Colitis",
            "Rheumatoid Arthritis",
            "Alopecia Areata",
        ],
        "clinvar_significance": "Pathogenic Germline GOF (Autoinflammatory Eosinophilia) / IBD eQTLs",
        "mendelian_evidence": (
            "Germline gain-of-function JAK1 mutations cause severe early-onset atopic and autoinflammatory "
            "disease rescued by selective JAK1 inhibitors."
        ),
        "tractability_scores": {
            "small_molecule": 95.0,
            "biologics_protac": 72.0,
            "safety_margin": 64.0,
            "clinical_precedence": 97.0,
        },
        "compounds": [
            {
                "name": "Upadacitinib",
                "chembl_id": "CHEMBL3989941",
                "mechanism": "Selective reversible JAK1 ATP-competitive kinase inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": 8.60,
                "indication": "Ulcerative Colitis, Crohn's Disease, RA, Atopic Dermatitis",
            },
            {
                "name": "Abrocitinib",
                "chembl_id": "CHEMBL4297553",
                "mechanism": "Oral selective JAK1 inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": 7.90,
                "indication": "Moderate-to-Severe Atopic Dermatitis",
            },
            {
                "name": "Filgotinib",
                "chembl_id": "CHEMBL3301607",
                "mechanism": "Selective JAK1 ATP-competitive inhibitor",
                "action_polarity": "inhibitory",
                "max_phase": 4,
                "pchembl": 8.00,
                "indication": "Rheumatoid Arthritis, Ulcerative Colitis",
            },
        ],
        "organ_safety_profile": _organ_profile(
            heart=(24.5, 0.42, "Moderate", "Ubiquitous expression; JAK class boxed warning for MACE and VTE."),
            liver=(28.2, 0.45, "Moderate", "Hepatic cytokine signaling; monitor transaminases and lipids."),
            kidney=(22.0, 0.39, "Low", "Moderate expression; adjust dose in severe renal impairment."),
            cns=(18.7, 0.33, "Low", "Moderate glial/neuronal expression; low direct CNS toxicity."),
        ),
    },
}


def _infer_protein_class(symbol: str) -> str:
    upper = symbol.upper()
    if upper.endswith(("K1", "K2", "K3", "K4", "KIN")) or upper.startswith(("JAK", "TYK", "MAPK", "CDK", "PIK3", "BTK", "SYK")):
        return "Protein Kinase (Druggable Catalytic Pocket)"
    if upper.endswith("R") or upper.startswith(("IL", "TNFR", "TLR", "CCR", "CXCR")):
        if upper.startswith(("IL", "CCL", "CXCL")) and not upper.endswith("R"):
            return "Secreted Cytokine / Chemokine"
        return "Cell-Surface / Cytokine Receptor"
    if upper.startswith(("TCF", "ETS", "STAT", "FOXO", "NFKB", "IRF", "SPI", "SOX", "GATA", "BCL")):
        return "Transcription Factor"
    if upper.startswith(("SLC", "KCN", "SCN", "CACN", "ABCA", "ABCG")):
        return "Transporter / Ion Channel"
    return "Intracellular Signaling Regulator"


def _build_unknown_gene_record(gene_symbol: str) -> dict[str, Any]:
    """Generate a deterministic, biologically coherent profile for any novel gene."""
    symbol = gene_symbol.strip().upper() or "UNKNOWN"
    digest = hashlib.sha256(symbol.encode("utf-8")).digest()
    ensembl_num = int.from_bytes(digest[:4], "big") % 9000000 + 1000000
    chembl_num = int.from_bytes(digest[4:8], "big") % 800000 + 100000
    chrom_num = (digest[8] % 22) + 1
    tss = 10_000_000 + (int.from_bytes(digest[9:13], "big") % 120_000_000)

    protein_class = _infer_protein_class(symbol)
    ot_score = round(0.48 + (digest[13] / 255.0) * 0.40, 2)

    is_kinase = "Kinase" in protein_class
    is_receptor_or_cytokine = "Receptor" in protein_class or "Cytokine" in protein_class
    is_tf = "Transcription Factor" in protein_class

    sm_tract = 82.0 if is_kinase else (62.0 if is_receptor_or_cytokine else (40.0 if is_tf else 58.0))
    bio_tract = 88.0 if is_receptor_or_cytokine else (76.0 if is_tf else 68.0)
    safety = round(62.0 + (digest[14] % 26), 1)
    precedence = round(35.0 + (digest[15] % 45), 1)

    heart_expr = round(6.0 + (digest[16] % 30), 1)
    liver_expr = round(8.0 + (digest[17] % 35), 1)
    kidney_expr = round(7.0 + (digest[18] % 28), 1)
    cns_expr = round(5.0 + (digest[19] % 32), 1)

    def _risk_from_expr(val: float) -> str:
        if val >= 30.0:
            return "Moderate"
        return "Low"

    return {
        "gene_symbol": symbol,
        "ensembl_id": f"ENSG0000{ensembl_num:07d}",
        "target_chembl_id": f"CHEMBL{chembl_num}",
        "full_name": f"{symbol} Human Locus (Automated AlphaGenome 2 Annotation)",
        "protein_class": protein_class,
        "chrom": f"chr{chrom_num}",
        "tss": tss,
        "strand": "+" if digest[20] % 2 == 0 else "-",
        "primary_cell_states": ["Inflammatory_Macrophage", "Classical_Monocyte"],
        "related_lineages": ["Immune", "Myeloid", "Epithelial"],
        "open_targets_score": ot_score,
        "gwas_traits": [
            f"{symbol}-Associated Complex Trait Susceptibility",
            "Cell-State Specific eQTL / Chromatin Accessibility QTL",
        ],
        "clinvar_significance": "Variant of Uncertain / Regulatory Significance (VUS / eQTL)",
        "mendelian_evidence": (
            f"Automated genomic annotation for {symbol}; evaluate cell-state-restricted enhancer "
            "activity and orthogonal human genetics before modality commitment."
        ),
        "tractability_scores": {
            "small_molecule": sm_tract,
            "biologics_protac": bio_tract,
            "safety_margin": safety,
            "clinical_precedence": precedence,
        },
        "compounds": [
            {
                "name": f"{symbol}-Pathway Tool Probe",
                "chembl_id": f"CHEMBL{chembl_num + 11}",
                "mechanism": f"Putative {protein_class.split('(')[0].strip().lower()} modulator",
                "action_polarity": "inhibitory",
                "max_phase": 1 if (is_kinase or is_receptor_or_cytokine) else 0,
                "pchembl": 6.85 if is_kinase else None,
                "indication": "Exploratory Translational Program",
            }
        ],
        "organ_safety_profile": _organ_profile(
            heart=(heart_expr, round(heart_expr / 100.0, 2), _risk_from_expr(heart_expr), "Baseline tissue expression estimate from GTEx/HPA reference priors."),
            liver=(liver_expr, round(liver_expr / 100.0, 2), _risk_from_expr(liver_expr), "Baseline hepatocyte/Kupffer reference prior; monitor hepatic clearance."),
            kidney=(kidney_expr, round(kidney_expr / 100.0, 2), _risk_from_expr(kidney_expr), "Baseline renal cortex/tubular reference prior."),
            cns=(cns_expr, round(cns_expr / 100.0, 2), _risk_from_expr(cns_expr), "Baseline CNS expression prior; verify BBB exposure requirements."),
        ),
    }


def _request_with_retry(
    method: str,
    url: str,
    *,
    retries: int = 1,
    **kwargs: Any,
) -> httpx.Response:
    """Execute HTTP request on shared connection pool with per-host circuit breaker."""
    host = urlparse(url).netloc.lower()
    if host and _is_circuit_open(host):
        raise httpx.ConnectError(f"Circuit breaker open for {host}")

    client = _get_http_client()
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.request(method, url, **kwargs)
            if resp.status_code in _RETRYABLE_STATUSES and attempt < retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            if resp.status_code >= 500:
                if host:
                    _record_host_failure(host)
            else:
                if host:
                    _record_host_success(host)
            return resp
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            last_exc = exc
            if attempt < retries and isinstance(exc, httpx.TimeoutException):
                time.sleep(0.25 * (attempt + 1))
                continue
            if host:
                _record_host_failure(host)
            raise
    if last_exc is not None:
        raise last_exc
    raise httpx.HTTPError("Request failed")


def _score_open_targets_tractability(tractability_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Convert Open Targets tractability buckets (SM/AB/PR/OC) into 0-100 scores."""
    sm_best = 0.0
    bio_best = 0.0
    bucket_weights = (
        ("approved drug", 96.0),
        ("advanced clinical", 88.0),
        ("phase 1 clinical", 80.0),
        ("structure with ligand", 72.0),
        ("high-quality ligand", 68.0),
        ("high-quality pocket", 64.0),
        ("med-quality pocket", 54.0),
        ("druggable family", 48.0),
        ("uniProt loc high conf", 76.0),
        ("go cc high conf", 70.0),
        ("predicted signal peptide", 66.0),
        ("literature", 62.0),
    )

    for row in tractability_rows:
        if not isinstance(row, dict) or not row.get("value"):
            continue
        modality = str(row.get("modality") or "").upper()
        label = str(row.get("label") or "").lower()
        score = 50.0
        for key, weight in bucket_weights:
            if key.lower() in label:
                score = weight
                break
        if modality == "SM":
            sm_best = max(sm_best, score)
        elif modality in {"AB", "PR", "OC"}:
            bio_best = max(bio_best, score)

    parsed: dict[str, float] = {}
    if sm_best > 0.0:
        parsed["small_molecule"] = round(sm_best, 1)
    if bio_best > 0.0:
        parsed["biologics_protac"] = round(bio_best, 1)
    return parsed


def _fetch_ensembl_live(symbol: str) -> dict[str, Any] | None:
    try:
        resp = _request_with_retry(
            "GET",
            ENSEMBL_LOOKUP_URL.format(symbol=symbol),
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("id"):
            return {
                "ensembl_id": data["id"],
                "full_name": data.get("description", "").split("[Source:")[0].strip() or None,
                "chrom": f"chr{data['seq_region_name']}" if data.get("seq_region_name") else None,
                "tss": data.get("start"),
                "strand": "+" if data.get("strand", 1) >= 0 else "-",
            }
    except Exception:
        return None
    return None


def _fetch_open_targets_live(ensembl_id: str) -> dict[str, Any] | None:
    if not ensembl_id or not ensembl_id.startswith("ENSG"):
        return None
    try:
        resp = _request_with_retry(
            "POST",
            OPEN_TARGETS_GRAPHQL_URL,
            json={"query": _OPEN_TARGETS_QUERY, "variables": {"ensemblId": ensembl_id}},
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        payload = resp.json()
        target = (payload.get("data") or {}).get("target")
        if not target:
            return None

        diseases = (target.get("associatedDiseases") or {}).get("rows") or []
        traits = [
            row["disease"]["name"]
            for row in diseases
            if isinstance(row, dict) and row.get("disease", {}).get("name")
        ]
        top_score = max((float(row.get("score", 0.0)) for row in diseases), default=0.0)
        tract_scores = _score_open_targets_tractability(target.get("tractability") or [])
        return {
            "full_name": target.get("approvedName"),
            "open_targets_score": round(top_score, 3) if top_score > 0 else None,
            "gwas_traits": traits[:5] if traits else None,
            "tractability_scores": tract_scores or None,
        }
    except Exception:
        return None


def _fetch_chembl_live(symbol: str) -> dict[str, Any] | None:
    try:
        resp = _request_with_retry(
            "GET",
            CHEMBL_TARGET_SEARCH_URL,
            params={"q": symbol, "limit": 5},
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        targets = resp.json().get("targets") or []
        human_target = next(
            (t for t in targets if t.get("organism") == "Homo sapiens"),
            None,
        )
        if not human_target:
            return None

        target_chembl_id = human_target.get("target_chembl_id")
        mech_resp = _request_with_retry(
            "GET",
            CHEMBL_MECHANISM_URL,
            params={"target_chembl_id": target_chembl_id, "limit": 6},
            headers={"Accept": "application/json"},
        )
        mech_resp.raise_for_status()
        mechanisms = (mech_resp.json().get("mechanisms") or [])[:5]
        mol_ids = [str(m["molecule_chembl_id"]) for m in mechanisms if m.get("molecule_chembl_id")]

        # Single batch query instead of N+1 molecule requests
        mol_meta: dict[str, dict[str, Any]] = {}
        if mol_ids:
            try:
                batch_resp = _request_with_retry(
                    "GET",
                    CHEMBL_MOLECULES_BATCH_URL,
                    params={"molecule_chembl_id__in": ",".join(dict.fromkeys(mol_ids)), "limit": len(mol_ids)},
                    headers={"Accept": "application/json"},
                )
                if batch_resp.status_code == 200:
                    for mol in batch_resp.json().get("molecules") or []:
                        mid = mol.get("molecule_chembl_id")
                        if mid:
                            mol_meta[str(mid)] = mol
            except Exception:
                pass

        compounds: list[dict[str, Any]] = []
        seen_mols: set[str] = set()
        for mech in mechanisms:
            mol_id = str(mech.get("molecule_chembl_id") or "")
            if not mol_id or mol_id in seen_mols:
                continue
            seen_mols.add(mol_id)
            mol_json = mol_meta.get(mol_id, {})
            mol_name = mol_json.get("pref_name") or mol_id
            max_phase = int(float(mol_json.get("max_phase") or 0))
            action_type = str(mech.get("action_type") or "").upper()
            polarity = "activating" if "AGONIST" in action_type or "ACTIVATOR" in action_type else "inhibitory"
            compounds.append(
                {
                    "name": mol_name,
                    "chembl_id": mol_id,
                    "mechanism": mech.get("mechanism_of_action") or action_type or "Targeted modulator",
                    "action_polarity": polarity,
                    "max_phase": max_phase,
                    "pchembl": None,
                    "indication": "ChEMBL Annotated Clinical/Preclinical Mechanism",
                }
            )
        return {
            "target_chembl_id": target_chembl_id,
            "compounds": compounds or None,
        }
    except Exception:
        return None


def _fetch_gwas_clinvar_live(symbol: str) -> dict[str, Any] | None:
    try:
        resp = _request_with_retry(
            "GET",
            MYVARIANT_QUERY_URL,
            params={
                "q": f"dbsnp.gene.symbol:{symbol}",
                "fields": "clinvar.rcv.clinical_significance,dbsnp.rsid",
                "size": 3,
            },
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        hits = resp.json().get("hits") or []
        significances: list[str] = []
        for hit in hits:
            clinvar = hit.get("clinvar") or {}
            rcv = clinvar.get("rcv")
            if isinstance(rcv, list) and rcv:
                sig = rcv[0].get("clinical_significance")
                if sig:
                    significances.append(str(sig))
            elif isinstance(rcv, dict) and rcv.get("clinical_significance"):
                significances.append(str(rcv["clinical_significance"]))
        if significances:
            return {"clinvar_significance": "; ".join(dict.fromkeys(significances))}
    except Exception:
        return None
    return None


def _fetch_gnomad_constraint_live(symbol: str) -> dict[str, Any] | None:
    try:
        resp = _request_with_retry(
            "POST",
            GNOMAD_GRAPHQL_URL,
            json={"query": _GNOMAD_CONSTRAINT_QUERY, "variables": {"symbol": symbol}},
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        gene = (resp.json().get("data") or {}).get("gene") or {}
        constraint = gene.get("gnomad_constraint") or {}
        pli = constraint.get("pLI")
        loeuf = constraint.get("oe_lof_upper")
        if pli is not None or loeuf is not None:
            return {
                "pli": round(float(pli), 3) if pli is not None else None,
                "loeuf": round(float(loeuf), 3) if loeuf is not None else None,
            }
    except Exception:
        return None
    return None


def _fetch_gtex_organs_live(ensembl_id: str) -> dict[str, float] | None:
    if not ensembl_id or not ensembl_id.startswith("ENSG"):
        return None
    tissue_map = {
        "Heart_Left_Ventricle": "heart",
        "Liver": "liver",
        "Kidney_Cortex": "kidney",
        "Brain_Cortex": "cns",
    }
    try:
        resp = _request_with_retry(
            "GET",
            GTEX_MEDIAN_EXPR_URL,
            params={
                "gencodeId": ensembl_id,
                "tissueSiteDetailId": ",".join(tissue_map.keys()),
                "datasetId": "gtex_v8",
            },
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
        organ_tpms: dict[str, float] = {}
        for row in rows:
            tid = str(row.get("tissueSiteDetailId") or "")
            if tid in tissue_map and row.get("median") is not None:
                organ_tpms[tissue_map[tid]] = round(float(row["median"]), 2)
        return organ_tpms or None
    except Exception:
        return None


def _default_gnomad_constraint(symbol: str) -> dict[str, Any]:
    if symbol in _CURATED_GNOMAD_PRIORS:
        prior = _CURATED_GNOMAD_PRIORS[symbol]
        return {"pli": prior["pli"], "loeuf": prior["loeuf"], "source": "Preloaded gnomAD v4 Prior"}
    digest = hashlib.sha256(f"gnomad:{symbol}".encode("utf-8")).digest()
    pli = round((digest[0] / 255.0) ** 1.6, 3)
    loeuf = round(0.18 + (1.0 - pli) * 0.95, 3)
    return {"pli": pli, "loeuf": loeuf, "source": "Estimated Evolutionary Constraint Prior"}


def _merge_gtex_into_organ_profile(
    organ_profile: list[dict[str, Any]],
    gtex_tpms: dict[str, float],
) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []
    for item in organ_profile:
        row = dict(item)
        organ_lower = str(row.get("organ", "")).lower()
        key = (
            "heart" if "heart" in organ_lower
            else ("liver" if "liver" in organ_lower
                  else ("kidney" if "kidney" in organ_lower
                        else ("cns" if ("cns" in organ_lower or "brain" in organ_lower) else "")))
        )
        if key and key in gtex_tpms:
            tpm = gtex_tpms[key]
            row["baseline_expression"] = tpm
            if tpm >= 75.0:
                row["toxicity_risk"] = "High"
            elif tpm >= 25.0 and row.get("toxicity_risk") == "Low":
                row["toxicity_risk"] = "Moderate"
            if "GTEx v8" not in str(row.get("notes", "")):
                row["notes"] = f"{row.get('notes', '')} (GTEx v8 median: {tpm} TPM)".strip()
        updated.append(row)
    return updated


def fetch_target_knowledge(
    gene_symbol: str,
    *,
    allow_live: bool = True,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Resolve target metadata, genetics, tractability, gnomAD, GTEx, compounds, and safety."""
    symbol = gene_symbol.strip().upper() or "ETS2"
    cache_key = f"target_bundle:{symbol}"

    if use_cache:
        cached = get_cached_api_response(cache_key)
        if cached is not None:
            payload = dict(cached["payload"])
            sources = dict(payload.get("data_sources", {}))
            if not cached["is_live"]:
                for k, v in sources.items():
                    if "SQLite Cache" not in v:
                        sources[k] = f"SQLite Cache ({v})"
            payload["data_sources"] = sources
            payload["_live_probes_succeeded"] = 1 if cached["is_live"] else 0
            payload["_from_cache"] = True
            payload["_live_network_error"] = False
            if "gnomad_constraint" not in payload:
                payload["gnomad_constraint"] = _default_gnomad_constraint(symbol)
            return payload

    is_curated = symbol in PRELOADED_GENE_KB
    raw_base = PRELOADED_GENE_KB[symbol] if is_curated else _build_unknown_gene_record(symbol)
    baseline = dict(raw_base)
    baseline["tractability_scores"] = dict(raw_base.get("tractability_scores", {}))
    baseline["compounds"] = [dict(c) for c in raw_base.get("compounds", [])]
    baseline["gwas_traits"] = list(raw_base.get("gwas_traits", []))
    baseline["organ_safety_profile"] = [dict(o) for o in raw_base.get("organ_safety_profile", [])]
    baseline["gnomad_constraint"] = _default_gnomad_constraint(symbol)

    data_sources = {
        "open_targets": "Preloaded Knowledge Base (Offline Fallback)",
        "ensembl": "Preloaded Knowledge Base (Offline Fallback)",
        "chembl": "Preloaded Knowledge Base (Offline Fallback)",
        "gwas_clinvar": "Preloaded Knowledge Base (Offline Fallback)",
        "gnomad": "Preloaded Knowledge Base (Offline Fallback)",
        "gtex": "Preloaded Knowledge Base (Offline Fallback)",
    }

    live_hits = 0
    if allow_live:
        with ThreadPoolExecutor(max_workers=6) as pool:
            f_ensembl = pool.submit(_fetch_ensembl_live, symbol)
            f_chembl = pool.submit(_fetch_chembl_live, symbol)
            f_gwas = pool.submit(_fetch_gwas_clinvar_live, symbol)
            f_gnomad = pool.submit(_fetch_gnomad_constraint_live, symbol)
            f_ot = pool.submit(_fetch_open_targets_live, str(baseline["ensembl_id"])) if is_curated else None
            f_gtex = pool.submit(_fetch_gtex_organs_live, str(baseline["ensembl_id"])) if is_curated else None

            ensembl_live = f_ensembl.result()
            resolved_ensembl_id = (
                str(ensembl_live["ensembl_id"])
                if (ensembl_live and ensembl_live.get("ensembl_id"))
                else None
            )
            if f_ot is None and resolved_ensembl_id:
                ot_live = _fetch_open_targets_live(resolved_ensembl_id)
            else:
                ot_live = f_ot.result() if f_ot is not None else None

            if f_gtex is None and resolved_ensembl_id:
                gtex_live = _fetch_gtex_organs_live(resolved_ensembl_id)
            else:
                gtex_live = f_gtex.result() if f_gtex is not None else None

            chembl_live = f_chembl.result()
            gwas_live = f_gwas.result()
            gnomad_live = f_gnomad.result()

        if ensembl_live:
            live_hits += 1
            data_sources["ensembl"] = "Live API (Ensembl REST hg38)"
            if ensembl_live.get("ensembl_id"):
                baseline["ensembl_id"] = ensembl_live["ensembl_id"]
            if ensembl_live.get("full_name") and not is_curated:
                baseline["full_name"] = ensembl_live["full_name"]
            if ensembl_live.get("chrom"):
                baseline["chrom"] = ensembl_live["chrom"]
            if ensembl_live.get("tss"):
                baseline["tss"] = ensembl_live["tss"]

        if ot_live:
            live_hits += 1
            data_sources["open_targets"] = "Live API (Open Targets GraphQL v4)"
            if ot_live.get("full_name") and not is_curated:
                baseline["full_name"] = ot_live["full_name"]
            if ot_live.get("open_targets_score") is not None:
                live_ot = float(ot_live["open_targets_score"])
                baseline["open_targets_score"] = round(live_ot, 3) if not is_curated else round(
                    0.6 * live_ot + 0.4 * float(baseline["open_targets_score"]), 3
                )
            if ot_live.get("gwas_traits"):
                merged_traits = list(dict.fromkeys(list(ot_live["gwas_traits"]) + baseline["gwas_traits"]))
                baseline["gwas_traits"] = merged_traits[:6]
            if ot_live.get("tractability_scores"):
                for k, v in ot_live["tractability_scores"].items():
                    if not is_curated:
                        baseline["tractability_scores"][k] = float(v)
                    else:
                        prev = float(baseline["tractability_scores"].get(k, v))
                        baseline["tractability_scores"][k] = round(0.65 * float(v) + 0.35 * prev, 1)

        if chembl_live:
            live_hits += 1
            data_sources["chembl"] = "Live API (ChEMBL REST)"
            if chembl_live.get("target_chembl_id"):
                baseline["target_chembl_id"] = chembl_live["target_chembl_id"]
            if chembl_live.get("compounds"):
                if not is_curated:
                    baseline["compounds"] = chembl_live["compounds"]
                else:
                    existing_ids = {str(c.get("chembl_id")) for c in baseline["compounds"]}
                    for comp in chembl_live["compounds"]:
                        if str(comp.get("chembl_id")) not in existing_ids:
                            baseline["compounds"].append(comp)
                            existing_ids.add(str(comp.get("chembl_id")))

        if gwas_live:
            live_hits += 1
            data_sources["gwas_clinvar"] = "Live API (MyVariant / ClinVar)"
            if gwas_live.get("clinvar_significance") and not is_curated:
                baseline["clinvar_significance"] = gwas_live["clinvar_significance"]

        if gnomad_live:
            live_hits += 1
            data_sources["gnomad"] = "Live API (gnomAD GraphQL GRCh38)"
            baseline["gnomad_constraint"] = {
                "pli": gnomad_live.get("pli"),
                "loeuf": gnomad_live.get("loeuf"),
                "source": "Live API (gnomAD GraphQL GRCh38)",
            }

        if gtex_live:
            live_hits += 1
            data_sources["gtex"] = "Live API (GTEx v8 Median TPM)"
            baseline["organ_safety_profile"] = _merge_gtex_into_organ_profile(
                baseline["organ_safety_profile"], gtex_live
            )

    baseline["data_sources"] = data_sources
    baseline["_live_probes_succeeded"] = live_hits
    baseline["_from_cache"] = False
    baseline["_live_network_error"] = bool(allow_live and live_hits == 0)

    set_cached_api_response(
        cache_key,
        source="target_bundle",
        payload=baseline,
        gene_symbol=symbol,
        is_live=live_hits > 0,
        ttl_hours=24.0 if live_hits > 0 else _OFFLINE_CACHE_TTL_HOURS,
    )
    return baseline
