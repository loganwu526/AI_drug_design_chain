"""Adapter 1: AlphaGenome2 -> CellGemma-e4b Raw Completion & ExpressionDecoder."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from libs.schemas.handoff import (
    AG2ToCellGemmaInput,
    CellGemmaPromptPayload,
    DecodedExpressionShift,
)

DEFAULT_VOCAB_PARQUET_PATH = Path(
    os.getenv("REFDATA_DIR", "/data/refdata")
) / "gencode" / "hgnc_ensembl_20k.parquet"

DEFAULT_DECODERS_DIR = Path(
    os.getenv("REFDATA_DIR", "/data/refdata")
) / "models" / "cellgemma-decoders"

_ENSEMBL_RE = re.compile(r"^(ENSG\d+)(?:\.\d+)?$", re.IGNORECASE)

# Deterministic fallback vocabulary covering core cancer, immune, metabolic,
# stress, and housekeeping genes along with canonical Ensembl IDs.
_BUILTIN_ENSEMBL_TO_HGNC: dict[str, str] = {
    "ENSG00000133703": "KRAS",
    "ENSG00000146648": "EGFR",
    "ENSG00000162434": "JAK1",
    "ENSG00000157557": "ETS2",
    "ENSG00000232810": "TNF",
    "ENSG00000125538": "IL1B",
    "ENSG00000141510": "TP53",
    "ENSG00000111640": "GAPDH",
    "ENSG00000164305": "CASP3",
    "ENSG00000175197": "DDIT3",
    "ENSG00000075624": "ACTB",
    "ENSG00000089157": "RPLP0",
    "ENSG00000166710": "B2M",
    "ENSG00000206503": "HLA-A",
    "ENSG00000234745": "HLA-B",
    "ENSG00000109320": "NFKB1",
    "ENSG00000173039": "RELA",
    "ENSG00000168610": "STAT3",
    "ENSG00000100030": "MAPK1",
    "ENSG00000169032": "MAP2K1",
    "ENSG00000177606": "JUN",
    "ENSG00000170345": "FOS",
    "ENSG00000169429": "CXCL8",
    "ENSG00000108691": "CCL2",
    "ENSG00000277632": "CCL3",
    "ENSG00000136244": "IL6",
    "ENSG00000162711": "NLRP3",
    "ENSG00000073756": "PTGS2",
    "ENSG00000171791": "BCL2",
    "ENSG00000204389": "HSPA1A",
    "ENSG00000128272": "ATF4",
    "ENSG00000124762": "CDKN1A",
    "ENSG00000112715": "VEGFA",
    "ENSG00000157764": "BRAF",
    "ENSG00000121879": "PIK3CA",
    "ENSG00000142208": "AKT1",
    "ENSG00000198793": "MTOR",
    "ENSG00000141736": "ERBB2",
    "ENSG00000105976": "MET",
    "ENSG00000171094": "ALK",
    "ENSG00000047936": "ROS1",
    "ENSG00000165731": "RET",
    "ENSG00000135446": "CDK4",
    "ENSG00000105810": "CDK6",
    "ENSG00000143799": "PARP1",
    "ENSG00000136997": "MYC",
    "ENSG00000171862": "PTEN",
    "ENSG00000139687": "RB1",
    "ENSG00000012048": "BRCA1",
    "ENSG00000139618": "BRCA2",
    "ENSG00000136634": "IL10",
    "ENSG00000105329": "TGFB1",
    "ENSG00000111537": "IFNG",
    "ENSG00000100453": "GZMB",
    "ENSG00000180644": "PRF1",
    "ENSG00000188389": "PDCD1",
    "ENSG00000120217": "CD274",
    "ENSG00000095970": "TREM2",
    "ENSG00000130203": "APOE",
    "ENSG00000165025": "SYK",
    "ENSG00000113161": "HMGCR",
    "ENSG00000130164": "LDLR",
    "ENSG00000169174": "PCSK9",
    "ENSG00000132170": "PPARG",
    "ENSG00000118785": "SPP1",
    "ENSG00000169432": "SCN9A",
    "ENSG00000151012": "SLC7A11",
    "ENSG00000148773": "MKI67",
    "ENSG00000131747": "TOP2A",
    "ENSG00000117399": "CDC20",
    "ENSG00000178999": "AURKB",
    "ENSG00000145386": "CCNA2",
    "ENSG00000110092": "CCND1",
    "ENSG00000134057": "CCNB1",
    "ENSG00000126458": "RRAS",
    "ENSG00000101412": "E2F1",
    "ENSG00000105173": "CCNE1",
    "ENSG00000100401": "RANGAP1",
    "ENSG00000140968": "IRF8",
    "ENSG00000115415": "STAT1",
    "ENSG00000170581": "STAT2",
    "ENSG00000168394": "TAP1",
    "ENSG00000110848": "CD69",
    "ENSG00000163599": "CTLA4",
    "ENSG00000181847": "TIGIT",
    "ENSG00000089692": "LAG3",
    "ENSG00000149294": "NCAM1",
    "ENSG00000160712": "IL6R",
    "ENSG00000138685": "FGF2",
    "ENSG00000113578": "FGF1",
    "ENSG00000106688": "SLC1A1",
    "ENSG00000120129": "DUSP1",
    "ENSG00000139318": "DUSP6",
    "ENSG00000108179": "PPIF",
    "ENSG00000137193": "PIM1",
    "ENSG00000136158": "SPRY2",
    "ENSG00000172057": "ORAI1",
    "ENSG00000146072": "TNFRSF21",
    "ENSG00000067182": "TNFRSF1A",
    "ENSG00000185624": "P4HB",
}

_BUILTIN_HGNC_SET: set[str] = set(_BUILTIN_ENSEMBL_TO_HGNC.values())
_BUILTIN_HGNC_TO_ENSEMBL: dict[str, str] = {
    sym: ens for ens, sym in _BUILTIN_ENSEMBL_TO_HGNC.items()
}

_BUILTIN_BASELINE_EXPRESSION: dict[str, float] = {
    "GAPDH": 10.2,
    "ACTB": 10.0,
    "RPLP0": 9.8,
    "B2M": 8.9,
    "HLA-A": 8.5,
    "HLA-B": 8.2,
    "KRAS": 6.4,
    "EGFR": 6.1,
    "JAK1": 5.8,
    "STAT3": 5.9,
    "NFKB1": 6.0,
    "RELA": 5.7,
    "MAPK1": 5.6,
    "MAP2K1": 5.2,
    "ETS2": 5.4,
    "TNF": 5.1,
    "IL1B": 5.0,
    "IL6": 4.6,
    "MYC": 5.3,
    "TP53": 5.5,
    "BCL2": 4.8,
    "CASP3": 3.2,
    "DDIT3": 2.9,
    "HSPA1A": 4.1,
    "ATF4": 4.0,
}

_DEFAULT_DISEASE_SIGNATURE: dict[str, float] = {
    "KRAS": 1.4,
    "EGFR": 1.3,
    "JAK1": 1.3,
    "STAT3": 1.2,
    "MAPK1": 1.1,
    "MAP2K1": 1.1,
    "DUSP6": 1.0,
    "ETS2": 1.3,
    "TNF": 1.5,
    "IL1B": 1.5,
    "IL6": 1.4,
    "CXCL8": 1.3,
    "CCL2": 1.2,
    "NFKB1": 1.2,
    "MYC": 1.3,
    "CCND1": 1.1,
    "MKI67": 1.1,
    "BCL2": 0.9,
    "IL10": -0.9,
    "TP53": -0.8,
    "CDKN1A": -0.7,
}

_STRESS_GENES = ("CASP3", "DDIT3", "HSPA1A", "ATF4")


def normalize_ensembl_id(raw_id: str) -> str:
    """Strip Ensembl version suffix (e.g. ENSG00000133703.15 -> ENSG00000133703)."""
    cleaned = str(raw_id or "").strip()
    if not cleaned:
        return ""
    match = _ENSEMBL_RE.match(cleaned)
    if match:
        return match.group(1).upper()
    return cleaned.upper()


def _load_20k_vocab(vocab_parquet_path: str | Path | None = None) -> tuple[dict[str, str], dict[str, str], list[str], str]:
    """Load offline HGNC-Ensembl 20k vocabulary or deterministic built-in fallback."""
    target_path = Path(vocab_parquet_path) if vocab_parquet_path else DEFAULT_VOCAB_PARQUET_PATH
    if target_path.exists():
        try:
            import pyarrow.parquet as pq  # type: ignore

            table = pq.read_table(target_path)
            cols = {name.lower(): name for name in table.column_names}
            ens_col = cols.get("ensembl_id") or cols.get("ensembl") or cols.get("gene_id")
            sym_col = cols.get("hgnc_symbol") or cols.get("gene_symbol") or cols.get("symbol")
            if ens_col and sym_col:
                ens_list = table[ens_col].to_pylist()
                sym_list = table[sym_col].to_pylist()
                ens_to_sym: dict[str, str] = {}
                sym_to_ens: dict[str, str] = {}
                ordered_syms: list[str] = []
                for raw_ens, raw_sym in zip(ens_list, sym_list):
                    ens = normalize_ensembl_id(str(raw_ens or ""))
                    sym = str(raw_sym or "").strip().upper()
                    if sym:
                        if ens.startswith("ENSG"):
                            ens_to_sym[ens] = sym
                            sym_to_ens.setdefault(sym, ens)
                        if sym not in ordered_syms:
                            ordered_syms.append(sym)
                if ordered_syms:
                    return ens_to_sym, sym_to_ens, ordered_syms, f"parquet:{target_path}"
        except Exception:
            pass

    ordered = list(_BUILTIN_ENSEMBL_TO_HGNC.values())
    return (
        dict(_BUILTIN_ENSEMBL_TO_HGNC),
        dict(_BUILTIN_HGNC_TO_ENSEMBL),
        ordered,
        "builtin_deterministic_vocab",
    )


def map_to_20k_vocab(
    expr_map: dict[str, float],
    vocab_parquet_path: str | Path | None = None,
    top_k: int = 1000,
) -> dict[str, Any]:
    """Map Ensembl/HGNC gene counts to 20k vocabulary, apply CP10K + ln(1+x), and select top genes.

    Genes are sorted in descending normalized expression order. If fewer than `top_k`
    genes are supplied, valid baseline genes from the vocabulary are appended
    deterministically up to `min(top_k, len(vocab))`.
    """
    ens_to_sym, sym_to_ens, vocab_ordered, vocab_source = _load_20k_vocab(vocab_parquet_path)
    vocab_sym_set = set(vocab_ordered)

    raw_mapped: dict[str, float] = {}
    mapped_ensembl_ids: list[str] = []

    for raw_key, raw_val in (expr_map or {}).items():
        norm_key = normalize_ensembl_id(raw_key)
        if not norm_key:
            continue
        if norm_key in ens_to_sym:
            symbol = ens_to_sym[norm_key]
            ens_id = norm_key
        elif norm_key in vocab_sym_set:
            symbol = norm_key
            ens_id = sym_to_ens.get(symbol, "")
        else:
            continue

        val = max(0.0, float(raw_val))
        raw_mapped[symbol] = raw_mapped.get(symbol, 0.0) + val
        if ens_id and ens_id not in mapped_ensembl_ids:
            mapped_ensembl_ids.append(ens_id)

    total_counts = sum(raw_mapped.values())
    normalized: dict[str, float] = {}
    if total_counts > 0.0:
        for sym, val in raw_mapped.items():
            cp10k = (val / total_counts) * 10000.0
            normalized[sym] = round(math.log1p(cp10k), 6)
    else:
        for sym in raw_mapped:
            normalized[sym] = 0.0

    ranked_genes = [
        sym for sym, _ in sorted(normalized.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    effective_cap = min(max(1, int(top_k)), len(vocab_ordered))
    if len(ranked_genes) < effective_cap:
        existing = set(ranked_genes)
        # Pad deterministically from vocabulary baseline genes
        baseline_candidates = sorted(
            [g for g in vocab_ordered if g not in existing],
            key=lambda g: (-_BUILTIN_BASELINE_EXPRESSION.get(g, 1.0), g),
        )
        for gene in baseline_candidates:
            ranked_genes.append(gene)
            normalized.setdefault(gene, round(math.log1p(_BUILTIN_BASELINE_EXPRESSION.get(gene, 1.0)), 6))
            if len(ranked_genes) >= effective_cap:
                break

    ordered_genes = ranked_genes[:effective_cap]
    return {
        "ordered_genes": ordered_genes,
        "normalized_expression": {g: normalized[g] for g in ordered_genes},
        "mapped_ensembl_ids": mapped_ensembl_ids,
        "vocab_source": vocab_source,
        "total_mapped": len(raw_mapped),
    }


def build_cellgemma_completion_prompt(
    ag2_input: AG2ToCellGemmaInput | dict[str, Any] | None = None,
    *,
    gene_symbol: str = "KRAS",
    expression_map: dict[str, float] | None = None,
    reference_expression_map: dict[str, float] | None = None,
    cell_type: str = "Macrophage_Inflammatory",
    cell_state: str = "Disease_Baseline",
    perturbation_type: str = "small_molecule",
    perturbation_name: str = "",
    smiles: str | None = None,
    dose_um: float = 1.0,
    decoder: str = "tahoe",
    mol_id: str = "",
    vocab_parquet_path: str | Path | None = None,
    top_k: int = 1000,
) -> CellGemmaPromptPayload:
    """Construct a Gemma-4 Raw Completion prompt (no chat template or thinking tags)."""
    if ag2_input is not None:
        parsed = (
            ag2_input
            if isinstance(ag2_input, AG2ToCellGemmaInput)
            else AG2ToCellGemmaInput.model_validate(ag2_input)
        )
        gene_symbol = parsed.gene_symbol
        expression_map = parsed.expression_map
        reference_expression_map = parsed.reference_expression_map
        cell_type = parsed.cell_type
        cell_state = parsed.disease_state
        perturbation_type = parsed.perturbation_type
        perturbation_name = parsed.perturbation_name or parsed.gene_symbol
        smiles = parsed.smiles
        dose_um = parsed.dose_um
        decoder = parsed.decoder

    src_expr = dict(expression_map or {})
    if gene_symbol and gene_symbol.upper() not in {normalize_ensembl_id(k) for k in src_expr}:
        src_expr.setdefault(gene_symbol.upper(), 120.0)

    ref_expr = dict(reference_expression_map or _BUILTIN_BASELINE_EXPRESSION)

    source_mapped = map_to_20k_vocab(src_expr, vocab_parquet_path=vocab_parquet_path, top_k=top_k)
    ref_mapped = map_to_20k_vocab(ref_expr, vocab_parquet_path=vocab_parquet_path, top_k=top_k)

    source_genes = source_mapped["ordered_genes"]
    mean_global_genes = ref_mapped["ordered_genes"]

    # Compact prompt sentence (capped cleanly while preserving full ranked metadata in payload)
    source_str = " ".join(source_genes[:1000])
    mean_str = " ".join(mean_global_genes[:1000])
    pert_label = (perturbation_name or gene_symbol or "CANDIDATE").strip()

    prompt_lines = [
        f"CellType: {cell_type}",
        f"CellState: {cell_state}",
        f"PerturbationType: {perturbation_type}",
        f"Perturbation: {pert_label}",
        f"Dose_uM: {dose_um:.3f}",
    ]
    if smiles:
        prompt_lines.append(f"SMILES: {smiles}")
    prompt_lines.extend(
        [
            f"Source: {source_str}",
            f"Mean Global prediction: {mean_str}",
            "Target:",
        ]
    )
    prompt = "\n".join(prompt_lines)

    for forbidden in ("<start_of_turn>", "<end_of_turn>", "<|think|>"):
        if forbidden in prompt:
            raise ValueError(f"Generated CellGemma prompt illegally contains {forbidden}")

    sampling_params = {
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_new_tokens": 8192,
    }

    return CellGemmaPromptPayload(
        prompt=prompt,
        source_genes=source_genes,
        mean_global_genes=mean_global_genes,
        mapped_ensembl_count=len(source_mapped["mapped_ensembl_ids"]),
        sampling_params=sampling_params,
        chat_template_disabled=True,
        decoder=decoder,
        perturbation_type=perturbation_type,
        perturbation_name=pert_label,
        smiles=smiles,
        dose_um=dose_um,
        cell_state=cell_state,
        mol_id=mol_id or pert_label,
    )


def _load_decoder_weights(
    decoder: str,
    decoders_dir: str | Path | None = None,
) -> dict[str, float]:
    """Load Stage-2 ExpressionDecoder LFC gene weights if available on disk."""
    base_dir = Path(decoders_dir) if decoders_dir else DEFAULT_DECODERS_DIR
    candidate_json = base_dir / decoder / "gene_lfc_weights.json"
    if candidate_json.exists():
        try:
            data = json.loads(candidate_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).upper(): float(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def decode_residual_tokens(
    tokens: list[str] | str,
    decoder: str = "tahoe",
    decoders_dir: str | Path | None = None,
    disease_signature: dict[str, float] | None = None,
    mol_id: str = "",
    perturbation_name: str = "",
    smiles: str | None = None,
    cell_state: str = "Disease_Baseline",
) -> DecodedExpressionShift:
    """Decode CellGemma +/-GENE residual tokens into predicted LFC and disease reversal score."""
    if isinstance(tokens, str):
        if "<|think|>" in tokens or "<start_of_turn>" in tokens:
            raise ValueError("CellGemma output contains forbidden chat/thinking tags")
        raw_list = tokens.replace(",", " ").split()
    else:
        raw_list = list(tokens or [])

    clean_tokens: list[str] = []
    seen_genes: set[str] = set()
    for item in raw_list:
        tok = str(item).strip()
        if len(tok) < 2 or tok[0] not in {"+", "-"}:
            continue
        gene = tok[1:].strip().upper()
        if not gene or gene in seen_genes:
            continue
        seen_genes.add(gene)
        clean_tokens.append(f"{tok[0]}{gene}")

    weights = _load_decoder_weights(decoder=decoder, decoders_dir=decoders_dir)
    decoder_scale = {
        "tahoe": 1.0,
        "l1000": 0.92,
        "k562": 0.96,
        "norman": 1.04,
        "stage1_only": 0.85,
    }.get(decoder, 1.0)

    total = max(1, len(clean_tokens))
    predicted_lfc: dict[str, float] = {}
    for idx, tok in enumerate(clean_tokens):
        sign = 1.0 if tok[0] == "+" else -1.0
        gene = tok[1:]
        base_mag = weights.get(gene, max(0.30, 2.0 - (idx / total) * 1.45))
        predicted_lfc[gene] = round(sign * abs(base_mag) * decoder_scale, 4)

    sig = disease_signature or _DEFAULT_DISEASE_SIGNATURE
    overlap = [g for g in sig if g in predicted_lfc]
    if overlap:
        # Anti-correlation between disease_signature and drug-induced LFC indicates reversal
        dot = sum(-sig[g] * predicted_lfc[g] for g in overlap)
        norm_sig = math.sqrt(sum(sig[g] ** 2 for g in overlap))
        norm_lfc = math.sqrt(sum(predicted_lfc[g] ** 2 for g in overlap))
        cosine_rev = dot / max(1e-9, norm_sig * norm_lfc)
        reversal_score = round(max(0.0, min(1.0, 0.5 + 0.5 * cosine_rev)), 4)
    else:
        # Fallback: fraction of downregulated inflammatory/oncogenic markers
        down_count = sum(1 for tok in clean_tokens if tok.startswith("-"))
        reversal_score = round(min(1.0, 0.35 + 0.5 * (down_count / total)), 4)

    stress_lfc = {g: predicted_lfc[g] for g in _STRESS_GENES if g in predicted_lfc}
    casp3 = stress_lfc.get("CASP3", 0.0)
    ddit3 = stress_lfc.get("DDIT3", 0.0)
    stress_flag = (casp3 > 1.0) or (ddit3 > 1.0)
    warnings: list[str] = []
    if stress_flag:
        warnings.append(
            f"Cellular stress alert in {cell_state}: CASP3={casp3:.2f}, DDIT3={ddit3:.2f}"
        )

    return DecodedExpressionShift(
        mol_id=mol_id or perturbation_name,
        perturbation_name=perturbation_name,
        smiles=smiles,
        cell_state=cell_state,
        decoder=decoder,
        residual_tokens=clean_tokens,
        predicted_lfc=predicted_lfc,
        disease_reversal_score=reversal_score,
        stress_genes_lfc=stress_lfc,
        stress_flag=stress_flag,
        warnings=warnings,
    )
