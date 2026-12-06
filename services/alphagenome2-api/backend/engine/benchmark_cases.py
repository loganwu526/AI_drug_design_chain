"""Curated benchmark disease cases, 24-state single-cell atlas, and reference hg38 loci."""

from __future__ import annotations

from typing import Any

import numpy as np


MARKER_GENES: list[str] = [
    "SPP1",
    "IL1B",
    "CD14",
    "TNF",
    "CLEC9A",
    "S100A8",
    "APOE",
    "TREM2",
    "P2RY12",
    "GFAP",
    "MBP",
    "SLC17A7",
    "INS",
    "MAFA",
    "GCG",
    "ALB",
    "ADIPOQ",
    "PDCD1",
    "HAVCR2",
    "TOX",
    "GZMB",
    "CCR7",
    "FOXP3",
    "IL17A",
    "MS4A1",
    "EPCAM",
    "COL1A1",
    "PECAM1",
]


def _build_marker_profile(**weights: float) -> dict[str, float]:
    """Build a dense 28-marker expression vector with low baseline noise."""
    profile = {gene: 0.25 for gene in MARKER_GENES}
    for gene, value in weights.items():
        profile[gene] = float(value)
    return profile


CELL_STATE_ATLAS: list[dict[str, Any]] = [
    {
        "cell_state_id": "Inflammatory_Macrophage",
        "label": "Inflammatory Macrophage (SPP1+ IL1B+)",
        "tissue": "Colon Lamina Propria",
        "lineage": "Myeloid",
        "umap_x": -5.4,
        "umap_y": 5.2,
        "baseline_expr": 4.2,
        "marker_signature": _build_marker_profile(
            SPP1=9.6, IL1B=9.4, CD14=8.1, TNF=8.7, S100A8=4.2, APOE=5.4, TREM2=4.6
        ),
    },
    {
        "cell_state_id": "Monocyte_Classical",
        "label": "Classical Monocyte (CD14+ CCR2+)",
        "tissue": "Peripheral Blood",
        "lineage": "Myeloid",
        "umap_x": -4.6,
        "umap_y": 4.1,
        "baseline_expr": 3.5,
        "marker_signature": _build_marker_profile(
            CD14=9.5, S100A8=7.8, IL1B=5.9, TNF=5.2, SPP1=3.1
        ),
    },
    {
        "cell_state_id": "Tissue_Resident_Macrophage",
        "label": "Tissue-Resident Macrophage (C1QA+ MRC1+)",
        "tissue": "Colon Lamina Propria",
        "lineage": "Myeloid",
        "umap_x": -6.2,
        "umap_y": 3.8,
        "baseline_expr": 3.8,
        "marker_signature": _build_marker_profile(
            CD14=7.1, APOE=6.8, TREM2=5.1, SPP1=3.9, IL1B=2.4, TNF=2.8
        ),
    },
    {
        "cell_state_id": "cDC1_Antigen_Presenting",
        "label": "Conventional DC1 (CLEC9A+ XCR1+)",
        "tissue": "Lymph Node",
        "lineage": "Myeloid",
        "umap_x": -3.4,
        "umap_y": 5.8,
        "baseline_expr": 3.1,
        "marker_signature": _build_marker_profile(
            CLEC9A=9.7, CD14=3.2, IL1B=3.8, TNF=4.1, CCR7=4.5
        ),
    },
    {
        "cell_state_id": "Neutrophil_Inflammatory",
        "label": "Activated Neutrophil (S100A8+ CSF3R+)",
        "tissue": "Colon Mucosa",
        "lineage": "Myeloid",
        "umap_x": -4.1,
        "umap_y": 6.4,
        "baseline_expr": 3.9,
        "marker_signature": _build_marker_profile(
            S100A8=9.8, IL1B=7.9, TNF=6.4, CD14=4.8, SPP1=2.9
        ),
    },
    {
        "cell_state_id": "DAM_Microglia",
        "label": "DAM Microglia (APOE+ TREM2+)",
        "tissue": "Brain Prefrontal Cortex",
        "lineage": "CNS Myeloid",
        "umap_x": -6.1,
        "umap_y": -2.6,
        "baseline_expr": 4.4,
        "marker_signature": _build_marker_profile(
            APOE=9.5, TREM2=9.4, SPP1=7.2, P2RY12=3.6, CD14=4.4, IL1B=4.9
        ),
    },
    {
        "cell_state_id": "Homeostatic_Microglia",
        "label": "Homeostatic Microglia (P2RY12+ CX3CR1+)",
        "tissue": "Brain Prefrontal Cortex",
        "lineage": "CNS Myeloid",
        "umap_x": -5.1,
        "umap_y": -3.7,
        "baseline_expr": 3.4,
        "marker_signature": _build_marker_profile(
            P2RY12=9.6, TREM2=4.8, APOE=3.4, CD14=3.1
        ),
    },
    {
        "cell_state_id": "Reactive_Astrocyte",
        "label": "Reactive Astrocyte (GFAP+ AQP4+)",
        "tissue": "Brain Hippocampus",
        "lineage": "CNS Glia",
        "umap_x": -4.2,
        "umap_y": -5.1,
        "baseline_expr": 3.2,
        "marker_signature": _build_marker_profile(
            GFAP=9.7, APOE=6.2, SLC17A7=1.8
        ),
    },
    {
        "cell_state_id": "Oligodendrocyte_Mature",
        "label": "Mature Oligodendrocyte (MBP+ MOG+)",
        "tissue": "Brain White Matter",
        "lineage": "CNS Glia",
        "umap_x": -6.8,
        "umap_y": -4.9,
        "baseline_expr": 2.8,
        "marker_signature": _build_marker_profile(
            MBP=9.8, GFAP=1.9, P2RY12=1.2
        ),
    },
    {
        "cell_state_id": "Excitatory_Neuron_L2_3",
        "label": "Excitatory Neuron L2/3 (SLC17A7+ CAMK2A+)",
        "tissue": "Brain Prefrontal Cortex",
        "lineage": "Neuronal",
        "umap_x": -5.6,
        "umap_y": -6.4,
        "baseline_expr": 3.6,
        "marker_signature": _build_marker_profile(
            SLC17A7=9.8, MBP=1.4, GFAP=1.5
        ),
    },
    {
        "cell_state_id": "Beta_Cell_Stressed",
        "label": "Stressed Pancreatic Beta Cell (INSlo DDIT3+)",
        "tissue": "Pancreatic Islet",
        "lineage": "Endocrine",
        "umap_x": 5.3,
        "umap_y": -3.9,
        "baseline_expr": 12.4,
        "marker_signature": _build_marker_profile(
            INS=6.8, MAFA=4.9, GCG=2.1, EPCAM=4.8
        ),
    },
    {
        "cell_state_id": "Beta_Cell_Healthy",
        "label": "Functional Pancreatic Beta Cell (INS+ MAFA+)",
        "tissue": "Pancreatic Islet",
        "lineage": "Endocrine",
        "umap_x": 6.4,
        "umap_y": -4.6,
        "baseline_expr": 13.8,
        "marker_signature": _build_marker_profile(
            INS=9.9, MAFA=9.2, GCG=1.6, EPCAM=5.0
        ),
    },
    {
        "cell_state_id": "Alpha_Cell_Pancreatic",
        "label": "Pancreatic Alpha Cell (GCG+ ARX+)",
        "tissue": "Pancreatic Islet",
        "lineage": "Endocrine",
        "umap_x": 5.8,
        "umap_y": -5.9,
        "baseline_expr": 6.4,
        "marker_signature": _build_marker_profile(
            GCG=9.8, INS=2.2, MAFA=1.8, EPCAM=4.6
        ),
    },
    {
        "cell_state_id": "Hepatocyte_Metabolic",
        "label": "Periportal Hepatocyte (ALB+ PCK1+)",
        "tissue": "Liver",
        "lineage": "Epithelial/Metabolic",
        "umap_x": 4.2,
        "umap_y": -5.5,
        "baseline_expr": 5.9,
        "marker_signature": _build_marker_profile(
            ALB=9.9, APOE=7.4, EPCAM=3.8
        ),
    },
    {
        "cell_state_id": "Adipocyte_Visceral",
        "label": "Visceral Adipocyte (ADIPOQ+ PPARG+)",
        "tissue": "Adipose Tissue",
        "lineage": "Mesenchymal",
        "umap_x": 3.4,
        "umap_y": -4.1,
        "baseline_expr": 4.1,
        "marker_signature": _build_marker_profile(
            ADIPOQ=9.7, APOE=4.6, COL1A1=3.9
        ),
    },
    {
        "cell_state_id": "Exhausted_CD8_T_Cell",
        "label": "Exhausted CD8+ T Cell (PD1hi TIM3+)",
        "tissue": "Tumor Microenvironment",
        "lineage": "Lymphoid",
        "umap_x": 5.5,
        "umap_y": 5.4,
        "baseline_expr": 4.8,
        "marker_signature": _build_marker_profile(
            PDCD1=9.7, HAVCR2=9.4, TOX=9.5, GZMB=4.8, CCR7=1.4
        ),
    },
    {
        "cell_state_id": "Effector_CD8_T_Cell",
        "label": "Cytotoxic Effector CD8+ T Cell (GZMB+ IFNG+)",
        "tissue": "Tumor Microenvironment",
        "lineage": "Lymphoid",
        "umap_x": 4.3,
        "umap_y": 4.5,
        "baseline_expr": 3.9,
        "marker_signature": _build_marker_profile(
            GZMB=9.6, PDCD1=4.2, TOX=3.4, HAVCR2=2.8, TNF=6.5
        ),
    },
    {
        "cell_state_id": "Naive_CD4_T_Cell",
        "label": "Naive CD4+ T Cell (CCR7+ LEF1+)",
        "tissue": "Peripheral Blood",
        "lineage": "Lymphoid",
        "umap_x": 3.2,
        "umap_y": 5.9,
        "baseline_expr": 2.9,
        "marker_signature": _build_marker_profile(
            CCR7=9.7, FOXP3=1.4, PDCD1=1.2
        ),
    },
    {
        "cell_state_id": "Treg_Suppressive",
        "label": "Regulatory T Cell (FOXP3+ IL2RA+)",
        "tissue": "Colon / Tumor",
        "lineage": "Lymphoid",
        "umap_x": 6.4,
        "umap_y": 4.0,
        "baseline_expr": 3.3,
        "marker_signature": _build_marker_profile(
            FOXP3=9.6, PDCD1=5.1, CCR7=4.2, TOX=3.8
        ),
    },
    {
        "cell_state_id": "Th17_Pathogenic",
        "label": "Pathogenic Th17 Cell (IL17A+ RORC+)",
        "tissue": "Colon Lamina Propria",
        "lineage": "Lymphoid",
        "umap_x": 4.8,
        "umap_y": 6.7,
        "baseline_expr": 3.7,
        "marker_signature": _build_marker_profile(
            IL17A=9.7, TNF=6.9, CCR7=2.8, PDCD1=3.5
        ),
    },
    {
        "cell_state_id": "Memory_B_Cell",
        "label": "Switched Memory B Cell (MS4A1+ CD27+)",
        "tissue": "Lymph Node",
        "lineage": "Lymphoid",
        "umap_x": 7.1,
        "umap_y": 6.1,
        "baseline_expr": 2.7,
        "marker_signature": _build_marker_profile(
            MS4A1=9.8, CCR7=5.4
        ),
    },
    {
        "cell_state_id": "Colonocyte_Absorptive",
        "label": "Absorptive Colonocyte (EPCAM+ FABP1+)",
        "tissue": "Colon Epithelium",
        "lineage": "Epithelial",
        "umap_x": -0.6,
        "umap_y": -4.6,
        "baseline_expr": 3.1,
        "marker_signature": _build_marker_profile(
            EPCAM=9.8, INS=0.4, ALB=1.2
        ),
    },
    {
        "cell_state_id": "Myofibroblast_Activated",
        "label": "Activated Myofibroblast (COL1A1+ ACTA2+)",
        "tissue": "Colon Submucosa",
        "lineage": "Stromal",
        "umap_x": 0.9,
        "umap_y": -5.8,
        "baseline_expr": 2.9,
        "marker_signature": _build_marker_profile(
            COL1A1=9.8, SPP1=3.6, PECAM1=1.8
        ),
    },
    {
        "cell_state_id": "Endothelial_Venous",
        "label": "Post-Capillary Venous Endothelium (PECAM1+ SELE+)",
        "tissue": "Vascular / Multi-tissue",
        "lineage": "Endothelial",
        "umap_x": 1.6,
        "umap_y": -3.5,
        "baseline_expr": 2.6,
        "marker_signature": _build_marker_profile(
            PECAM1=9.8, COL1A1=3.4, EPCAM=1.1
        ),
    },
]

CELL_STATE_BY_ID: dict[str, dict[str, Any]] = {
    item["cell_state_id"]: item for item in CELL_STATE_ATLAS
}


BENCHMARK_CASES: dict[str, dict[str, Any]] = {
    "case_ibd_ets2": {
        "case_id": "case_ibd_ets2",
        "title": "IBD 發炎性腸道疾病 — chr21q22 ETS2 巨噬細胞增強子風險變異",
        "disease": "Inflammatory Bowel Disease (IBD)",
        "variant": {
            "variant_id": "chr21:39099950:T:C",
            "chrom": "chr21",
            "pos": 39099950,
            "ref": "T",
            "alt": "C",
            "rsid": "rs2836882",
            "consequence": "intergenic_enhancer_variant (chr21q22)",
        },
        "window_center": 39099950,
        "target_gene": {
            "symbol": "ETS2",
            "ensembl_id": "ENSG00000157557",
            "tss": 38805115,
            "gene_start": 38805115,
            "gene_end": 38824956,
            "strand": "+",
            "biotype": "protein_coding",
            "direction": "upregulation",
            "log2_fc": 2.84,
            "causal_prob": 0.97,
        },
        "primary_cell_state_id": "Inflammatory_Macrophage",
        "related_states": {
            "Monocyte_Classical": 1.48,
            "Tissue_Resident_Macrophage": 1.12,
            "Neutrophil_Inflammatory": 0.89,
            "cDC1_Antigen_Presenting": 0.64,
            "Th17_Pathogenic": 0.42,
        },
        "genes_in_window": [
            {"symbol": "ERG", "ensembl_id": "ENSG00000157554", "start": 38380027, "end": 38661783, "tss": 38661783, "strand": "-"},
            {"symbol": "ETS2", "ensembl_id": "ENSG00000157557", "start": 38805115, "end": 38824956, "tss": 38805115, "strand": "+"},
            {"symbol": "PSMG1", "ensembl_id": "ENSG00000183527", "start": 39175080, "end": 39186776, "tss": 39186776, "strand": "-"},
            {"symbol": "BRWD1", "ensembl_id": "ENSG00000185658", "start": 39190025, "end": 39323250, "tss": 39323250, "strand": "-"},
            {"symbol": "HMGN1", "ensembl_id": "ENSG00000205581", "start": 39342050, "end": 39351890, "tss": 39351890, "strand": "-"},
            {"symbol": "LCA5L", "ensembl_id": "ENSG00000157578", "start": 39463010, "end": 39511420, "tss": 39511420, "strand": "-"},
        ],
        "motifs": [
            {"motif_name": "PU.1", "tf_family": "ETS", "start_offset": -3, "end_offset": 5, "consensus_seq": "AGAGGAAGTG", "effect": "gain", "ref_score": 0.42, "alt_score": 0.94, "p_value": 1.8e-6},
            {"motif_name": "SPI1", "tf_family": "ETS", "start_offset": -2, "end_offset": 4, "consensus_seq": "AGGAAGT", "effect": "strengthened", "ref_score": 0.51, "alt_score": 0.91, "p_value": 4.2e-6},
            {"motif_name": "NF-kB", "tf_family": "REL", "start_offset": 6, "end_offset": 15, "consensus_seq": "GGGAAATTCC", "effect": "gain", "ref_score": 0.36, "alt_score": 0.85, "p_value": 1.4e-5},
            {"motif_name": "IRF8", "tf_family": "IRF", "start_offset": -14, "end_offset": -6, "consensus_seq": "GAAACTGAA", "effect": "strengthened", "ref_score": 0.61, "alt_score": 0.78, "p_value": 8.9e-5},
        ],
        "summary": {
            "headline": "風險對偶基因 C 創造 PU.1/SPI1 與 NF-kB 強結合基序，遠距上調發炎巨噬細胞 ETS2 (+2.84 log2FC)",
            "mechanism": "chr21q22 基因荒漠風險變異 rs2836882 (T>C) 於發炎性腸道巨噬細胞 (SPP1+ IL1B+) 特異性增強子中招募 PU.1 與 NF-kB，透過 295 kb 長距離染色質環化 (E2G) 驅動主控轉錄因子 ETS2 過度表現並放大 IL-23/TNF 發炎程式。",
            "recommended_action": "目標方向為上調 (upregulation)，優先推薦小分子抑制劑 (MEK/ETS2 下游軸線)、ETS2 PROTAC 降解劑或巨噬細胞標靶 siRNA；禁忌使用激動劑。",
            "confidence": 0.97,
        },
    },
    "case_ad_bin1": {
        "case_id": "case_ad_bin1",
        "title": "阿茲海默症 (AD) — 微膠細胞特異性 BIN1 增強子風險變異",
        "disease": "Alzheimer's Disease (AD)",
        "variant": {
            "variant_id": "chr2:127135234:C:T",
            "chrom": "chr2",
            "pos": 127135234,
            "ref": "C",
            "alt": "T",
            "rsid": "rs6733839",
            "consequence": "microglia_enhancer_variant",
        },
        "window_center": 127135234,
        "target_gene": {
            "symbol": "BIN1",
            "ensembl_id": "ENSG00000136717",
            "tss": 127107556,
            "gene_start": 127048017,
            "gene_end": 127107556,
            "strand": "-",
            "biotype": "protein_coding",
            "direction": "upregulation",
            "log2_fc": 1.92,
            "causal_prob": 0.94,
        },
        "primary_cell_state_id": "DAM_Microglia",
        "related_states": {
            "Homeostatic_Microglia": 1.05,
            "Inflammatory_Macrophage": 0.68,
            "Tissue_Resident_Macrophage": 0.54,
            "Reactive_Astrocyte": 0.28,
        },
        "genes_in_window": [
            {"symbol": "GYPC", "ensembl_id": "ENSG00000136732", "start": 126655600, "end": 126696720, "tss": 126655600, "strand": "+"},
            {"symbol": "BIN1", "ensembl_id": "ENSG00000136717", "start": 127048017, "end": 127107556, "tss": 127107556, "strand": "-"},
            {"symbol": "CYP27C1", "ensembl_id": "ENSG00000186684", "start": 127180200, "end": 127225890, "tss": 127180200, "strand": "+"},
            {"symbol": "ERCC3", "ensembl_id": "ENSG00000163161", "start": 127257350, "end": 127294180, "tss": 127294180, "strand": "-"},
            {"symbol": "MAP3K2", "ensembl_id": "ENSG00000169967", "start": 127319400, "end": 127392600, "tss": 127319400, "strand": "+"},
            {"symbol": "PROC", "ensembl_id": "ENSG00000115718", "start": 127418200, "end": 127429100, "tss": 127418200, "strand": "+"},
        ],
        "motifs": [
            {"motif_name": "PU.1", "tf_family": "ETS", "start_offset": -4, "end_offset": 4, "consensus_seq": "GAGGAA", "effect": "strengthened", "ref_score": 0.49, "alt_score": 0.90, "p_value": 3.1e-6},
            {"motif_name": "MEF2C", "tf_family": "MADS", "start_offset": 3, "end_offset": 12, "consensus_seq": "CTAAAAATAG", "effect": "gain", "ref_score": 0.38, "alt_score": 0.87, "p_value": 9.4e-6},
            {"motif_name": "SPI1", "tf_family": "ETS", "start_offset": -5, "end_offset": 2, "consensus_seq": "AGGAAGT", "effect": "strengthened", "ref_score": 0.54, "alt_score": 0.86, "p_value": 1.2e-5},
            {"motif_name": "CTCF", "tf_family": "C2H2_ZF", "start_offset": -18, "end_offset": -8, "consensus_seq": "CCACCAGGGGGC", "effect": "strengthened", "ref_score": 0.72, "alt_score": 0.76, "p_value": 6.4e-4},
        ],
        "summary": {
            "headline": "風險變異 rs6733839 (C>T) 增強 DAM 微膠細胞 MEF2C/PU.1 增強子活性，上調 BIN1 表達 (+1.92 log2FC)",
            "mechanism": "於阿茲海默症疾病相關微膠細胞 (DAM_Microglia, APOE+ TREM2+) 中，BIN1 上游 28 kb 微膠細胞特異性增強子受 rs6733839 風險對偶基因活化，促進染色質開放並顯著提升 BIN1 轉錄與 Tau 內吞傳播路徑異常。",
            "recommended_action": "目標方向為微膠細胞特異性上調 (upregulation)，建議開發具血腦屏障穿透性之 BIN1 異構體調節劑、ASO 降表現療法或標靶微膠細胞 CRISPRi。",
            "confidence": 0.94,
        },
    },
    "case_t2d_tcf7l2": {
        "case_id": "case_t2d_tcf7l2",
        "title": "第二型糖尿病 (T2D) — 胰島 Beta 細胞 TCF7L2 內含子增強子變異",
        "disease": "Type 2 Diabetes (T2D)",
        "variant": {
            "variant_id": "chr10:112998590:C:T",
            "chrom": "chr10",
            "pos": 112998590,
            "ref": "C",
            "alt": "T",
            "rsid": "rs7903146",
            "consequence": "intron_enhancer_variant",
        },
        "window_center": 112998590,
        "target_gene": {
            "symbol": "TCF7L2",
            "ensembl_id": "ENSG00000148737",
            "tss": 112950015,
            "gene_start": 112950015,
            "gene_end": 113167678,
            "strand": "+",
            "biotype": "protein_coding",
            "direction": "downregulation",
            "log2_fc": -1.65,
            "causal_prob": 0.96,
        },
        "primary_cell_state_id": "Beta_Cell_Stressed",
        "related_states": {
            "Beta_Cell_Healthy": -1.18,
            "Alpha_Cell_Pancreatic": -0.62,
            "Hepatocyte_Metabolic": -0.49,
            "Adipocyte_Visceral": -0.31,
        },
        "genes_in_window": [
            {"symbol": "HABP2", "ensembl_id": "ENSG00000148702", "start": 112620400, "end": 112659200, "tss": 112620400, "strand": "+"},
            {"symbol": "NRAP", "ensembl_id": "ENSG00000197893", "start": 112702000, "end": 112778000, "tss": 112778000, "strand": "-"},
            {"symbol": "CASP7", "ensembl_id": "ENSG00000165806", "start": 112810200, "end": 112862500, "tss": 112810200, "strand": "+"},
            {"symbol": "TCF7L2", "ensembl_id": "ENSG00000148737", "start": 112950015, "end": 113167678, "tss": 112950015, "strand": "+"},
            {"symbol": "VTI1A", "ensembl_id": "ENSG00000151532", "start": 113215000, "end": 113462000, "tss": 113215000, "strand": "+"},
        ],
        "motifs": [
            {"motif_name": "FOXA2", "tf_family": "Forkhead", "start_offset": -4, "end_offset": 5, "consensus_seq": "TGTTTACTTA", "effect": "disruption", "ref_score": 0.93, "alt_score": 0.34, "p_value": 2.1e-6},
            {"motif_name": "TCF7L2", "tf_family": "HMG", "start_offset": -2, "end_offset": 6, "consensus_seq": "CCTTTGATG", "effect": "disruption", "ref_score": 0.88, "alt_score": 0.39, "p_value": 6.7e-6},
            {"motif_name": "NKX6-1", "tf_family": "Homeodomain", "start_offset": 5, "end_offset": 13, "consensus_seq": "TTAATTAC", "effect": "weakened", "ref_score": 0.81, "alt_score": 0.48, "p_value": 3.4e-5},
            {"motif_name": "CTCF", "tf_family": "C2H2_ZF", "start_offset": -16, "end_offset": -7, "consensus_seq": "CCACTAGGGGGC", "effect": "weakened", "ref_score": 0.74, "alt_score": 0.69, "p_value": 5.2e-4},
        ],
        "summary": {
            "headline": "風險變異 rs7903146 (C>T) 破壞胰島 Beta 細胞 FOXA2/TCF7L2 結合，顯著下調 TCF7L2 (-1.65 log2FC)",
            "mechanism": "位於 TCF7L2 第 4 內含子增強子之 rs7903146 T 風險對偶基因破壞胰島譜系轉錄因子 FOXA2 與自體正回饋迴路，導致壓力態胰島 Beta 細胞染色質關閉與 GLP-1/Wnt 胰島素分泌路徑受損。",
            "recommended_action": "目標方向為功能喪失性下調 (downregulation)，禁忌使用抑制劑或 CRISPRi；推薦採用 Wnt/TCF7L2 穩定劑、GLP-1R 協同激動劑、CRISPRa 活化或標靶 mRNA 補充療法。",
            "confidence": 0.96,
        },
    },
    "case_io_tox": {
        "case_id": "case_io_tox",
        "title": "腫瘤免疫 (IO) — 耗竭 CD8+ T 細胞 TOX 超級增強子調控變異",
        "disease": "Cancer Immunotherapy / T-Cell Exhaustion",
        "variant": {
            "variant_id": "chr8:59725400:G:A",
            "chrom": "chr8",
            "pos": 59725400,
            "ref": "G",
            "alt": "A",
            "rsid": "rs11780547_enh",
            "consequence": "super_enhancer_variant",
        },
        # Center between TOX TSS (59,119,310) and distal enhancer (59,725,400)
        "window_center": 59422355,
        "target_gene": {
            "symbol": "TOX",
            "ensembl_id": "ENSG00000198846",
            "tss": 59119310,
            "gene_start": 58925000,
            "gene_end": 59119310,
            "strand": "-",
            "biotype": "protein_coding",
            "direction": "upregulation",
            "log2_fc": 2.45,
            "causal_prob": 0.95,
        },
        "primary_cell_state_id": "Exhausted_CD8_T_Cell",
        "related_states": {
            "Effector_CD8_T_Cell": 0.94,
            "Treg_Suppressive": 0.72,
            "Th17_Pathogenic": 0.45,
            "Naive_CD4_T_Cell": 0.18,
        },
        "genes_in_window": [
            {"symbol": "TOX", "ensembl_id": "ENSG00000198846", "start": 58925000, "end": 59119310, "tss": 59119310, "strand": "-"},
            {"symbol": "SDCBP", "ensembl_id": "ENSG00000137575", "start": 59150200, "end": 59180400, "tss": 59180400, "strand": "-"},
            {"symbol": "NSMAF", "ensembl_id": "ENSG00000067167", "start": 59202000, "end": 59265000, "tss": 59265000, "strand": "-"},
            {"symbol": "CHCHD7", "ensembl_id": "ENSG00000170791", "start": 59315000, "end": 59338000, "tss": 59338000, "strand": "-"},
            {"symbol": "PLAG1", "ensembl_id": "ENSG00000181690", "start": 59420000, "end": 59472000, "tss": 59420000, "strand": "+"},
            {"symbol": "RPS20", "ensembl_id": "ENSG00000008988", "start": 59555000, "end": 59564000, "tss": 59564000, "strand": "-"},
        ],
        "motifs": [
            {"motif_name": "NFAT", "tf_family": "RHD", "start_offset": -4, "end_offset": 4, "consensus_seq": "TGGAAAATT", "effect": "gain", "ref_score": 0.35, "alt_score": 0.92, "p_value": 2.4e-6},
            {"motif_name": "BATF", "tf_family": "bZIP", "start_offset": 2, "end_offset": 10, "consensus_seq": "ATGAGTCAT", "effect": "strengthened", "ref_score": 0.50, "alt_score": 0.89, "p_value": 7.8e-6},
            {"motif_name": "AP-1", "tf_family": "bZIP", "start_offset": 3, "end_offset": 10, "consensus_seq": "TGACTCA", "effect": "gain", "ref_score": 0.41, "alt_score": 0.84, "p_value": 1.9e-5},
            {"motif_name": "CTCF", "tf_family": "C2H2_ZF", "start_offset": -15, "end_offset": -5, "consensus_seq": "CCACCAGGGGGC", "effect": "strengthened", "ref_score": 0.68, "alt_score": 0.74, "p_value": 4.1e-4},
        ],
        "summary": {
            "headline": "超級增強子變異 rs11780547_enh (G>A) 招募 NFAT/BATF，驅動耗竭 CD8+ T 細胞 TOX 上調 (+2.45 log2FC)",
            "mechanism": "在腫瘤浸潤耗竭性 CD8+ T 細胞 (PD1hi TIM3+) 中，遠端 606 kb 超級增強子變異增強鈣調磷酸酶-NFAT 與 BATF/AP-1 共結合，過度激活表觀耗竭主控因子 TOX 並鎖定 PDCD1/HAVCR2 抑制程式。",
            "recommended_action": "目標方向為致病上調 (upregulation)，推薦搭配 PD-1 免疫檢查點抑制劑之 TOX PROTAC 降解劑、CRISPRi 表觀沉默或 CAR-T 增強子編輯以逆轉 T 細胞耗竭。",
            "confidence": 0.95,
        },
    },
}


CURATED_GENE_LOCI: dict[str, dict[str, Any]] = {
    "IL23R": {
        "symbol": "IL23R",
        "ensembl_id": "ENSG00000162594",
        "chrom": "chr1",
        "tss": 67138907,
        "gene_start": 67138907,
        "gene_end": 67259979,
        "strand": "+",
        "default_variant": {"pos": 67181200, "ref": "G", "alt": "A", "rsid": "rs11209026", "consequence": "regulatory_enhancer_variant"},
        "disease": "Inflammatory Bowel Disease / Psoriasis",
        "primary_cell_state_id": "Th17_Pathogenic",
        "direction": "upregulation",
        "log2_fc": 1.88,
        "causal_prob": 0.91,
        "nearby_genes": [
            {"symbol": "C1orf141", "ensembl_id": "ENSG00000203930", "start": 67060000, "end": 67132000, "tss": 67060000, "strand": "+"},
            {"symbol": "IL12RB2", "ensembl_id": "ENSG00000081985", "start": 67307000, "end": 67397000, "tss": 67307000, "strand": "+"},
            {"symbol": "SERBP1", "ensembl_id": "ENSG00000142864", "start": 67408000, "end": 67432000, "tss": 67432000, "strand": "-"},
        ],
        "motifs": ["RORC", "STAT3", "BATF", "NF-kB"],
    },
    "NOD2": {
        "symbol": "NOD2",
        "ensembl_id": "ENSG00000167207",
        "chrom": "chr16",
        "tss": 50697139,
        "gene_start": 50697139,
        "gene_end": 50733348,
        "strand": "+",
        "default_variant": {"pos": 50712015, "ref": "C", "alt": "T", "rsid": "rs2066844", "consequence": "splice_enhancer_variant"},
        "disease": "Crohn's Disease (IBD)",
        "primary_cell_state_id": "Inflammatory_Macrophage",
        "direction": "downregulation",
        "log2_fc": -1.42,
        "causal_prob": 0.89,
        "nearby_genes": [
            {"symbol": "SNX20", "ensembl_id": "ENSG00000167208", "start": 50666000, "end": 50685000, "tss": 50666000, "strand": "+"},
            {"symbol": "CYLD", "ensembl_id": "ENSG00000083799", "start": 50741000, "end": 50802000, "tss": 50741000, "strand": "+"},
            {"symbol": "SALL1", "ensembl_id": "ENSG00000103449", "start": 50908000, "end": 50925000, "tss": 50925000, "strand": "-"},
        ],
        "motifs": ["PU.1", "NF-kB", "IRF8", "SPI1"],
    },
    "JAK1": {
        "symbol": "JAK1",
        "ensembl_id": "ENSG00000162434",
        "chrom": "chr1",
        "tss": 65067754,
        "gene_start": 64833229,
        "gene_end": 65067754,
        "strand": "-",
        "default_variant": {"pos": 65010400, "ref": "A", "alt": "G", "rsid": "rs310241", "consequence": "intron_enhancer_variant"},
        "disease": "Autoimmune / Cytokine Signaling",
        "primary_cell_state_id": "Effector_CD8_T_Cell",
        "direction": "upregulation",
        "log2_fc": 1.54,
        "causal_prob": 0.87,
        "nearby_genes": [
            {"symbol": "AK4", "ensembl_id": "ENSG00000162433", "start": 64680000, "end": 64748000, "tss": 64680000, "strand": "+"},
            {"symbol": "RAVER2", "ensembl_id": "ENSG00000162437", "start": 64751000, "end": 64810000, "tss": 64751000, "strand": "+"},
            {"symbol": "DNAJC6", "ensembl_id": "ENSG00000116675", "start": 65265000, "end": 65380000, "tss": 65265000, "strand": "+"},
        ],
        "motifs": ["STAT3", "NF-kB", "IRF1", "CTCF"],
    },
    "PCSK9": {
        "symbol": "PCSK9",
        "ensembl_id": "ENSG00000169174",
        "chrom": "chr1",
        "tss": 55039548,
        "gene_start": 55039548,
        "gene_end": 55064852,
        "strand": "+",
        "default_variant": {"pos": 55038400, "ref": "G", "alt": "T", "rsid": "rs11591147", "consequence": "promoter_proximal_enhancer_variant"},
        "disease": "Hypercholesterolemia / Coronary Artery Disease",
        "primary_cell_state_id": "Hepatocyte_Metabolic",
        "direction": "upregulation",
        "log2_fc": 2.08,
        "causal_prob": 0.93,
        "nearby_genes": [
            {"symbol": "BSND", "ensembl_id": "ENSG00000162399", "start": 54998000, "end": 55008000, "tss": 54998000, "strand": "+"},
            {"symbol": "USP24", "ensembl_id": "ENSG00000162402", "start": 55070000, "end": 55210000, "tss": 55210000, "strand": "-"},
            {"symbol": "MROH7", "ensembl_id": "ENSG00000184313", "start": 54710000, "end": 54772000, "tss": 54710000, "strand": "+"},
        ],
        "motifs": ["HNF4A", "SREBF2", "FOXA2", "CTCF"],
    },
    "PDCD1": {
        "symbol": "PDCD1",
        "ensembl_id": "ENSG00000188389",
        "chrom": "chr2",
        "tss": 241858894,
        "gene_start": 241849884,
        "gene_end": 241858894,
        "strand": "-",
        "default_variant": {"pos": 241872500, "ref": "C", "alt": "T", "rsid": "rs11568821", "consequence": "enhancer_variant"},
        "disease": "Cancer Immunotherapy / T-Cell Exhaustion",
        "primary_cell_state_id": "Exhausted_CD8_T_Cell",
        "direction": "upregulation",
        "log2_fc": 2.18,
        "causal_prob": 0.92,
        "nearby_genes": [
            {"symbol": "RTP5", "ensembl_id": "ENSG00000243766", "start": 241785000, "end": 241805000, "tss": 241785000, "strand": "+"},
            {"symbol": "BOK", "ensembl_id": "ENSG00000176720", "start": 241559000, "end": 241575000, "tss": 241559000, "strand": "+"},
        ],
        "motifs": ["NFAT", "TOX", "AP-1", "BATF"],
    },
    "TREM2": {
        "symbol": "TREM2",
        "ensembl_id": "ENSG00000095970",
        "chrom": "chr6",
        "tss": 41163186,
        "gene_start": 41158506,
        "gene_end": 41163186,
        "strand": "-",
        "default_variant": {"pos": 41179800, "ref": "G", "alt": "A", "rsid": "rs75932628", "consequence": "microglia_enhancer_variant"},
        "disease": "Alzheimer's Disease (AD)",
        "primary_cell_state_id": "DAM_Microglia",
        "direction": "downregulation",
        "log2_fc": -1.48,
        "causal_prob": 0.91,
        "nearby_genes": [
            {"symbol": "TREML2", "ensembl_id": "ENSG00000112195", "start": 41189000, "end": 41200000, "tss": 41200000, "strand": "-"},
            {"symbol": "TREML1", "ensembl_id": "ENSG00000161911", "start": 41149000, "end": 41154000, "tss": 41154000, "strand": "-"},
            {"symbol": "NFYA", "ensembl_id": "ENSG00000001167", "start": 41072000, "end": 41102000, "tss": 41072000, "strand": "+"},
        ],
        "motifs": ["PU.1", "SPI1", "MEF2C", "MAFB"],
    },
    "APOE": {
        "symbol": "APOE",
        "ensembl_id": "ENSG00000130203",
        "chrom": "chr19",
        "tss": 44905796,
        "gene_start": 44905796,
        "gene_end": 44909393,
        "strand": "+",
        "default_variant": {"pos": 44908684, "ref": "T", "alt": "C", "rsid": "rs429358", "consequence": "coding_enhancer_overlap_variant"},
        "disease": "Alzheimer's Disease / Lipid Dysregulation",
        "primary_cell_state_id": "DAM_Microglia",
        "direction": "upregulation",
        "log2_fc": 1.74,
        "causal_prob": 0.90,
        "nearby_genes": [
            {"symbol": "TOMM40", "ensembl_id": "ENSG00000130204", "start": 44890569, "end": 44903689, "tss": 44890569, "strand": "+"},
            {"symbol": "APOC1", "ensembl_id": "ENSG00000130208", "start": 44914247, "end": 44919349, "tss": 44914247, "strand": "+"},
        ],
        "motifs": ["LXR", "PU.1", "AP-1", "CTCF"],
    },
    "TNF": {
        "symbol": "TNF",
        "ensembl_id": "ENSG00000232810",
        "chrom": "chr6",
        "tss": 31575567,
        "gene_start": 31575567,
        "gene_end": 31578336,
        "strand": "+",
        "default_variant": {"pos": 31575254, "ref": "G", "alt": "A", "rsid": "rs1800629", "consequence": "promoter_variant"},
        "disease": "Inflammatory Bowel Disease / Rheumatoid Arthritis",
        "primary_cell_state_id": "Inflammatory_Macrophage",
        "direction": "upregulation",
        "log2_fc": 2.15,
        "causal_prob": 0.93,
        "nearby_genes": [
            {"symbol": "LTA", "ensembl_id": "ENSG00000226979", "start": 31572099, "end": 31574324, "tss": 31572099, "strand": "+"},
            {"symbol": "LTB", "ensembl_id": "ENSG00000227507", "start": 31580532, "end": 31582522, "tss": 31582522, "strand": "-"},
        ],
        "motifs": ["NF-kB", "PU.1", "AP-1", "IRF8"],
    },
}


RSID_TO_CASE_ID: dict[str, str] = {
    case["variant"]["rsid"].lower(): case_id for case_id, case in BENCHMARK_CASES.items()
}

GENE_TO_CASE_ID: dict[str, str] = {
    case["target_gene"]["symbol"].upper(): case_id for case_id, case in BENCHMARK_CASES.items()
}

RSID_TO_CURATED_GENE: dict[str, str] = {
    info["default_variant"]["rsid"].lower(): gene for gene, info in CURATED_GENE_LOCI.items()
}

# Precomputed 24 x 28 marker expression matrix and L2-normalized unit vectors for fast similarity scoring
MARKER_INDEX: dict[str, int] = {gene: idx for idx, gene in enumerate(MARKER_GENES)}
CELL_STATE_MARKER_MATRIX: np.ndarray = np.asarray(
    [
        [float(cs["marker_signature"].get(gene, 0.25)) for gene in MARKER_GENES]
        for cs in CELL_STATE_ATLAS
    ],
    dtype=np.float64,
)
_ROW_NORMS = np.linalg.norm(CELL_STATE_MARKER_MATRIX, axis=1, keepdims=True)
CELL_STATE_MARKER_NORM_MATRIX: np.ndarray = CELL_STATE_MARKER_MATRIX / np.maximum(_ROW_NORMS, 1e-9)


def compute_atlas_cosine_similarities(
    parsed_markers: dict[str, float],
) -> tuple[list[float], int]:
    """Compute vectorized cosine similarity across all 24 atlas states.

    When an uploaded .h5ad/CSV only covers a subset of MARKER_GENES (>=2 shared genes),
    cosine similarity is evaluated over the shared marker subset to prevent dilution
    by missing-gene baseline priors, while returning matched_marker_count for diagnostics.
    """
    matched_indices: list[int] = []
    matched_vals: list[float] = []
    for gene, idx in MARKER_INDEX.items():
        if gene in parsed_markers:
            val = float(parsed_markers[gene])
            if np.isfinite(val):
                matched_indices.append(idx)
                matched_vals.append(val)

    matched_count = len(matched_indices)
    if matched_count >= 2:
        user_sub = np.asarray(matched_vals, dtype=np.float64)
        user_norm = float(np.linalg.norm(user_sub))
        if user_norm < 1e-9:
            return [0.0] * len(CELL_STATE_ATLAS), matched_count
        ref_sub = CELL_STATE_MARKER_MATRIX[:, matched_indices]
        ref_norms = np.linalg.norm(ref_sub, axis=1)
        denom = np.maximum(ref_norms * user_norm, 1e-9)
        sims = np.clip((ref_sub @ user_sub) / denom, -1.0, 1.0)
        return [round(float(s), 4) for s in sims], matched_count

    # Full 28-gene fallback (when 0 or 1 marker overlaps, avoids degenerate 1D cosine=1.0)
    full_vec = np.asarray(
        [
            float(parsed_markers[gene]) if gene in parsed_markers and np.isfinite(float(parsed_markers[gene])) else 0.25
            for gene in MARKER_GENES
        ],
        dtype=np.float64,
    )
    full_norm = float(np.linalg.norm(full_vec))
    if full_norm < 1e-9:
        return [0.0] * len(CELL_STATE_ATLAS), matched_count
    sims = np.clip(CELL_STATE_MARKER_NORM_MATRIX @ (full_vec / full_norm), -1.0, 1.0)
    return [round(float(s), 4) for s in sims], matched_count
