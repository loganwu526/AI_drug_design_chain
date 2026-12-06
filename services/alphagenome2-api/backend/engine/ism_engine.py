"""In Silico Mutagenesis (ISM), TF motif scanning, and CRISPRi/a perturbation simulation engine."""

from __future__ import annotations

from typing import Any

from backend.engine.simulation_engine import BASES, seed_float, seed_int

MOTIF_TEMPLATES: dict[str, dict[str, str]] = {
    "PU.1": {"family": "ETS", "consensus": "AGAGGAAGTG"},
    "SPI1": {"family": "ETS", "consensus": "AGGAAGT"},
    "NF-kB": {"family": "REL", "consensus": "GGGAAATTCC"},
    "IRF8": {"family": "IRF", "consensus": "GAAACTGAA"},
    "IRF1": {"family": "IRF", "consensus": "GAAAGTGAAA"},
    "CTCF": {"family": "C2H2_ZF", "consensus": "CCACCAGGGGGC"},
    "FOXA2": {"family": "Forkhead", "consensus": "TGTTTACTTA"},
    "TCF7L2": {"family": "HMG", "consensus": "CCTTTGATG"},
    "NKX6-1": {"family": "Homeodomain", "consensus": "TTAATTAC"},
    "MEF2C": {"family": "MADS", "consensus": "CTAAAAATAG"},
    "MAFB": {"family": "bZIP", "consensus": "TGCTGACTCA"},
    "NFAT": {"family": "RHD", "consensus": "TGGAAAATT"},
    "BATF": {"family": "bZIP", "consensus": "ATGAGTCAT"},
    "AP-1": {"family": "bZIP", "consensus": "TGACTCA"},
    "RORC": {"family": "NR", "consensus": "AAGGTCA"},
    "STAT3": {"family": "STAT", "consensus": "TTCCCGGAA"},
    "HNF4A": {"family": "NR", "consensus": "AGGTCAAAGGTC"},
    "SREBF2": {"family": "bHLH", "consensus": "ATCACCCCAC"},
    "TOX": {"family": "HMG", "consensus": "ACAATG"},
    "LXR": {"family": "NR", "consensus": "AGGTCANNNNAGGTCA"},
}


def build_motif_specs(
    gene_symbol: str,
    direction: str,
    motif_names: list[str],
) -> list[dict[str, Any]]:
    """Generate deterministic TF motif hits around a variant regulatory window."""
    specs: list[dict[str, Any]] = []
    placements = [(-3, 5), (5, 13), (-14, -6), (14, 22)]
    for idx, name in enumerate(motif_names[:4]):
        tpl = MOTIF_TEMPLATES.get(name, {"family": "TF", "consensus": "AGGAAGT"})
        start_off, _ = placements[idx % len(placements)]
        if direction == "upregulation":
            ref_s = round(seed_float(f"{gene_symbol}:{name}:ref", 0.34, 0.58), 2)
            alt_s = round(seed_float(f"{gene_symbol}:{name}:alt", 0.76, 0.94), 2)
            eff = "gain" if idx % 2 == 0 else "strengthened"
        else:
            ref_s = round(seed_float(f"{gene_symbol}:{name}:ref", 0.78, 0.93), 2)
            alt_s = round(seed_float(f"{gene_symbol}:{name}:alt", 0.31, 0.54), 2)
            eff = "disruption" if idx % 2 == 0 else "weakened"
        specs.append(
            {
                "motif_name": name,
                "tf_family": tpl["family"],
                "start_offset": start_off,
                "end_offset": start_off + len(tpl["consensus"]) - 1,
                "consensus_seq": tpl["consensus"],
                "effect": eff,
                "ref_score": ref_s,
                "alt_score": alt_s,
                "p_value": round(10 ** (-seed_float(f"{gene_symbol}:{name}:p", 4.2, 6.1)), 7),
            }
        )
    return specs


def simulate_perturbation(
    *,
    seed_key: str,
    norm_gene: str,
    variant_pos: int,
    direction: str,
    log2_fc: float,
    intervention_type: str,
    nearby_genes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Simulate CRISPRi, CRISPRa, BaseEdit, or EnhancerDelete rescue efficiency & off-targets."""
    if direction == "upregulation":
        healthy_ref_expr = round(seed_float(f"{seed_key}:h_up", 2.0, 2.8), 2)
        baseline_disease_expr = round(healthy_ref_expr * (2.0 ** min(3.2, abs(log2_fc))), 2)
    else:
        healthy_ref_expr = round(seed_float(f"{seed_key}:h_dn", 11.2, 14.0), 2)
        baseline_disease_expr = round(healthy_ref_expr * (2.0 ** -min(2.5, abs(log2_fc))), 2)

    gap = healthy_ref_expr - baseline_disease_expr

    if intervention_type == "BaseEdit":
        rescue_frac = seed_float(f"{seed_key}:be", 0.91, 0.97)
        perturbed_expr = round(baseline_disease_expr + gap * rescue_frac, 2)
        specificity = round(seed_float(f"{seed_key}:sp_be", 0.93, 0.98), 3)
        interp = (
            f"Base Editing 將風險對偶基因精準回復至參考型，對 {norm_gene} 達到 "
            f"{rescue_frac * 100:.1f}% 表達救援效率且脫靶影響極低。"
        )
    elif intervention_type == "CRISPRi":
        if direction == "upregulation":
            rescue_frac = seed_float(f"{seed_key}:ci", 0.83, 0.91)
            perturbed_expr = round(baseline_disease_expr + gap * rescue_frac, 2)
            specificity = round(seed_float(f"{seed_key}:sp_ci", 0.86, 0.93), 3)
            interp = (
                f"CRISPRi (dCas9-KRAB) 沉默致病增強子後，{norm_gene} 表現由疾病基準 "
                f"{baseline_disease_expr:.2f} 顯著回降至 {perturbed_expr:.2f} (接近健康基準 {healthy_ref_expr:.2f})。"
            )
        else:
            perturbed_expr = round(max(0.4, baseline_disease_expr * 0.62), 2)
            rescue_frac = 0.0
            specificity = round(seed_float(f"{seed_key}:sp_ci_bad", 0.72, 0.81), 3)
            interp = (
                f"警告：{norm_gene} 在疾病狀態已屬功能喪失性下調 (downregulation)，使用 CRISPRi 進一步抑制將惡化表達缺損（禁忌方向）。"
            )
    elif intervention_type == "CRISPRa":
        if direction == "downregulation":
            rescue_frac = seed_float(f"{seed_key}:ca", 0.81, 0.89)
            perturbed_expr = round(baseline_disease_expr + gap * rescue_frac, 2)
            specificity = round(seed_float(f"{seed_key}:sp_ca", 0.84, 0.91), 3)
            interp = (
                f"CRISPRa (dCas9-VP64/p300) 重新活化受損順式調控元件，成功將 {norm_gene} 表現由 "
                f"{baseline_disease_expr:.2f} 提升至 {perturbed_expr:.2f}，高度逼近健康基準。"
            )
        else:
            perturbed_expr = round(baseline_disease_expr * 1.48, 2)
            rescue_frac = 0.0
            specificity = round(seed_float(f"{seed_key}:sp_ca_bad", 0.69, 0.79), 3)
            interp = (
                f"警告：{norm_gene} 在疾病狀態已過度上調 (upregulation)，使用 CRISPRa 活化將顯著加劇致病表現（禁忌方向）。"
            )
    else:  # EnhancerDelete
        if direction == "upregulation":
            rescue_frac = seed_float(f"{seed_key}:ed", 0.79, 0.88)
            perturbed_expr = round(baseline_disease_expr + gap * rescue_frac, 2)
            specificity = round(seed_float(f"{seed_key}:sp_ed", 0.74, 0.83), 3)
            interp = (
                f"Enhancer Delete 切除增強子核心區域有效降低 {norm_gene} 過度表達 ({rescue_frac * 100:.1f}% 救援)，"
                "但須留意鄰近共用增強子基因的潛在旁觀者效應 (bystander shift)。"
            )
        else:
            perturbed_expr = round(max(0.3, baseline_disease_expr * 0.52), 2)
            rescue_frac = 0.0
            specificity = round(seed_float(f"{seed_key}:sp_ed_bad", 0.65, 0.75), 3)
            interp = (
                f"警告：切除下調基因 {norm_gene} 之增強子將導致轉錄進一步崩潰（禁忌方向）。"
            )

    if abs(gap) > 1e-6 and rescue_frac > 0.0:
        achieved = abs(perturbed_expr - baseline_disease_expr) / abs(gap)
        rescue_pct = round(max(0.0, min(100.0, achieved * 100.0)), 1)
    else:
        rescue_pct = 0.0

    off_target_genes: list[dict[str, Any]] = []
    off_scale = 1.65 if intervention_type == "EnhancerDelete" else (0.55 if intervention_type == "BaseEdit" else 1.0)
    for idx, bg in enumerate(nearby_genes[:3]):
        dist = abs(bg["tss"] - variant_pos)
        raw_shift = seed_float(f"{seed_key}:off:{idx}:{intervention_type}", 0.04, 0.24) * off_scale
        shift = round(-raw_shift if intervention_type in {"CRISPRi", "EnhancerDelete"} else raw_shift, 3)
        risk = "Low" if abs(shift) < 0.18 else ("Moderate" if abs(shift) < 0.35 else "High")
        off_target_genes.append(
            {
                "symbol": bg["symbol"],
                "ensembl_id": bg["ensembl_id"],
                "delta_log2_fc": shift,
                "distance_bp": dist,
                "risk_level": risk,
            }
        )

    return {
        "intervention_type": intervention_type,
        "baseline_disease_expr": baseline_disease_expr,
        "perturbed_expr": perturbed_expr,
        "healthy_ref_expr": healthy_ref_expr,
        "rescue_efficiency_pct": rescue_pct,
        "specificity_index": specificity,
        "off_target_genes": off_target_genes,
        "interpretation": interp,
    }


def synthesize_ism_window(
    *,
    resolved_vid: str,
    pos: int,
    norm_ref: str,
    norm_alt: str,
    direction: str,
    log2_fc: float,
    motif_specs: list[dict[str, Any]],
    window_bp: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesize ±(window_bp/2) nucleotide saturation mutagenesis scores and motif hits."""
    sign = 1.0 if direction == "upregulation" else -1.0
    half = max(5, int(window_bp) // 2)
    offsets = list(range(-half, half + 1))

    ref_seq: dict[int, str] = {}
    for off in offsets:
        ref_seq[off] = BASES[seed_int(f"{resolved_vid}:seq:{off}", 0, 3)]
    for m in motif_specs:
        cons = m["consensus_seq"]
        for j, ch in enumerate(cons):
            off = m["start_offset"] + j
            if off in ref_seq and ch in BASES:
                ref_seq[off] = ch
    ref_seq[0] = norm_ref

    sequence_window: list[dict[str, Any]] = []
    for off in offsets:
        r_base = ref_seq[off]
        is_var = off == 0

        motif_weight = 0.08
        for m in motif_specs:
            if m["start_offset"] <= off <= m["end_offset"]:
                motif_weight = max(motif_weight, 0.62)
            elif abs(off - m["start_offset"]) <= 2 or abs(off - m["end_offset"]) <= 2:
                motif_weight = max(motif_weight, 0.28)
        if abs(off) <= 4:
            motif_weight = max(motif_weight, 0.72 if is_var else 0.48)

        scores: dict[str, float] = {}
        for b in BASES:
            if b == r_base:
                scores[b] = 0.0
            elif is_var and b == norm_alt:
                base_mag = min(0.98, max(0.68, abs(log2_fc) * 0.34))
                scores[b] = round(sign * base_mag, 4)
            else:
                raw = seed_float(f"{resolved_vid}:ism:{off}:{b}", -0.95, 0.95)
                if is_var:
                    raw *= 0.65
                else:
                    raw *= motif_weight
                scores[b] = round(raw, 4)

        max_abs = round(max(abs(v) for v in scores.values()), 4)
        sequence_window.append(
            {
                "offset": off,
                "genomic_pos": pos + off,
                "ref_base": r_base,
                "scores": scores,
                "max_abs_score": max_abs,
                "is_variant_pos": is_var,
            }
        )

    motif_hits = [
        {
            "motif_name": m["motif_name"],
            "tf_family": m["tf_family"],
            "start_offset": m["start_offset"],
            "end_offset": m["end_offset"],
            "consensus_seq": m["consensus_seq"],
            "ref_binding_score": round(m["ref_score"], 3),
            "alt_binding_score": round(m["alt_score"], 3),
            "delta_binding": round(m["alt_score"] - m["ref_score"], 3),
            "effect": m["effect"],
            "p_value": m["p_value"],
        }
        for m in motif_specs
    ]
    return sequence_window, motif_hits
