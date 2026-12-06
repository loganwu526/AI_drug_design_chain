"""Deterministic biophysical simulation primitives for 1 Mb tracks, E2G links, and cell-state effects."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Optional

from backend.engine.benchmark_cases import CELL_STATE_ATLAS, CELL_STATE_BY_ID

BASES: tuple[str, str, str, str] = ("A", "C", "G", "T")
CHROM_LIST: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
WINDOW_SIZE = 1_000_000
NUM_TRACK_BINS = 120


def seed_float(key: str, low: float = 0.0, high: float = 1.0) -> float:
    """Deterministic pseudo-random float in [low, high] derived from SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return low + (high - low) * raw


def seed_int(key: str, low: int, high: int) -> int:
    """Deterministic integer in [low, high] inclusive."""
    if high <= low:
        return low
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big")
    return low + (raw % (high - low + 1))


def normalize_chrom(chrom: Optional[str]) -> str:
    """Normalize chromosome name to hg38 chr-prefixed format."""
    if not chrom:
        return "chr1"
    c = chrom.strip()
    if not c.lower().startswith("chr"):
        c = f"chr{c}"
    else:
        c = "chr" + c[3:]
    if c.lower() == "chrx":
        return "chrX"
    if c.lower() == "chry":
        return "chrY"
    return c


def normalize_base(base: Optional[str], default: str = "A") -> str:
    """Extract first canonical nucleotide base A/C/G/T."""
    if not base:
        return default
    for ch in base.strip().upper():
        if ch in BASES:
            return ch
    return default


def parse_variant_string(text: str) -> Optional[dict[str, Any]]:
    """Parse genomic variant strings such as chr21:39099950:T:C or chr21:39099950 T>C."""
    clean = text.strip()
    patterns = [
        r"^(chr)?([0-9]{1,2}|X|Y)[:\-_](\d+)[:\-_\s]+([ACGTacgt]+)\s*[/:\->_]+\s*([ACGTacgt]+)$",
        r"^(chr)?([0-9]{1,2}|X|Y)[:\-_](\d+)[:\-_]([ACGTacgt]+)[:\-_]([ACGTacgt]+)$",
        r"^(chr)?([0-9]{1,2}|X|Y)[:\-_](\d+)$",
    ]
    for idx, pattern in enumerate(patterns):
        match = re.match(pattern, clean, flags=re.IGNORECASE)
        if match:
            chrom = normalize_chrom(match.group(2))
            pos = max(1, int(match.group(3)))
            if idx < 2:
                ref = normalize_base(match.group(4), "A")
                alt = normalize_base(match.group(5), "G" if ref != "G" else "A")
            else:
                ref = BASES[seed_int(f"{chrom}:{pos}:ref", 0, 3)]
                alt = BASES[(BASES.index(ref) + 2) % 4]
            return {
                "chrom": chrom,
                "pos": pos,
                "ref": ref,
                "alt": alt,
                "variant_id": f"{chrom}:{pos}:{ref}:{alt}",
            }
    return None


def synthesize_tracks(
    *,
    seed_key: str,
    win_start: int,
    win_end: int,
    variant_pos: int,
    target_tss: int,
    gene_start: int,
    gene_end: int,
    direction: str,
    log2_fc: float,
    genes_in_window: list[dict[str, Any]],
    num_bins: int = NUM_TRACK_BINS,
) -> dict[str, Any]:
    """Generate 120-bin biophysical RNA-seq, ATAC-seq, and H3K27ac signals across 1 Mb."""
    step = (win_end - win_start) / float(num_bins - 1)
    positions = [int(round(win_start + i * step)) for i in range(num_bins)]
    positions[0] = win_start
    positions[-1] = win_end

    sign = 1.0 if direction == "upregulation" else -1.0
    effect_scale = min(3.2, max(0.8, abs(log2_fc)))
    fold_ratio = 2.0 ** max(-2.2, min(2.8, log2_fc))

    rna_ref: list[float] = []
    rna_alt: list[float] = []
    atac_ref: list[float] = []
    atac_alt: list[float] = []
    h3k_ref: list[float] = []
    h3k_alt: list[float] = []

    flank_1 = variant_pos - 72_000
    flank_2 = target_tss + (58_000 if target_tss < variant_pos else -58_000)

    for idx, pos in enumerate(positions):
        noise = seed_float(f"{seed_key}:bin:{idx}", 0.04, 0.16)

        enh_peak = math.exp(-0.5 * ((pos - variant_pos) / 14_000.0) ** 2)
        prom_peak = math.exp(-0.5 * ((pos - target_tss) / 18_000.0) ** 2)
        flank_peak = 0.55 * math.exp(-0.5 * ((pos - flank_1) / 15_000.0) ** 2) + 0.45 * math.exp(
            -0.5 * ((pos - flank_2) / 15_000.0) ** 2
        )

        bystander_prom = 0.0
        bystander_rna = 0.0
        for g in genes_in_window:
            if g["is_target"]:
                continue
            bystander_prom += 0.42 * math.exp(-0.5 * ((pos - g["tss"]) / 16_000.0) ** 2)
            if g["start"] <= pos <= g["end"]:
                bystander_rna += 0.55
            else:
                bystander_rna += 0.25 * math.exp(-0.5 * ((pos - g["tss"]) / 20_000.0) ** 2)

        if direction == "upregulation":
            a_ref = 0.22 + noise + 1.15 * enh_peak + 1.45 * prom_peak + flank_peak + bystander_prom
            a_alt = a_ref + (1.75 * effect_scale * enh_peak) + (0.95 * effect_scale * prom_peak)
        else:
            a_ref = 0.22 + noise + (1.65 * effect_scale * enh_peak) + 1.85 * prom_peak + flank_peak + bystander_prom
            a_alt = max(0.18, a_ref - (1.28 * effect_scale * enh_peak) - (0.72 * effect_scale * prom_peak))

        enh_broad = math.exp(-0.5 * ((pos - variant_pos) / 26_000.0) ** 2)
        prom_broad = math.exp(-0.5 * ((pos - target_tss) / 28_000.0) ** 2)
        if direction == "upregulation":
            h_ref = 0.18 + 0.8 * noise + 0.95 * enh_broad + 1.25 * prom_broad + 0.7 * flank_peak + 0.65 * bystander_prom
            h_alt = h_ref + (1.55 * effect_scale * enh_broad) + (0.85 * effect_scale * prom_broad)
        else:
            h_ref = 0.18 + 0.8 * noise + (1.45 * effect_scale * enh_broad) + 1.65 * prom_broad + 0.7 * flank_peak + 0.65 * bystander_prom
            h_alt = max(0.15, h_ref - (1.12 * effect_scale * enh_broad) - (0.64 * effect_scale * prom_broad))

        span = max(25_000.0, float(gene_end - gene_start))
        gene_mid = 0.5 * (gene_start + gene_end)
        body_envelope = math.exp(-0.5 * ((pos - gene_mid) / (0.55 * span + 18_000.0)) ** 2)
        tss_shoulder = 0.65 * math.exp(-0.5 * ((pos - target_tss) / 22_000.0) ** 2)
        target_rna_base = 0.95 * body_envelope + tss_shoulder

        if direction == "upregulation":
            r_ref = 0.12 + 0.5 * noise + 0.85 * target_rna_base + bystander_rna
            r_alt = 0.12 + 0.5 * noise + (0.85 * fold_ratio * target_rna_base) + bystander_rna + (
                0.18 * sign * enh_peak
            )
        else:
            r_ref = 0.12 + 0.5 * noise + (2.65 * target_rna_base) + bystander_rna
            r_alt = 0.12 + 0.5 * noise + (2.65 * fold_ratio * target_rna_base) + bystander_rna

        rna_ref.append(round(max(0.05, r_ref), 4))
        rna_alt.append(round(max(0.05, r_alt), 4))
        atac_ref.append(round(max(0.05, a_ref), 4))
        atac_alt.append(round(max(0.05, a_alt), 4))
        h3k_ref.append(round(max(0.05, h_ref), 4))
        h3k_alt.append(round(max(0.05, h_alt), 4))

    return {
        "positions": positions,
        "rna_seq": {
            "ref": rna_ref,
            "alt": rna_alt,
            "delta": [round(a - r, 4) for r, a in zip(rna_ref, rna_alt)],
        },
        "atac_seq": {
            "ref": atac_ref,
            "alt": atac_alt,
            "delta": [round(a - r, 4) for r, a in zip(atac_ref, atac_alt)],
        },
        "h3k27ac": {
            "ref": h3k_ref,
            "alt": h3k_alt,
            "delta": [round(a - r, 4) for r, a in zip(h3k_ref, h3k_alt)],
        },
    }


def synthesize_e2g_links(
    *,
    seed_key: str,
    variant_pos: int,
    target_gene: dict[str, Any],
    genes_in_window: list[dict[str, Any]],
    primary_cell_state_id: str,
    direction: str,
    log2_fc: float,
    causal_prob: float,
) -> list[dict[str, Any]]:
    """Generate Enhancer-to-Gene regulatory arc predictions for the locus."""
    links: list[dict[str, Any]] = []
    sign = 1.0 if direction == "upregulation" else -1.0
    strength = min(0.65, max(0.25, abs(log2_fc) * 0.22))

    if sign > 0:
        ref_score = round(max(0.12, 0.36 - 0.14 * causal_prob), 4)
        alt_score = round(min(0.98, ref_score + strength * causal_prob), 4)
    else:
        ref_score = round(min(0.92, 0.56 + 0.28 * causal_prob), 4)
        alt_score = round(max(0.08, ref_score - strength * causal_prob), 4)

    links.append(
        {
            "enhancer_start": variant_pos - 750,
            "enhancer_end": variant_pos + 750,
            "gene_symbol": target_gene["symbol"],
            "gene_tss": target_gene["tss"],
            "ref_score": ref_score,
            "alt_score": alt_score,
            "delta_score": round(alt_score - ref_score, 4),
            "cell_state_id": primary_cell_state_id,
        }
    )

    for idx, offset in enumerate((-68_000, 74_000)):
        enh_mid = variant_pos + offset
        r_s = round(seed_float(f"{seed_key}:sec_ref:{idx}", 0.22, 0.45), 4)
        delta = round(sign * seed_float(f"{seed_key}:sec_del:{idx}", 0.04, 0.14), 4)
        a_s = round(max(0.02, min(0.95, r_s + delta)), 4)
        links.append(
            {
                "enhancer_start": enh_mid - 600,
                "enhancer_end": enh_mid + 600,
                "gene_symbol": target_gene["symbol"],
                "gene_tss": target_gene["tss"],
                "ref_score": r_s,
                "alt_score": a_s,
                "delta_score": round(a_s - r_s, 4),
                "cell_state_id": primary_cell_state_id,
            }
        )

    bystanders = [g for g in genes_in_window if not g["is_target"]][:3]
    for idx, bg in enumerate(bystanders):
        r_b = round(seed_float(f"{seed_key}:by_ref:{idx}", 0.12, 0.34), 4)
        delta_b = round(sign * seed_float(f"{seed_key}:by_del:{idx}", 0.005, 0.035), 4)
        a_b = round(max(0.02, min(0.95, r_b + delta_b)), 4)
        links.append(
            {
                "enhancer_start": variant_pos - 750,
                "enhancer_end": variant_pos + 750,
                "gene_symbol": bg["symbol"],
                "gene_tss": bg["tss"],
                "ref_score": r_b,
                "alt_score": a_b,
                "delta_score": round(a_b - r_b, 4),
                "cell_state_id": primary_cell_state_id,
            }
        )

    return links


def synthesize_cell_state_effects(
    *,
    seed_key: str,
    primary_cell_state_id: str,
    primary_log2_fc: float,
    primary_causal_prob: float,
    primary_direction: str,
    related_states: dict[str, float],
    active_override_state_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Compute regulatory effect across all 24 single-cell states."""
    primary_lineage = CELL_STATE_BY_ID[primary_cell_state_id]["lineage"]
    highlighted_id = (
        active_override_state_id
        if active_override_state_id in CELL_STATE_BY_ID
        else primary_cell_state_id
    )
    effects: list[dict[str, Any]] = []

    for idx, cs in enumerate(CELL_STATE_ATLAS):
        cid = cs["cell_state_id"]
        base_ref = float(cs["baseline_expr"])

        if cid == primary_cell_state_id:
            lfc = round(float(primary_log2_fc), 4)
            cprob = round(float(primary_causal_prob), 4)
            direction = primary_direction
            if direction == "upregulation":
                ref_expr = round(max(1.2, base_ref * 0.55), 3)
                alt_expr = round(ref_expr * (2.0 ** lfc), 3)
            else:
                ref_expr = round(max(4.5, base_ref), 3)
                alt_expr = round(ref_expr * (2.0 ** lfc), 3)
            atac_delta = round(lfc * 0.85, 3)
        elif cid in related_states:
            lfc = round(float(related_states[cid]), 4)
            direction = "upregulation" if lfc >= 0 else "downregulation"
            cprob = round(
                min(
                    0.86,
                    max(0.28, primary_causal_prob * (abs(lfc) / max(abs(primary_log2_fc), 0.5)) * 0.78),
                ),
                4,
            )
            ref_expr = round(base_ref * 0.72, 3)
            alt_expr = round(ref_expr * (2.0 ** lfc), 3)
            atac_delta = round(lfc * 0.72, 3)
        else:
            same_lineage = cs["lineage"] == primary_lineage
            raw_mag = seed_float(
                f"{seed_key}:{idx}:{cid}",
                0.18 if same_lineage else 0.02,
                0.52 if same_lineage else 0.19,
            )
            lfc_val = raw_mag if primary_log2_fc >= 0 else -raw_mag
            if not same_lineage and seed_float(f"{seed_key}:flip:{idx}", 0.0, 1.0) < 0.25:
                lfc_val = -lfc_val * 0.6
            lfc = round(lfc_val, 4)
            direction = "upregulation" if lfc >= 0 else "downregulation"
            cprob = round(
                seed_float(
                    f"{seed_key}:prob:{idx}",
                    0.15 if same_lineage else 0.02,
                    0.42 if same_lineage else 0.16,
                ),
                4,
            )
            ref_expr = round(base_ref * seed_float(f"{seed_key}:ref:{idx}", 0.65, 1.1), 3)
            alt_expr = round(ref_expr * (2.0 ** lfc), 3)
            atac_delta = round(lfc * 0.68, 3)

        effects.append(
            {
                "cell_state_id": cid,
                "label": cs["label"],
                "tissue": cs["tissue"],
                "lineage": cs["lineage"],
                "umap_x": cs["umap_x"],
                "umap_y": cs["umap_y"],
                "ref_expr": ref_expr,
                "alt_expr": alt_expr,
                "log2_fc": lfc,
                "atac_delta": atac_delta,
                "causal_prob": cprob,
                "direction": direction,
                "is_primary": cid == highlighted_id,
            }
        )
    return effects
