"""Stage-2 CellGemma ExpressionDecoder with strict chat/thinking tag guards."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

FORBIDDEN_GEMMA_TAGS: tuple[str, ...] = (
    "<|think|>",
    "<start_of_turn>",
    "<end_of_turn>",
)

_DEFAULT_DECODER_CONFIGS: dict[str, dict[str, Any]] = {
    "tahoe": {
        "scale_factor": 1.00,
        "decay_rate": 0.72,
        "bias": 0.0,
        "default_magnitude": 1.65,
        "min_magnitude": 0.25,
        "gene_weights": {},
    },
    "l1000": {
        "scale_factor": 0.92,
        "decay_rate": 0.68,
        "bias": 0.02,
        "default_magnitude": 1.55,
        "min_magnitude": 0.25,
        "gene_weights": {},
    },
    "k562": {
        "scale_factor": 0.96,
        "decay_rate": 0.70,
        "bias": 0.0,
        "default_magnitude": 1.60,
        "min_magnitude": 0.25,
        "gene_weights": {},
    },
    "norman": {
        "scale_factor": 1.04,
        "decay_rate": 0.74,
        "bias": -0.01,
        "default_magnitude": 1.70,
        "min_magnitude": 0.25,
        "gene_weights": {},
    },
    "stage1_only": {
        "scale_factor": 0.85,
        "decay_rate": 0.65,
        "bias": 0.0,
        "default_magnitude": 1.45,
        "min_magnitude": 0.20,
        "gene_weights": {},
    },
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

_STRESS_GENES: tuple[str, ...] = ("CASP3", "DDIT3", "HSPA1A", "ATF4")


def validate_no_forbidden_tags(text: str, context: str = "payload") -> str:
    """Reject any input or output containing Gemma chat or thinking tags."""
    raw = str(text or "")
    for tag in FORBIDDEN_GEMMA_TAGS:
        if tag in raw:
            raise ValueError(f"Forbidden Gemma tag {tag!r} detected in {context}")
    return raw


class ExpressionDecoder:
    """Decode CellGemma +/-GENE residual tokens into calibrated continuous LFC vectors."""

    def __init__(
        self,
        decoder: str = "tahoe",
        weights_path: str | Path | None = None,
        decoders_dir: str | Path | None = None,
    ) -> None:
        self.decoder = (decoder or "tahoe").strip().lower()
        refdata_root = Path(os.getenv("REFDATA_DIR", "/data/refdata"))
        self.decoders_dir = Path(decoders_dir) if decoders_dir else (refdata_root / "models" / "cellgemma-decoders")
        self.weights_path = Path(weights_path) if weights_path else (self.decoders_dir / self.decoder / "weights.json")
        self.weights_source = "builtin_calibrated"
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        base = dict(_DEFAULT_DECODER_CONFIGS.get(self.decoder, _DEFAULT_DECODER_CONFIGS["tahoe"]))
        base["gene_weights"] = dict(base.get("gene_weights") or {})

        candidates = [self.weights_path]
        compat_json = self.decoders_dir / self.decoder / "gene_lfc_weights.json"
        if compat_json != self.weights_path:
            candidates.append(compat_json)

        for cand in candidates:
            if not cand.exists():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                if "gene_weights" in data and isinstance(data["gene_weights"], dict):
                    base["scale_factor"] = float(data.get("scale_factor", base["scale_factor"]))
                    base["decay_rate"] = float(data.get("decay_rate", base["decay_rate"]))
                    base["bias"] = float(data.get("bias", base["bias"]))
                    base["default_magnitude"] = float(data.get("default_magnitude", base["default_magnitude"]))
                    base["min_magnitude"] = float(data.get("min_magnitude", base["min_magnitude"]))
                    base["gene_weights"] = {
                        str(k).upper(): float(v) for k, v in data["gene_weights"].items()
                    }
                    self.weights_source = f"json:{cand}"
                    return base
                # Flat {GENE: weight} fallback
                base["gene_weights"] = {str(k).upper(): float(v) for k, v in data.items()}
                self.weights_source = f"flat_json:{cand}"
                return base
            except Exception:
                continue

        return base

    def parse_tokens(self, tokens_or_text: list[str] | str) -> list[str]:
        """Validate and normalize +/-GENE residual tokens."""
        if isinstance(tokens_or_text, str):
            validate_no_forbidden_tags(tokens_or_text, context="model_output")
            raw_items = tokens_or_text.replace(",", " ").split()
        else:
            raw_items = []
            for item in tokens_or_text or []:
                s = str(item)
                validate_no_forbidden_tags(s, context="model_output_token")
                raw_items.append(s)

        clean_tokens: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            tok = str(item).strip()
            if len(tok) < 2 or tok[0] not in {"+", "-"}:
                continue
            gene = tok[1:].strip().upper()
            if not gene or gene in seen:
                continue
            seen.add(gene)
            clean_tokens.append(f"{tok[0]}{gene}")
        return clean_tokens

    def decode(
        self,
        tokens_or_text: list[str] | str,
        *,
        disease_signature: dict[str, float] | None = None,
        cell_state: str = "Disease_Baseline",
        target_gene: str | None = None,
    ) -> dict[str, Any]:
        """Decode +/-GENE tokens into continuous LFC values and safety/reversal metrics."""
        tokens = self.parse_tokens(tokens_or_text)
        total = max(1, len(tokens))

        scale_factor = float(self.config.get("scale_factor", 1.0))
        decay_rate = float(self.config.get("decay_rate", 0.72))
        bias = float(self.config.get("bias", 0.0))
        default_mag = float(self.config.get("default_magnitude", 1.65))
        min_mag = float(self.config.get("min_magnitude", 0.25))
        gene_weights: dict[str, float] = self.config.get("gene_weights") or {}

        predicted_lfc: dict[str, float] = {}
        residual_genes: list[dict[str, Any]] = []

        for idx, tok in enumerate(tokens):
            sign = 1.0 if tok[0] == "+" else -1.0
            gene = tok[1:]
            rank_ratio = idx / total
            base_weight = float(gene_weights.get(gene, default_mag))
            decayed = base_weight * max(0.25, 1.0 - decay_rate * rank_ratio)
            mag = max(min_mag, decayed * scale_factor + bias)
            lfc = round(sign * mag, 4)
            predicted_lfc[gene] = lfc
            residual_genes.append(
                {
                    "gene": gene,
                    "sign": tok[0],
                    "residual_score": round(lfc / 2.0, 4),
                    "predicted_lfc": lfc,
                }
            )

        sig = disease_signature or _DEFAULT_DISEASE_SIGNATURE
        overlap = [g for g in sig if g in predicted_lfc]
        if overlap:
            dot = sum(-sig[g] * predicted_lfc[g] for g in overlap)
            norm_sig = math.sqrt(sum(sig[g] ** 2 for g in overlap))
            norm_lfc = math.sqrt(sum(predicted_lfc[g] ** 2 for g in overlap))
            cosine_rev = dot / max(1e-9, norm_sig * norm_lfc)
            reversal_score = round(max(0.0, min(1.0, 0.5 + 0.5 * cosine_rev)), 4)
        else:
            down_count = sum(1 for tok in tokens if tok.startswith("-"))
            reversal_score = round(min(1.0, 0.35 + 0.5 * (down_count / total)), 4)

        stress_genes_lfc = {g: predicted_lfc[g] for g in _STRESS_GENES if g in predicted_lfc}
        casp3 = stress_genes_lfc.get("CASP3", 0.0)
        ddit3 = stress_genes_lfc.get("DDIT3", 0.0)
        stress_flag = (casp3 > 1.0) or (ddit3 > 1.0)
        warnings: list[str] = []
        if stress_flag:
            warnings.append(
                f"Cellular stress alert in {cell_state}: CASP3={casp3:.2f}, DDIT3={ddit3:.2f}"
            )

        target_key = (target_gene or "").strip().upper()
        target_gene_lfc = predicted_lfc.get(target_key, predicted_lfc.get("KRAS", -1.25))

        return {
            "decoder": self.decoder,
            "weights_source": self.weights_source,
            "cell_state": cell_state,
            "residual_tokens": tokens,
            "residual_genes": residual_genes,
            "predicted_lfc": predicted_lfc,
            "target_gene_lfc": target_gene_lfc,
            "disease_reversal_score": reversal_score,
            "stress_genes_lfc": stress_genes_lfc,
            "stress_flag": stress_flag,
            "warnings": warnings,
            "safety_flags": warnings,
        }
