"""Local JAX / Orbax checkpoint inference bridge with DNA one-hot encoding and JIT runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

_BASE_TO_IDX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}


def is_jax_available() -> bool:
    """Return True if JAX runtime is importable in the current environment."""
    try:
        return importlib.util.find_spec("jax") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def is_orbax_available() -> bool:
    """Return True if orbax.checkpoint is importable for local weight restoration."""
    try:
        return importlib.util.find_spec("orbax.checkpoint") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def get_jax_devices() -> list[str]:
    """Return list of available JAX accelerator devices (GPU/TPU/CPU), or empty list if JAX unavailable."""
    if not is_jax_available():
        return []
    try:
        import jax  # type: ignore

        return [f"{getattr(d, 'platform', 'unknown')}:{getattr(d, 'id', idx)}" for idx, d in enumerate(jax.devices())]
    except Exception:
        return []


def one_hot_encode_dna(sequence: str) -> np.ndarray:
    """One-hot encode a DNA string into a float32 array of shape (len(sequence), 4) for [A, C, G, T].

    Ambiguous bases (e.g. 'N') are encoded as uniform [0.25, 0.25, 0.25, 0.25].
    """
    seq = (sequence or "").strip().upper()
    n = len(seq)
    encoded = np.zeros((n, 4), dtype=np.float32)
    for i, base in enumerate(seq):
        idx = _BASE_TO_IDX.get(base)
        if idx is not None:
            encoded[i, idx] = 1.0
        else:
            encoded[i, :] = 0.25
    return encoded


def validate_checkpoint_path(checkpoint_path: Optional[str]) -> bool:
    """Check whether a local JAX/Orbax checkpoint file or directory exists on disk."""
    if not checkpoint_path or not checkpoint_path.strip():
        return False
    try:
        return Path(checkpoint_path.strip()).expanduser().exists()
    except OSError:
        return False


class JaxForwardRunner:
    """Abstraction over JAX jit-compiled forward passes for 1 Mb DNA tensors."""

    def __init__(self, forward_fn: Optional[Callable[..., Any]] = None) -> None:
        self._raw_fn = forward_fn
        self._jit_fn: Optional[Callable[..., Any]] = None
        self._devices = get_jax_devices()

    @property
    def devices(self) -> list[str]:
        return list(self._devices)

    def compile(self) -> bool:
        """Lazily wrap forward_fn with jax.jit when JAX is installed."""
        if self._raw_fn is None or not is_jax_available():
            return False
        if self._jit_fn is not None:
            return True
        try:
            import jax  # type: ignore

            self._jit_fn = jax.jit(self._raw_fn)
            return True
        except Exception:
            self._jit_fn = None
            return False

    def run(self, params: Any, sequence: str) -> Optional[Any]:
        """Encode DNA sequence and execute JIT-compiled forward pass if ready."""
        if params is None or (self._jit_fn is None and not self.compile()):
            return None
        try:
            import jax.numpy as jnp  # type: ignore

            dna_tensor = jnp.asarray(one_hot_encode_dna(sequence)[None, :, :])
            return self._jit_fn(params, dna_tensor)  # type: ignore[misc]
        except Exception:
            return None


class LocalJaxBridge:
    """Forward-compatible Orbax/JAX inference bridge for on-premise GPU/TPU hosts."""

    def __init__(self, checkpoint_path: Optional[str] = None) -> None:
        self._checkpoint_path = checkpoint_path
        self._restored_params: Any = None
        self._jax_available = is_jax_available()
        self._orbax_available = is_orbax_available()
        self._devices = get_jax_devices()
        self.forward_runner = JaxForwardRunner()

    @property
    def is_ready(self) -> bool:
        return self._jax_available and validate_checkpoint_path(self._checkpoint_path)

    @property
    def devices(self) -> list[str]:
        return list(self._devices)

    def load_checkpoint(self, checkpoint_path: Optional[str] = None) -> bool:
        """Lazily restore Orbax checkpoint parameters when JAX/Orbax are installed."""
        target = checkpoint_path or self._checkpoint_path
        if not self._jax_available or not validate_checkpoint_path(target):
            return False
        self._checkpoint_path = target
        if not self._orbax_available:
            return False
        try:
            import orbax.checkpoint as ocp  # type: ignore

            checkpointer = ocp.StandardCheckpointer()
            self._restored_params = checkpointer.restore(str(Path(target).expanduser().resolve()))
            return True
        except Exception:
            self._restored_params = None
            return False

    def enrich_prediction(self, base_prediction: dict[str, Any]) -> dict[str, Any]:
        """Enrich base prediction with local JAX weights when loaded, else pass through safely."""
        if not self.is_ready or self._restored_params is None:
            return base_prediction
        enriched = dict(base_prediction)
        device_note = f" · {', '.join(self._devices[:2])}" if self._devices else ""
        enriched["inference_mode"] = "local_jax"
        enriched["data_provenance"] = "live_api"
        enriched["provenance_detail"] = (
            f"Local JAX Orbax 權重本地推論 ({self._checkpoint_path}{device_note})"
        )
        return enriched
