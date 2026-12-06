"""Standard Transformer with learned per-head attention sink presets."""

from dataclasses import replace
from typing import Dict

from standard_sink.model import LMConfig

SIZES: Dict[str, Dict[str, int]] = {
    "proxy": dict(d_model=384, n_layers=8, n_heads=6, d_ff=1024),
    "125m": dict(d_model=768, n_layers=12, n_heads=12, d_ff=2048),
    "350m": dict(d_model=1024, n_layers=24, n_heads=16, d_ff=2688),
    "1b": dict(d_model=1536, n_layers=32, n_heads=24, d_ff=4224),
}


def _make_standard(size: str, *, sink: str, qk_norm: bool, **overrides) -> LMConfig:
    cfg = LMConfig(**SIZES[size], norm="rms", ffn="swiglu", pos="rope",
                   attn="softmax", sink=sink, sink_init=0.0, qk_norm=qk_norm, head="ce")
    return replace(cfg, **overrides)


def standard_sink(size: str = "125m", **overrides) -> LMConfig:
    """Learned RMS gains, SwiGLU, RoPE, softmax attention + learned per-head sink, cross-entropy."""
    return _make_standard(size, sink="learned", qk_norm=False, **overrides)


def standard_no_sink(size: str = "125m", **overrides) -> LMConfig:
    """Baseline standard Transformer without sink."""
    return _make_standard(size, sink="none", qk_norm=False, **overrides)


def standard_qknorm(size: str = "125m", **overrides) -> LMConfig:
    """Standard Transformer with learned QK-Norm RMS gains and no attention sink."""
    return _make_standard(size, sink="none", qk_norm=True, **overrides)


def standard_sink_qknorm(size: str = "125m", **overrides) -> LMConfig:
    """Standard Transformer with both learned QK-Norm RMS gains and learned per-head sink."""
    return _make_standard(size, sink="learned", qk_norm=True, **overrides)


PRESETS = {
    "standard_sink": standard_sink,
    "standard": standard_no_sink,
    "standard_qknorm": standard_qknorm,
    "standard_sink_qknorm": standard_sink_qknorm,
}


def build(preset: str, size: str = "125m", **overrides) -> LMConfig:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; expected one of {list(PRESETS)}")
    return PRESETS[preset](size, **overrides)
