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


def standard_sink(size: str = "125m", **overrides) -> LMConfig:
    """Learned RMS gains, SwiGLU, RoPE, softmax attention + learned per-head sink, cross-entropy."""
    cfg = LMConfig(**SIZES[size], norm="rms", ffn="swiglu", pos="rope",
                   attn="softmax", sink="learned", sink_init=0.0, qk_norm=False, head="ce")
    return replace(cfg, **overrides)


def standard_no_sink(size: str = "125m", **overrides) -> LMConfig:
    """Baseline standard Transformer without sink (for smoke comparisons)."""
    cfg = LMConfig(**SIZES[size], norm="rms", ffn="swiglu", pos="rope",
                   attn="softmax", sink="none", sink_init=0.0, qk_norm=False, head="ce")
    return replace(cfg, **overrides)


PRESETS = {
    "standard_sink": standard_sink,
    "standard": standard_no_sink,
}


def build(preset: str, size: str = "125m", **overrides) -> LMConfig:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; expected one of {list(PRESETS)}")
    return PRESETS[preset](size, **overrides)
