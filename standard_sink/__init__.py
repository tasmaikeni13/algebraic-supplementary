"""Standard Transformer with learned per-head attention sink and TPU Pallas kernels."""

from standard_sink.config import PRESETS, SIZES, build, standard_no_sink, standard_sink
from standard_sink.model import (
    LMConfig,
    count_params,
    decay_mask,
    eval_logprobs,
    forward_hidden,
    head_loss,
    init_params,
    position_tables,
    telemetry_is_probability,
)

__all__ = [
    "LMConfig",
    "PRESETS",
    "SIZES",
    "build",
    "count_params",
    "decay_mask",
    "eval_logprobs",
    "forward_hidden",
    "head_loss",
    "init_params",
    "position_tables",
    "standard_no_sink",
    "standard_sink",
    "telemetry_is_probability",
]
