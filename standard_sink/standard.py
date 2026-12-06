"""Standard Transformer components (RMSNorm, SwiGLU, RoPE, Softmax w/ optional sink, CE)."""

import math
from typing import Optional

import jax
from jax import lax
import jax.numpy as jnp

F32 = jnp.float32


def rms_norm(x: jax.Array, gain: Optional[jax.Array], eps: float = 1e-5) -> jax.Array:
    """RMS normalization with optional learned gain."""
    xf = jnp.asarray(x)
    xf = xf.astype(jnp.promote_types(xf.dtype, F32))
    tau = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * tau
    if gain is not None:
        y = y * gain.astype(y.dtype)
    return y.astype(x.dtype)


def silu(x: jax.Array) -> jax.Array:
    """SiLU / Swish activation."""
    return x * jax.nn.sigmoid(x)


def rope_table(head_dim: int, seq_len: int, base: float = 10000.0):
    """Trigonometric RoPE cos/sin tables of shape (T, head_dim // 2)."""
    half = head_dim // 2
    theta = 1.0 / (base ** (jnp.arange(half, dtype=F32) / half))
    angles = jnp.arange(seq_len, dtype=F32)[:, None] * theta[None, :]
    return jnp.cos(angles), jnp.sin(angles)


def apply_rotary(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Rotate-half rotation of (B, H, T, D) by tables of shape (T, D/2)."""
    half = x.shape[-1] // 2
    t = x.shape[-2]
    c = cos[:t].astype(x.dtype)[None, None]
    s = sin[:t].astype(x.dtype)[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def softmax_attention(q, k, v, *, sink_logit: Optional[jax.Array] = None):
    """Dense causal softmax attention on (B, H, T, D), optional per-head sink logit."""
    d = q.shape[-1]
    t = q.shape[-2]
    s = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=F32)
    s = s * (1.0 / math.sqrt(d))
    mask = jnp.tril(jnp.ones((t, t), bool))[None, None]
    s = jnp.where(mask, s, -1e30)
    if sink_logit is not None:
        b = jnp.broadcast_to(sink_logit, s.shape[:-1] + (1,))
        p = jax.nn.softmax(jnp.concatenate([s, b], axis=-1), axis=-1)[..., :-1]
    else:
        p = jax.nn.softmax(s, axis=-1)
    out = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=F32)
    return out.astype(q.dtype)


def cross_entropy(logits: jax.Array, targets: jax.Array):
    """Mean cross-entropy and stop-gradient per-token NLL."""
    z = logits.astype(F32)
    lse = jax.nn.logsumexp(z, axis=-1)
    zt = jnp.take_along_axis(z, targets[:, None], axis=-1)[:, 0]
    nll = lse - zt
    return jnp.mean(nll), jax.lax.stop_gradient(nll)
