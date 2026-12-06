"""Unit and numerical tests for standard_sink (CPU float64)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from standard_sink.config import build, standard_no_sink, standard_sink
from standard_sink.model import (
    count_params,
    decay_mask,
    eval_logprobs,
    forward_hidden,
    head_loss,
    init_params,
    position_tables,
)
import standard_sink.standard as S

jax.config.update("jax_enable_x64", True)


def test_standard_sink_parameter_counts():
    key = jax.random.PRNGKey(0)
    # 32k LLaMA tokenizer
    cfg32_base = standard_no_sink("125m", vocab_size=32768)
    cfg32_sink = standard_sink("125m", vocab_size=32768)
    n32_base = count_params(init_params(cfg32_base, key))
    n32_sink = count_params(init_params(cfg32_sink, key))
    assert n32_base == 110_120_448
    assert n32_sink == 110_120_592
    assert n32_sink - n32_base == 12 * 12  # n_layers * n_heads

    # 50k GPT-2 tokenizer
    cfg50_base = standard_no_sink("125m", vocab_size=50257)
    cfg50_sink = standard_sink("125m", vocab_size=50257)
    n50_base = count_params(init_params(cfg50_base, key))
    n50_sink = count_params(init_params(cfg50_sink, key))
    assert n50_base == 123_552_000
    assert n50_sink == 123_552_144
    assert n50_sink - n50_base == 12 * 12


def test_sink_param_and_decay_mask():
    cfg = build("standard_sink", "proxy", d_model=64, n_layers=2, n_heads=2, d_ff=96, vocab_size=97)
    params = init_params(cfg, jax.random.PRNGKey(1))
    assert "sink" in params["layers"]
    assert params["layers"]["sink"].shape == (2, 2)
    np.testing.assert_allclose(params["layers"]["sink"], 0.0)
    mask = decay_mask(params)
    assert mask["embed"] is True
    assert mask["layers"]["w_q"] is True
    assert mask["layers"]["ln1"] is False
    assert mask["layers"]["sink"] is False


def test_softmax_attention_with_sink_matches_explicit_zero_key():
    key = jax.random.PRNGKey(2)
    ks = jax.random.split(key, 4)
    B, H, T, D = 2, 3, 9, 8
    q = jax.random.normal(ks[0], (B, H, T, D), jnp.float64)
    k = jax.random.normal(ks[1], (B, H, T, D), jnp.float64)
    v = jax.random.normal(ks[2], (B, H, T, D), jnp.float64)
    sink = jax.random.normal(ks[3], (1, H, 1, 1), jnp.float64)

    out = S.softmax_attention(q, k, v, sink_logit=sink)

    # Explicit reference: prepend a key with score = sink and value = 0
    s = jnp.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(D)
    mask = jnp.tril(jnp.ones((T, T), bool))[None, None]
    s_masked = jnp.where(mask, s, -jnp.inf)
    sink_col = jnp.broadcast_to(sink, (B, H, T, 1))
    probs = jax.nn.softmax(jnp.concatenate([sink_col, s_masked], axis=-1), axis=-1)[..., 1:]
    ref = jnp.einsum("bhqk,bhkd->bhqd", probs, v)
    # S.softmax_attention computes scores/probs in float32 via preferred_element_type=F32
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)


def test_standard_sink_cpu_forward_grad_and_sink_updates():
    cfg = build("standard_sink", "proxy", d_model=64, n_layers=2, n_heads=2, d_ff=96,
                vocab_size=97, seq_len=16, dtype="float32", remat=False)
    params = init_params(cfg, jax.random.PRNGKey(0))
    tok = jax.random.randint(jax.random.PRNGKey(1), (2, 16), 0, 97)
    tgt = jax.random.randint(jax.random.PRNGKey(2), (2, 16), 0, 97)
    tables = position_tables(cfg, 16)

    def loss_fn(p):
        h = forward_hidden(p, tok, cfg, tables)
        return head_loss(p, h, tgt, cfg)[0]

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert np.isfinite(loss) and loss > 0
    sink_grad = np.asarray(grads["layers"]["sink"])
    assert np.all(np.isfinite(sink_grad))
    assert np.any(sink_grad != 0.0), "sink parameter must receive nonzero gradient"
    lp = eval_logprobs(params, tok, tgt, cfg, tables)
    assert lp.shape == tgt.shape and np.all(lp <= 0)
