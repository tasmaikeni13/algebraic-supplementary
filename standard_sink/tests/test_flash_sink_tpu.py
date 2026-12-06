"""TPU checks: Pallas flash attention with learned sink and fused CE head (50k & 32k)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import standard_sink.standard as S
from standard_sink.kernels.flash import flash_attention
from standard_sink.kernels.fused_head import fused_head

pytestmark = pytest.mark.skipif(jax.devices()[0].platform != "tpu", reason="needs a TPU")


@pytest.fixture(autouse=True)
def float32_pallas_context():
    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64(False):
        yield


@pytest.mark.parametrize("seq_len,use_sink", [
    (128, True), (256, True), (512, True), (1024, True), (2048, True),
    (512, False), (2048, False),
])
def test_flash_softmax_matches_dense_all_buckets(seq_len, use_sink):
    B, H, D = 2, 12, 64
    ks = jax.random.split(jax.random.PRNGKey(7), 5)
    q = jax.random.normal(ks[0], (B, H, seq_len, D), jnp.bfloat16)
    k = jax.random.normal(ks[1], (B, H, seq_len, D), jnp.bfloat16)
    v = jax.random.normal(ks[2], (B, H, seq_len, D), jnp.bfloat16)
    g = jax.random.normal(ks[3], (B, H, seq_len, D), jnp.bfloat16)
    sink = (jax.random.normal(ks[4], (H,), jnp.float32) * 0.5)[None, :, None, None] if use_sink else None

    f_flash = lambda q, k, v, s: flash_attention(q, k, v, s, kind="softmax", block=512, range_guard=False)
    f_dense = lambda q, k, v, s: S.softmax_attention(q, k, v, sink_logit=s)

    o_flash = jax.jit(f_flash)(q, k, v, sink)
    o_dense = jax.jit(f_dense)(q, k, v, sink)
    np.testing.assert_allclose(np.asarray(o_flash, jnp.float32), np.asarray(o_dense, jnp.float32),
                               atol=1.5e-2, rtol=1.5e-2)

    loss_flash = lambda q, k, v, s: jnp.sum(f_flash(q, k, v, s).astype(jnp.float32) * g.astype(jnp.float32))
    loss_dense = lambda q, k, v, s: jnp.sum(f_dense(q, k, v, s).astype(jnp.float32) * g.astype(jnp.float32))
    argnums = (0, 1, 2, 3) if use_sink else (0, 1, 2)
    g1 = jax.jit(jax.grad(loss_flash, argnums=argnums))(q, k, v, sink)
    g2 = jax.jit(jax.grad(loss_dense, argnums=argnums))(q, k, v, sink)
    for idx, (a, b) in enumerate(zip(g1, g2)):
        a, b = np.asarray(a, jnp.float32), np.asarray(b, jnp.float32)
        assert np.isfinite(a).all()
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6)
        assert rel < 0.025, f"seq={seq_len} sink={use_sink} arg={idx} rel={rel}"


@pytest.mark.parametrize("vocab_size", [32768, 50257])
def test_fused_ce_head_matches_dense_for_both_vocabs(vocab_size):
    N, d = 512, 768
    ks = jax.random.split(jax.random.PRNGKey(19), 3)
    h = jax.random.normal(ks[0], (N, d), jnp.bfloat16) * 0.5
    embed = jax.random.normal(ks[1], (vocab_size, d), jnp.float32) * 0.02
    tgt = jax.random.randint(ks[2], (N,), 0, vocab_size)

    def f_fused(h_, e_):
        return fused_head(h_, e_, tgt, kind="ce", block_n=128, block_v=512)[0]

    def f_dense(h_, e_):
        logits = jnp.matmul(h_, e_.astype(h_.dtype).T, preferred_element_type=jnp.float32)
        return S.cross_entropy(logits, tgt)[0]

    v1, g1 = jax.jit(jax.value_and_grad(f_fused, argnums=(0, 1)))(h, embed)
    v2, g2 = jax.jit(jax.value_and_grad(f_dense, argnums=(0, 1)))(h, embed)
    np.testing.assert_allclose(float(v1), float(v2), atol=1e-2, rtol=1e-2)
    for a, b in zip(g1, g2):
        a, b = np.asarray(a, jnp.float32), np.asarray(b, jnp.float32)
        assert np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6) < 0.02
