# algebraic-supplementary

## Factorial Ablation of 14 Hybrid Architectures & Algebraic Transformer Benchmark

This repository contains the supplementary experimental suite, raw training logs, and ablation evaluation scripts for the Algebraic Transformer. Pretraining was conducted at 125M parameter scale on 2.5B tokens of FineWeb-Edu across Google Cloud TPU v4-32 and v4-64 slices with AdamW (seed 42).

### 1. Complete 16-Architecture Factorial Matrix (Cosine Schedule Parity)

This benchmark evaluates all 16 combinatorial permutations ($2^4$) of the 4 Transformer architectural components:
- **Position**: `RoPE` (Standard transcendental) vs `Cayley` (Pure algebraic $SO(d)$ rational rotation, head dimension $d_h=64$)
- **FFN**: `SwiGLU` (Standard transcendental $\sigma(x)$) vs `ALU-GLU` (Pure algebraic rational curve $x / \sqrt{1 + x^2}$)
- **Attention**: `Softmax` (Standard transcendental $\exp(x)$) vs `Asinh` (Pure algebraic power attention $\rho(s/8)^{16}$ + QK-norm + learned sink)
- **Head**: `CE` (Standard cross-entropy) vs `Alg-CE` (Pure algebraic gradient of rational likelihood $\rho(z/2)^8$)

| ID | Architecture Preset | Position | FFN | Attention | Head | Params | Eval NLL | Eval PPL | $\Delta$ vs Standard | $\Delta$ vs Algebraic | Throughput | Train Time |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BASE** | `standard_cosine` | RoPE | SwiGLU | Softmax | CE | 110.12M | **2.9136** | 18.42 | 0.0000 | +0.0379 | ~760k tok/s | ~55 min |
| **H01** | `hybrid_cayley_swiglu_softmax_ce` | cayley_geo | swiglu | softmax | ce | 110.12M | **2.9177** | 18.50 | +0.0041 | +0.0420 | 757,405 tok/s | 55.2 min |
| **H02** | `hybrid_rope_alu_softmax_ce` | rope | alu_glu | softmax | ce | 110.12M | **2.9164** | 18.47 | +0.0028 | +0.0407 | 742,373 tok/s | 56.3 min |
| **H03** | `hybrid_rope_swiglu_asinh_ce` | rope | swiglu | asinh | ce | 110.12M | **2.8974** | 18.13 | **-0.0162** | +0.0217 | 533,830 tok/s | 78.3 min |
| **H04** | `hybrid_rope_swiglu_softmax_alg_ce` | rope | swiglu | softmax | alg_ce | 110.12M | **2.9013** | 18.20 | **-0.0123** | +0.0256 | 756,918 tok/s | 55.2 min |
| **H05** | `hybrid_cayley_alu_softmax_ce` | cayley_geo | alu_glu | softmax | ce | 110.12M | **2.9160** | 18.47 | +0.0024 | +0.0403 | 742,355 tok/s | 56.3 min |
| **H06** | `hybrid_cayley_swiglu_asinh_ce` | cayley_geo | swiglu | asinh | ce | 110.12M | **2.8968** | 18.12 | **-0.0168** | +0.0211 | 533,828 tok/s | 78.3 min |
| **H07** | `hybrid_cayley_swiglu_softmax_alg_ce` | cayley_geo | swiglu | softmax | alg_ce | 110.12M | **2.8966** | 18.11 | **-0.0170** | +0.0209 | 756,786 tok/s | 55.2 min |
| **H08** | `hybrid_rope_alu_asinh_ce` | rope | alu_glu | asinh | ce | 110.12M | **2.8968** | 18.12 | **-0.0168** | +0.0211 | 527,445 tok/s | 79.2 min |
| **H09** | `hybrid_rope_alu_softmax_alg_ce` | rope | alu_glu | softmax | alg_ce | 110.12M | **2.8959** | 18.10 | **-0.0177** | +0.0202 | 741,000 tok/s | 56.4 min |
| **H10** | `hybrid_rope_swiglu_asinh_alg_ce` | rope | swiglu | asinh | alg_ce | 110.12M | **2.8752** | 17.73 | **-0.0384** | -0.0005 | 533,756 tok/s | 78.3 min |
| **H11** | `hybrid_rope_alu_asinh_alg_ce` | rope | alu_glu | asinh | alg_ce | 110.12M | **2.8750** | 17.73 | **-0.0386** | -0.0007 | 527,642 tok/s | 79.2 min |
| **H12** | `hybrid_cayley_swiglu_asinh_alg_ce` | cayley_geo | swiglu | asinh | alg_ce | 110.12M | **2.8746** | 17.72 | **-0.0390** | -0.0011 | 533,762 tok/s | 78.3 min |
| **H13** | `hybrid_cayley_alu_softmax_alg_ce` | cayley_geo | alu_glu | softmax | alg_ce | 110.12M | **2.8978** | 18.13 | **-0.0158** | +0.0221 | 741,104 tok/s | 56.4 min |
| **H14** | `hybrid_cayley_alu_asinh_ce` | cayley_geo | alu_glu | asinh | ce | 110.12M | **2.8968** | 18.12 | **-0.0168** | +0.0211 | 527,475 tok/s | 79.2 min |
| **BASE** | `algebraic_cosine` | Cayley | ALU-GLU | Asinh | Alg-CE | 110.12M | **2.8757** | 17.74 | **-0.0379** | 0.0000 | ~530k tok/s | ~78 min |

---

### 2. Standalone Pure-ALU Cubic Hermite Schedule vs Cosine

Evaluated on an identical 2.5B FineWeb-Edu token budget (125M parameter scale, TPU v4-32). Table 1 reported single-seed values (Seed 42) for exact factorial comparison; below, I compare the Pure Algebraic Cubic schedule against both the Seed 42 baseline and the 4-seed Cosine baseline mean:

| Architecture | Schedule | Schedule Math | Eval NLL | Eval PPL | vs Cosine Baseline (Seed 42) | vs Cosine Mean (4 Seeds) |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| **Algebraic + Cubic** | **Pure Algebraic Cubic** | **$S(u) = (1 - u)^2(1 + 2u)$** | **`2.8614`** | **`17.49`** | **`-0.0143`** (vs 2.8757) | **`-0.0147`** (vs 2.8761) |
| **Algebraic + Cosine** | Cosine | $\frac{1}{2}(1 + \cos(\pi u))$ | `2.8757` (s42) / `2.8761` (mean) | `17.74` | *baseline* | *baseline* |
| | | | | | | |
| **Standard + Cubic** | **Pure Algebraic Cubic** | **$S(u) = (1 - u)^2(1 + 2u)$** | **`2.9142`** | **`18.43`** | `+0.0006` (vs 2.9136) | **`-0.0033`** (vs 2.9175) |
| **Standard + Cosine** | Cosine | $\frac{1}{2}(1 + \cos(\pi u))$ | `2.9136` (s42) / `2.9175` (mean) | `18.42` / `18.49` | *baseline* | *baseline* |

> **Key Takeaway**: Pure-ALU Cubic Hermite decay matches or outperforms transcendental Cosine decay on both Standard and Algebraic Transformer architectures, demonstrating that learning rate schedules can also operate without transcendental functions.

---

### 3. Standard Softmax Controls: Learned Background Sink × QK-Norm (`standard_sink`)

Because the algebraic asinh attention mechanism combines the birational $\rho(s/8)^{16}$ kernel with QK-norm (`q_gain`, `k_gain`) and a learned per-head background sink logit $b \in \mathbb{R}$, I evaluate a complete $2 \times 2$ sub-ablation on standard FlashAttention softmax over `{sink: none, learned}` $\times$ `{qk_norm: False, True}` on the 32k factorial benchmark (125M scale, 2.5B FineWeb-Edu tokens, seed 42, cosine schedule), together with the 50k GPT-2 learned-sink control:

| Tokenizer | Architecture | Sink | QK-Norm | Params | Eval NLL | Eval PPL | Δ vs Standard | Zero-Shot Macro | Throughput | Train Time |
|:---|:---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **32k LLaMA** | Standard (baseline) | none | False | 110,120,448 | 2.9136 | 18.42 | *baseline* | — | 757,512 tok/s (dense) | 55.2 min |
| **32k LLaMA** | **Standard + Sink** | learned | False | 110,120,592 | 2.9157 | 18.46 | +0.0021 | 38.71% | 1,681,675 tok/s | 24.9 min |
| **32k LLaMA** | **Standard + QK-Norm** | none | True | 110,121,984 | 2.9033 | 18.23 | -0.0103 | — | 1,519,045 tok/s | 27.6 min |
| **32k LLaMA** | **Standard + Sink + QK-Norm** | learned | True | 110,122,128 | 2.9017 | 18.20 | -0.0119 | — | 1,530,000 tok/s | 27.4 min |
| **32k LLaMA** | H03 (Asinh Attention only) | learned | True | 110,122,128 | **2.8974** | 18.13 | **-0.0162** | — | 533,830 tok/s | 78.3 min |
| **32k LLaMA** | Algebraic (full model) | learned | True | 110,122,128 | **2.8757** | 17.74 | **-0.0379** | — | ~530k tok/s | ~78 min |
| **50k GPT-2** | Standard (no sink, s42) | none | False | 123,552,000 | 3.2028 | 24.60 | *baseline* | 39.35% | ~1.57M tok/s | 26.8 min |
| **50k GPT-2** | **Standard + Sink** | learned | False | 123,552,144 | 3.2017 | 24.57 | -0.0011 | 38.93% | 1,588,590 tok/s | 26.5 min |
| **50k GPT-2** | Algebraic (s42) | learned | True | 123,553,680 | **3.1630** | 23.64 | **-0.0398** | 38.94% | ~1.46M tok/s | 28.9 min |

This $2 \times 2$ decomposition cleanly separates the mechanisms inside `H03` (`-0.0162` NLL vs baseline):
- Adding the learned background sink alone is loss-neutral (`+0.0021` NLL on 32k; `-0.0011` NLL on 50k).
- Adding QK-norm stabilizes attention logit scale and contributes `-0.0103` NLL in isolation (`-0.0119` NLL when combined with the learned sink).
- Even at exact mechanism and parameter parity (`110,122,128` params with both QK-norm and learned sink), swapping exponential softmax for the algebraic $\rho(s/8)^{16}$ attention kernel improves validation NLL by a further **`-0.0043` nats** (`2.8974` vs `2.9017`), while the full algebraic architecture leads `Standard + Sink + QK-Norm` by **`-0.0260` nats** (`2.8757` vs `2.9017`).

Full results and summaries are archived in [`results/standard_sink/README.md`](results/standard_sink/README.md), [`results/standard_sink/qknorm_README.md`](results/standard_sink/qknorm_README.md), [`results/standard_sink/summary.json`](results/standard_sink/summary.json), and [`results/standard_sink/qknorm_summary.json`](results/standard_sink/qknorm_summary.json).

---

### 4. Empirical Factorial Attribution and Variance Analysis

The 16-model factorial ablation reveals three primary empirical findings:

#### A. Individual Component Attribution: Asinh Attention and Alg-CE Loss
1. **Asinh Attention (`H03`: -0.0162 NLL / -0.29 PPL)**:
   - Introducing bounded algebraic power attention $\rho(s/8)^{16}$ with QK-norm and a learned sink accounts for **42.6% of the total architectural advantage** in isolation.
   - Within that `-0.0162` reduction, the $2 \times 2$ softmax control in Section 3 attributes `-0.0103` to QK-norm (`-0.0119` with the learned sink) and `-0.0043` directly to replacing the exponential kernel with $\rho(s/8)^{16}$.
2. **Alg-CE Output Head Alone (`H04`: -0.0123 NLL / -0.22 PPL)**:
   - Introducing the algebraic likelihood head $\rho(z/2)^8$ accounts for **32.5% of the total architectural advantage** in isolation.
   - The exact algebraic gradient of Alg-CE acts as an intrinsic regularizer that suppresses logit norm divergence ($\|z\| \to \infty$).

#### B. Synergistic Interaction Between Attention and Likelihood
- In isolation, the linear sum of Asinh (-0.0162) and Alg-CE (-0.0123) is -0.0285 NLL.
- When combined in **`H10` (`hybrid_rope_swiglu_asinh_alg_ce`)**, the observed reduction reaches **`-0.0384 NLL`** (PPL **17.73**).
- This reflects a **super-additive synergy of -0.0099 nats** (~ -0.010 NLL): eliminating transcendental functions at both the internal attention mechanism and the final output likelihood prevents gradient scale mismatch and stabilizes optimizer second-moment tracking throughout pretraining.

#### C. Role of Cayley Geometry and ALU-GLU
- **Cayley Rotations**: While showing modest impact in isolation alongside standard Softmax, Cayley geometric rotations achieve the lowest validation NLL among all 16 evaluated configurations in **`H12` (`hybrid_cayley_swiglu_asinh_alg_ce`)** at **`2.8746 NLL`** (PPL **17.72**).
- **ALU-GLU**: Operates as a stable, non-saturating algebraic FFN that combines effectively with Asinh attention and Alg-CE to preserve gradient variance without numerical saturation.

---

### 5. Mathematical Non-Transcendental Verification

Every primitive across the full Algebraic Transformer forward, backward, and optimization pipeline is computable using strictly addition, subtraction, multiplication, division, and reciprocal square roots (`lax.rsqrt`):
- **Attention**: $\rho(s/c)^n$ where $\rho(x) = x + \sqrt{1 + x^2} = \exp(\mathrm{asinh}\, x)$ evaluated via rational algebra.
- **FFN**: $\mathrm{ALU}(x) = \frac{x}{2}\left(1 + \frac{\beta x}{\sqrt{1 + \beta^2 x^2}}\right)$ matching the hyperbolic tangent $\tanh$ on the Beltrami-Klein disk.
- **Head**: Algebraic gradient of rational likelihood $\rho(z/2)^8$.
- **Position**: Geometric Cayley transform $R = (I - A)(I + A)^{-1}$ operating rationally on $SO(d)$.
- **Schedule**: Cubic Hermite smoothstep $S(u) = (1 - u)^2(1 + 2u)$.

---

### 6. Repository Structure & Main Repository Link
- For 350M and 1B scaling laws, zero-shot benchmarks, needle recall evaluations, and publication manuscript, see the main repository at [`algebraic-transformer`](https://github.com/tasmaikeni13/algebraic-transformer).
- `src/algebraic/`: Core algebraic model definitions, primitives, and training loops.
- `hybrid/`: Complete registry, configs, and metadata for all 14 hybrid presets (`H01`–`H14`).
- `cubic/`: Standalone pure-ALU Hermite polynomial schedule package and tests.
- `standard_sink/`: Standard Transformer controls with learned per-head background sink and QK-Norm (`standard_sink`, `standard_qknorm`, `standard_sink_qknorm`), Pallas FlashAttention kernels, and dual-slice training/evaluation scripts.
- `results/hybrids/`: Full JSON reports (`hybrid_comparison.json`) and summary README.
- `results/standard_sink/`: Complete 50k and 32k `standard_sink` + QK-Norm training telemetry, zero-shot/recall benchmarks, `summary.json`, and `qknorm_summary.json`.
- `tests/`: Pytest suite verifying mathematical invariants, primitive audits, and XLA compilation.

---

### 7. Acknowledgments
Special thanks to Google's TPU Research Cloud (TRC) team for generously providing and extending Cloud TPU v4-32 and v4-64 compute access, which made training and evaluating all 14 hybrid architectures, schedule benchmarks, and sink controls possible.
