# Standard Softmax 2x2 Sub-Ablation: Learned Sink x QK-Norm (32k LLaMA, 125M, 2.5B Tokens, Seed 42)

| Architecture | Sink | QK-Norm | Params | Eval NLL | Eval PPL | Delta vs Standard | Throughput | Train Time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Standard (no sink) | none | False | 110,120,448 | 2.9136 | 18.42 | baseline | 757,512 tok/s (dense) | 55.2 min |
| Standard + Sink | learned | False | 110,120,592 | 2.9157 | 18.46 | +0.0021 | 1,681,675 tok/s | 24.9 min |
| **Standard + QK-Norm** | none | True | 110,121,984 | 2.9033 | 18.23 | -0.0103 | 1,519,045 tok/s | 27.6 min |
| **Standard + Sink + QK-Norm** | learned | True | 110,122,128 | 2.9017 | 18.20 | -0.0119 | 1,530,000 tok/s | 27.4 min |
| H03 (Asinh Attention only) | learned | True | 110,122,128 | 2.8974 | 18.13 | -0.0162 | 533,830 tok/s | 78.3 min |
| Algebraic | learned | True | 110,122,128 | 2.8757 | 17.74 | -0.0379 | ~530k tok/s | ~78 min |
