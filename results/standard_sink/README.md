# Standard Transformer + Learned Sink (125M, 2.5B Tokens, Seed 42)

## Language Modeling & Telemetry

| Tokenizer | Model | Params | Eval NLL | Eval PPL | Throughput | Train Time |
|---|---|---:|---:|---:|---:|---:|
| 50k GPT-2 | Standard + Learned Sink | 123,552,144 | 3.2017 | 24.57 | 1,588,590 tok/s | 26.5 min |
| 50k GPT-2 | Standard (no sink baseline, seed 42) | 123,552,000 | 3.2028 | 24.60 | 1,570,883 tok/s | 26.8 min |
| 32k LLaMA | Standard + Learned Sink | 110,120,592 | 2.9157 | 18.46 | 1,681,675 tok/s | 24.9 min |
| 32k LLaMA | Standard (no sink baseline, seed 42) | 110,120,448 | 2.9136 | 18.42 | 757,512 tok/s (dense) | 55.2 min |

## Public Zero-Shot Benchmarks (Accuracy %)

| Task | Standard+Sink (50k) | Standard+Sink (32k) |
|---|---:|---:|
| arc_easy | 43.06% | 38.34% |
| arc_challenge | 23.63% | 24.06% |
| hellaswag | 28.25% | 28.16% |
| piqa | 61.43% | 60.39% |
| openbookqa | 26.20% | 27.80% |
| winogrande | 51.93% | 51.70% |
| boolq | 58.41% | 61.90% |
| lambada | 18.51% | 17.31% |
| **Macro Average** | **38.93%** | **38.71%** |

## Recall Benchmarks (Exact Retrieval / Recognition %)

| Task | Condition | Standard+Sink (50k) Exact | Standard+Sink (32k) Exact | Standard+Sink (50k) Recog | Standard+Sink (32k) Recog |
|---|---|---:|---:|---:|---:|
| needle_passkey | present | 1.09% | 4.06% | 91.72% | 99.69% |
| needle_passkey | absent | 0.00% | 0.00% | 20.31% | 25.94% |
| needle_passkey | short | 18.75% | 34.38% | 100.00% | 100.00% |
| associative_recall | present | 5.78% | 4.22% | 82.81% | 95.16% |
| associative_recall | absent | 0.00% | 0.00% | 17.81% | 21.88% |
| associative_recall | short | 6.25% | 40.62% | 100.00% | 100.00% |
| multi_needle | present | 0.00% | 0.00% | 98.44% | 100.00% |
| multi_needle | absent | 0.00% | 0.00% | 17.81% | 29.84% |
| multi_needle | short | 0.00% | 0.00% | 100.00% | 100.00% |
| latest_value | present | 7.50% | 1.41% | 50.16% | 56.25% |
| latest_value | absent | 0.00% | 0.00% | 29.69% | 21.41% |
| latest_value | short | 6.25% | 0.00% | 59.38% | 84.38% |
