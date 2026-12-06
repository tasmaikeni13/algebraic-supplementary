#!/usr/bin/env python3
"""Summarize standard_sink (50k & 32k) training, zero-shot, and recall results vs baselines."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from standard_sink.benchmarking import PUBLIC_TASKS, load_jsonl, write_json


def summarize_recall_predictions(pred_path: Path):
    rows = load_jsonl(pred_path)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["condition"])].append(row)
    summary = {}
    for (task, condition), items in sorted(groups.items()):
        summary.setdefault(task, {})[condition] = {
            "exact_match": statistics.mean(r["exact_match"] for r in items),
            "recognition_accuracy": statistics.mean(r["recognition_correct"] for r in items),
            "needle_recall": sum(r["needle_hits"] for r in items) / max(1, sum(r["needles"] for r in items)),
            "count": len(items),
        }
    return summary


def load_arm_summary(label: str, run_dir: Path, results_dir: Path):
    res = json.loads((run_dir / "result.json").read_text())
    zs = json.loads((results_dir / f"{label}_zero_shot.json").read_text())
    rc = json.loads((results_dir / f"{label}_recall.json").read_text())
    rc_pred = (results_dir / f"{label}_recall.predictions.jsonl")
    return {
        "label": label,
        "tokenizer": zs["tokenizer"],
        "vocab_size": res["config"]["vocab_size"],
        "n_params": res["n_params"],
        "final_eval_nll": res["final_eval_nll"],
        "final_eval_ppl": res["final_eval_ppl"],
        "final_train_loss": res["final_train_loss"],
        "train_seconds": res["train_seconds"],
        "mean_tok_per_s": res["mean_tok_per_s"],
        "eval_nll_by_log2_position": res.get("eval_nll_by_log2_position"),
        "zero_shot": {t: zs["results"][t]["accuracy"] for t in PUBLIC_TASKS},
        "zero_shot_macro_avg": statistics.mean(zs["results"][t]["accuracy"] for t in PUBLIC_TASKS),
        "recall": summarize_recall_predictions(rc_pred),
        "recall_seconds": rc["seconds"],
        "zero_shot_seconds": zs["seconds"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs/standard_sink_125m")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results/standard_sink")
    a = p.parse_args()

    a.results_dir.mkdir(parents=True, exist_ok=True)
    arm_50k = load_arm_summary("standard_sink_50k_s42", a.runs_dir / "standard_sink_50k_s42", a.results_dir)
    arm_32k = load_arm_summary("standard_sink_32k_s42", a.runs_dir / "standard_sink_32k_s42", a.results_dir)

    summary = {
        "scale": "125m",
        "tokens": 2_500_000_000,
        "seed": 42,
        "arms": {
            "50k_gpt2": arm_50k,
            "32k_llama32k": arm_32k,
        },
        "baselines": {
            "50k_standard_s42_no_sink": {"final_eval_nll": 3.202780012224541, "final_eval_ppl": 24.6008258183021},
            "50k_algebraic_s42": {"final_eval_nll": 3.162987404182309, "final_eval_ppl": 23.6413},
            "32k_standard_s42_no_sink": {"final_eval_nll": 2.9136062723691345, "final_eval_ppl": 18.4231176930173},
            "32k_algebraic_s42": {"final_eval_nll": 2.8756507381063994, "final_eval_ppl": 17.73696248420856},
        },
    }
    write_json(a.results_dir / "summary.json", summary)

    lines = [
        "# Standard Transformer + Learned Sink (125M, 2.5B Tokens, Seed 42)",
        "",
        "## Language Modeling & Telemetry",
        "",
        "| Tokenizer | Model | Params | Eval NLL | Eval PPL | Throughput | Train Time |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| 50k GPT-2 | Standard + Learned Sink | {arm_50k['n_params']:,} | {arm_50k['final_eval_nll']:.4f} | {arm_50k['final_eval_ppl']:.2f} | {arm_50k['mean_tok_per_s']:,.0f} tok/s | {arm_50k['train_seconds']/60:.1f} min |",
        f"| 50k GPT-2 | Standard (no sink baseline, seed 42) | 123,552,000 | 3.2028 | 24.60 | 1,570,883 tok/s | 26.8 min |",
        f"| 32k LLaMA | Standard + Learned Sink | {arm_32k['n_params']:,} | {arm_32k['final_eval_nll']:.4f} | {arm_32k['final_eval_ppl']:.2f} | {arm_32k['mean_tok_per_s']:,.0f} tok/s | {arm_32k['train_seconds']/60:.1f} min |",
        f"| 32k LLaMA | Standard (no sink baseline, seed 42) | 110,120,448 | 2.9136 | 18.42 | 757,512 tok/s (dense) | 55.2 min |",
        "",
        "## Public Zero-Shot Benchmarks (Accuracy %)",
        "",
        "| Task | Standard+Sink (50k) | Standard+Sink (32k) |",
        "|---|---:|---:|",
    ]
    for task in PUBLIC_TASKS:
        lines.append(f"| {task} | {100*arm_50k['zero_shot'][task]:.2f}% | {100*arm_32k['zero_shot'][task]:.2f}% |")
    lines.append(f"| **Macro Average** | **{100*arm_50k['zero_shot_macro_avg']:.2f}%** | **{100*arm_32k['zero_shot_macro_avg']:.2f}%** |")
    lines += [
        "",
        "## Recall Benchmarks (Exact Retrieval / Recognition %)",
        "",
        "| Task | Condition | Standard+Sink (50k) Exact | Standard+Sink (32k) Exact | Standard+Sink (50k) Recog | Standard+Sink (32k) Recog |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task in ("needle_passkey", "associative_recall", "multi_needle", "latest_value"):
        for cond in ("present", "absent", "short"):
            c50 = arm_50k["recall"][task][cond]
            c32 = arm_32k["recall"][task][cond]
            lines.append(
                f"| {task} | {cond} | {100*c50['exact_match']:.2f}% | {100*c32['exact_match']:.2f}% | "
                f"{100*c50['recognition_accuracy']:.2f}% | {100*c32['recognition_accuracy']:.2f}% |"
            )
    (a.results_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Summary written to {a.results_dir / 'summary.json'} and {a.results_dir / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
