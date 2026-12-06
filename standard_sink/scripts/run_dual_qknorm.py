#!/usr/bin/env python3
"""Dual-slice training & summary for 32k 125M QK-Norm controls across v4-64 (32 chips):

  Half A (16 chips: w1, w5, w3, w4) -> standard_qknorm_32k_s42 (no sink, QK-Norm, 110,121,984 params)
  Half B (16 chips: w6, w7, w2, w0) -> standard_sink_qknorm_32k_s42 (learned sink + QK-Norm, 110,122,128 params)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from standard_sink.benchmarking import write_json
from standard_sink.scripts.run_dual_pipeline import (
    ALL_HOSTS,
    HALF_A,
    HALF_B,
    PY,
    fetch_remote_status,
    ist_now,
    run_stream,
)


def make_train_args(preset: str, data_dir: Path, seed: int, tokens: int, lr: float):
    return [
        "--preset", preset,
        "--size", "125m",
        "--seq-len", "2048",
        "--batch", "512",
        "--micro", "4",
        "--tokens", str(tokens),
        "--lr", str(lr),
        "--wd", "0.1",
        "--warmup", "0.02",
        "--min-lr-ratio", "0.1",
        "--b2", "0.95",
        "--schedule", "cosine",
        "--seed", str(seed),
        "--train", str(data_dir / "fineweb_train_2_5B.npy"),
        "--valid", str(data_dir / "fineweb_valid.npy"),
        "--eval-tokens", "8000000",
        "--eval-batch", "4",
        "--eval-every", "250",
        "--ckpt-every", "500",
        "--keep-ckpts", "1",
        "--log-every", "25",
        "--resume",
        "--save-params",
        "--set", "vocab_size=32768",
        "--set", "attn_impl=flash",
        "--set", "head_impl=fused",
    ]


def _arr_stats(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "shape": list(arr.shape),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def load_arm_summary(label: str, run_dir: Path) -> dict:
    res = json.loads((run_dir / "result.json").read_text())
    param_stats = {}
    params_path = run_dir / "params.npz"
    if params_path.is_file():
        with np.load(params_path) as z:
            for key in ("['layers']['q_gain']", "['layers']['k_gain']", "['layers']['sink']"):
                if key in z:
                    short = key.split("['")[-1].rstrip("']")
                    param_stats[short] = _arr_stats(z[key])
    return {
        "label": label,
        "preset": res["config"],
        "vocab_size": res["config"]["vocab_size"],
        "n_params": res["n_params"],
        "final_eval_nll": res["final_eval_nll"],
        "final_eval_ppl": res["final_eval_ppl"],
        "final_train_loss": res["final_train_loss"],
        "train_seconds": res["train_seconds"],
        "mean_tok_per_s": res["mean_tok_per_s"],
        "eval_nll_by_log2_position": res.get("eval_nll_by_log2_position"),
        "param_stats": param_stats,
    }


def write_qknorm_summary(runs_dir: Path, results_dir: Path, name_qkn: str, name_sink_qkn: str, seed: int, tokens: int):
    arm_qkn = load_arm_summary(name_qkn, runs_dir / name_qkn)
    arm_sink_qkn = load_arm_summary(name_sink_qkn, runs_dir / name_sink_qkn)
    baselines = {
        "standard_no_sink": {"n_params": 110120448, "final_eval_nll": 2.9136062723691345, "final_eval_ppl": 18.4231176930173},
        "standard_sink": {"n_params": 110120592, "final_eval_nll": 2.9157190557386055, "final_eval_ppl": 18.462082897716574},
        "h03_asinh_only": {"n_params": 110122128, "final_eval_nll": 2.897439260951808, "final_eval_ppl": 18.127665662327264},
        "algebraic_cosine": {"n_params": 110122128, "final_eval_nll": 2.8756507381063994, "final_eval_ppl": 17.73696248420856},
    }
    summary = {
        "scale": "125m",
        "tokenizer": "llama32k",
        "tokens": tokens,
        "seed": seed,
        "arms": {
            "standard_qknorm": arm_qkn,
            "standard_sink_qknorm": arm_sink_qkn,
        },
        "baselines_32k_s42": baselines,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "qknorm_summary.json", summary)

    base_nll = baselines["standard_no_sink"]["final_eval_nll"]
    lines = [
        "# Standard Softmax 2x2 Sub-Ablation: Learned Sink x QK-Norm (32k LLaMA, 125M, 2.5B Tokens, Seed 42)",
        "",
        "| Architecture | Sink | QK-Norm | Params | Eval NLL | Eval PPL | Delta vs Standard | Throughput | Train Time |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Standard (no sink) | none | False | 110,120,448 | {base_nll:.4f} | 18.42 | baseline | 757,512 tok/s (dense) | 55.2 min |",
        f"| Standard + Sink | learned | False | 110,120,592 | 2.9157 | 18.46 | {2.9157190557386055 - base_nll:+.4f} | 1,681,675 tok/s | 24.9 min |",
        f"| **Standard + QK-Norm** | none | True | {arm_qkn['n_params']:,} | {arm_qkn['final_eval_nll']:.4f} | {arm_qkn['final_eval_ppl']:.2f} | {arm_qkn['final_eval_nll'] - base_nll:+.4f} | {arm_qkn['mean_tok_per_s']:,.0f} tok/s | {arm_qkn['train_seconds']/60:.1f} min |",
        f"| **Standard + Sink + QK-Norm** | learned | True | {arm_sink_qkn['n_params']:,} | {arm_sink_qkn['final_eval_nll']:.4f} | {arm_sink_qkn['final_eval_ppl']:.2f} | {arm_sink_qkn['final_eval_nll'] - base_nll:+.4f} | {arm_sink_qkn['mean_tok_per_s']:,.0f} tok/s | {arm_sink_qkn['train_seconds']/60:.1f} min |",
        f"| H03 (Asinh Attention only) | learned | True | 110,122,128 | 2.8974 | 18.13 | {2.897439260951808 - base_nll:+.4f} | 533,830 tok/s | 78.3 min |",
        f"| Algebraic | learned | True | 110,122,128 | 2.8757 | 17.74 | -0.0379 | ~530k tok/s | ~78 min |",
    ]
    (results_dir / "qknorm_README.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokens", type=int, default=2_500_000_000)
    p.add_argument("--lr", type=float, default=0.0015)
    a = p.parse_args()

    group = "standard_qknorm_125m"
    runs_dir = REPO_ROOT / "runs" / group
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir = REPO_ROOT / "results/standard_sink"
    status_file = runs_dir / "status.json"

    data_32k = Path.home() / "data/fw25_llama32k"
    if not (data_32k / "fineweb_metadata.json").is_file():
        raise FileNotFoundError(f"Missing 32k dataset metadata at {data_32k / 'fineweb_metadata.json'}")

    name_qkn = f"standard_qknorm_32k_s{a.seed}"
    name_sink_qkn = f"standard_sink_qknorm_32k_s{a.seed}"
    jqkn_path = runs_dir / "jobs_qknorm.json"
    jsqkn_path = runs_dir / "jobs_sink_qknorm.json"
    write_json(jqkn_path, [{"name": name_qkn, "args": make_train_args("standard_qknorm", data_32k, a.seed, a.tokens, a.lr)}])
    write_json(jsqkn_path, [{"name": name_sink_qkn, "args": make_train_args("standard_sink_qknorm", data_32k, a.seed, a.tokens, a.lr)}])

    print(f"[{ist_now()}] Syncing standard_sink across all 8 workers...", flush=True)
    subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/setup_workers.sh"), *ALL_HOSTS],
                   cwd=REPO_ROOT, check=True)

    status = {
        "started_at_ist": ist_now(),
        "phase": "training",
        "half_a_qknorm": {"hosts": list(HALF_A), "job": name_qkn, "state": "starting"},
        "half_b_sink_qknorm": {"hosts": list(HALF_B), "job": name_sink_qkn, "state": "starting"},
    }
    write_json(status_file, status)

    stop_mon = threading.Event()

    def monitor_loop():
        while not stop_mon.is_set():
            s_a = fetch_remote_status(HALF_A[0], runs_dir / name_qkn, False)
            s_b = fetch_remote_status(HALF_B[0], runs_dir / name_sink_qkn, False)
            if s_a:
                status["half_a_qknorm"]["latest"] = s_a
                status["half_a_qknorm"]["state"] = "done" if s_a.get("final") else "running"
            if s_b:
                status["half_b_sink_qknorm"]["latest"] = s_b
                status["half_b_sink_qknorm"]["state"] = "done" if s_b.get("final") else "running"
            status["updated_at_ist"] = ist_now()
            write_json(status_file, status)
            stop_mon.wait(15.0)

    print(f"[{ist_now()}] Launching BOTH 32k QK-Norm controls across all 32 chips...", flush=True)
    print(f"  Half A (16 chips: {HALF_A}): {name_qkn}", flush=True)
    print(f"  Half B (16 chips: {HALF_B}): {name_sink_qkn}", flush=True)

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(
                run_stream,
                [PY, "-u", str(REPO_ROOT / "standard_sink/scripts/run_slice.py"),
                 str(jqkn_path), "--group", group, "--hosts", ",".join(HALF_A),
                 "--tpu-port", "8476", "--coord-port", "12345", "--no-sync", "--skip-done"],
                "qknorm", runs_dir / "train_qknorm.log",
            )
            fb = pool.submit(
                run_stream,
                [PY, "-u", str(REPO_ROOT / "standard_sink/scripts/run_slice.py"),
                 str(jsqkn_path), "--group", group, "--hosts", ",".join(HALF_B),
                 "--tpu-port", "8476", "--coord-port", "12346", "--no-sync", "--skip-done"],
                "sink_qknorm", runs_dir / "train_sink_qknorm.log",
            )
            fa.result()
            fb.result()
    finally:
        stop_mon.set()
        mon.join(timeout=5)

    summary = write_qknorm_summary(runs_dir, results_dir, name_qkn, name_sink_qkn, a.seed, a.tokens)
    status["phase"] = "completed"
    status["half_a_qknorm"]["state"] = "completed"
    status["half_b_sink_qknorm"]["state"] = "completed"
    status["completed_at_ist"] = ist_now()
    status["updated_at_ist"] = ist_now()
    write_json(status_file, status)
    print(f"\n[{ist_now()}] QK-NORM CONTROLS COMPLETED:", json.dumps(summary["arms"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
