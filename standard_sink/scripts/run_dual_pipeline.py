#!/usr/bin/env python3
"""Autonomous dual-slice pipeline: train 50k & 32k standard_sink 125M simultaneously on v4-64,
then run full zero-shot and recall benchmarks on both models and summarize results.

Half A (16 chips): w1, w5, w3, w4 -> 50k GPT-2 tokenizer (vocab_size=50257)
Half B (16 chips): w6, w7, w2, w0 -> 32k LLaMA tokenizer (vocab_size=32768)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from standard_sink.benchmarking import write_json

HALF_A = ("w1", "w5", "w3", "w4")
HALF_B = ("w6", "w7", "w2", "w0")
ALL_HOSTS = ("w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7")
IST = timezone(timedelta(hours=5, minutes=30))
PY = str(Path.home() / "venv/bin/python")
STATUS_FILE = REPO_ROOT / "standard_sink/status.json"


def ist_now() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def run_stream(cmd, label: str, log_path: Path | None = None):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=REPO_ROOT)
    fh = open(log_path, "a") if log_path else None
    try:
        for line in proc.stdout:
            out = f"[{label}] {line}"
            sys.stdout.write(out)
            sys.stdout.flush()
            if fh:
                fh.write(out)
                fh.flush()
    finally:
        proc.wait()
        if fh:
            fh.close()
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed with code {proc.returncode}")


def fetch_remote_status(host: str, run_dir: Path, is_local: bool):
    log_path = run_dir / "log.jsonl"
    try:
        if is_local:
            if not log_path.is_file():
                return None
            lines = log_path.read_text().splitlines()
            return json.loads(lines[-1]) if lines else None
        out = subprocess.check_output(
            ["ssh", host, f"tail -n 1 {shlex.quote(str(log_path))} 2>/dev/null || true"],
            text=True, timeout=10,
        ).strip()
        return json.loads(out) if out else None
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokens", type=int, default=2_500_000_000)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--skip-train", action="store_true")
    a = p.parse_args()

    group = "standard_sink_125m"
    runs_dir = REPO_ROOT / "runs" / group
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir = REPO_ROOT / "results/standard_sink"
    results_dir.mkdir(parents=True, exist_ok=True)

    data_50k = Path.home() / "data/fw25_gpt2"
    data_32k = Path.home() / "data/fw25_llama32k"
    eval_dir = Path.home() / "data/evals"
    recall_50k = Path.home() / "data/recall_gpt2"
    recall_32k = Path.home() / "data/recall_llama32k"

    for d, fn in ((data_50k, "fineweb_metadata.json"), (data_32k, "fineweb_metadata.json"),
                  (eval_dir, "metadata.json"), (recall_50k, "metadata.json"), (recall_32k, "metadata.json")):
        if not (d / fn).is_file():
            raise FileNotFoundError(f"Missing prepared dataset file: {d / fn}")

    name_50k = f"standard_sink_50k_s{a.seed}"
    name_32k = f"standard_sink_32k_s{a.seed}"

    def make_args(vocab_size, data_dir):
        return [
            "--preset", "standard_sink",
            "--size", "125m",
            "--seq-len", "2048",
            "--batch", "512",
            "--micro", "4",
            "--tokens", str(a.tokens),
            "--lr", str(a.lr),
            "--wd", "0.1",
            "--warmup", "0.02",
            "--min-lr-ratio", "0.1",
            "--b2", "0.95",
            "--schedule", "cosine",
            "--seed", str(a.seed),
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
            "--set", f"vocab_size={vocab_size}",
            "--set", "attn_impl=flash",
            "--set", "head_impl=fused",
        ]

    j50_path = runs_dir / "jobs_50k.json"
    j32_path = runs_dir / "jobs_32k.json"
    write_json(j50_path, [{"name": name_50k, "args": make_args(50257, data_50k)}])
    write_json(j32_path, [{"name": name_32k, "args": make_args(32768, data_32k)}])

    # Sync standard_sink across all 8 workers before launching
    print(f"[{ist_now()}] Syncing standard_sink across all 8 workers...", flush=True)
    subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/setup_workers.sh"), *ALL_HOSTS],
                   cwd=REPO_ROOT, check=True)

    status = {
        "started_at_ist": ist_now(),
        "phase": "training" if not a.skip_train else "evaluating",
        "half_a_50k": {"hosts": list(HALF_A), "job": name_50k, "state": "starting"},
        "half_b_32k": {"hosts": list(HALF_B), "job": name_32k, "state": "starting"},
    }
    write_json(STATUS_FILE, status)

    stop_mon = threading.Event()

    def monitor_loop():
        while not stop_mon.is_set():
            s50 = fetch_remote_status(HALF_A[0], runs_dir / name_50k, False)
            s32 = fetch_remote_status(HALF_B[0], runs_dir / name_32k, False)
            if s50:
                status["half_a_50k"]["latest"] = s50
                status["half_a_50k"]["state"] = "done" if s50.get("final") else "running"
            if s32:
                status["half_b_32k"]["latest"] = s32
                status["half_b_32k"]["state"] = "done" if s32.get("final") else "running"
            status["updated_at_ist"] = ist_now()
            write_json(STATUS_FILE, status)
            stop_mon.wait(15.0)

    if not a.skip_train:
        print(f"[{ist_now()}] Launching BOTH 125M standard_sink runs simultaneously across all 32 chips...", flush=True)
        print(f"  Half A (16 chips: {HALF_A}): {name_50k} (50k GPT-2)", flush=True)
        print(f"  Half B (16 chips: {HALF_B}): {name_32k} (32k LLaMA)", flush=True)

        mon = threading.Thread(target=monitor_loop, daemon=True)
        mon.start()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f50 = pool.submit(
                    run_stream,
                    [PY, "-u", str(REPO_ROOT / "standard_sink/scripts/run_slice.py"),
                     str(j50_path), "--group", group, "--hosts", ",".join(HALF_A),
                     "--tpu-port", "8476", "--coord-port", "12345", "--no-sync", "--skip-done"],
                    "50k", runs_dir / "train_50k.log",
                )
                f32 = pool.submit(
                    run_stream,
                    [PY, "-u", str(REPO_ROOT / "standard_sink/scripts/run_slice.py"),
                     str(j32_path), "--group", group, "--hosts", ",".join(HALF_B),
                     "--tpu-port", "8476", "--coord-port", "12346", "--no-sync", "--skip-done"],
                    "32k", runs_dir / "train_32k.log",
                )
                f50.result()
                f32.result()
        finally:
            stop_mon.set()
            mon.join(timeout=5)

    # Update status for evaluation phase
    status["phase"] = "evaluating"
    status["half_a_50k"]["state"] = "evaluating"
    status["half_b_32k"]["state"] = "evaluating"
    status["updated_at_ist"] = ist_now()
    write_json(STATUS_FILE, status)

    print(f"\n[{ist_now()}] Both trainings complete! Launching zero-shot & recall benchmarks on w1 (50k) and w0 (32k) simultaneously...", flush=True)

    # Sync ~50MB benchmark datasets (evals + recall_gpt2) to w1 for isolated parallel eval
    subprocess.run(["ssh", "w1", "mkdir -p ~/data/evals ~/data/recall_gpt2"], check=True)
    subprocess.run(["rsync", "-a", f"{eval_dir}/", "w1:~/data/evals/"], check=True)
    subprocess.run(["rsync", "-a", f"{recall_50k}/", "w1:~/data/recall_gpt2/"], check=True)

    def eval_50k_on_w1():
        run_dir = runs_dir / name_50k
        # Ensure w1 has run artifacts (already present from Half A, or sync if --skip-train)
        subprocess.run(["ssh", "w1", f"mkdir -p {shlex.quote(str(run_dir))} {shlex.quote(str(results_dir))}"], check=True)
        if a.skip_train:
            subprocess.run(["rsync", "-a", "--exclude", "ckpt", f"{run_dir}/", f"w1:{run_dir}/"], check=True)

        zs_out = results_dir / f"{name_50k}_zero_shot.json"
        if not zs_out.is_file():
            cmd = (
                f"cd {shlex.quote(str(REPO_ROOT))} && "
                f"bash standard_sink/scripts/tpu_python.sh 0 standard_sink/scripts/evaluate_zero_shot.py "
                f"{shlex.quote(str(run_dir))} --benchmarks ~/data/evals "
                f"--out {shlex.quote(str(zs_out))} --batch {a.eval_batch}"
            )
            run_stream(["ssh", "w1", cmd], f"{name_50k}/zs")
            subprocess.run(["rsync", "-a", f"w1:{results_dir}/{name_50k}_zero_shot*", f"{results_dir}/"], check=True)

        rc_out = results_dir / f"{name_50k}_recall.json"
        if not rc_out.is_file():
            cmd = (
                f"cd {shlex.quote(str(REPO_ROOT))} && "
                f"bash standard_sink/scripts/tpu_python.sh 0 standard_sink/scripts/evaluate_recall.py "
                f"{shlex.quote(str(run_dir))} --benchmarks ~/data/recall_gpt2 "
                f"--out {shlex.quote(str(rc_out))} --batch {a.eval_batch}"
            )
            run_stream(["ssh", "w1", cmd], f"{name_50k}/recall")
            subprocess.run(["rsync", "-a", f"w1:{results_dir}/{name_50k}_recall*", f"{results_dir}/"], check=True)

    def eval_32k_on_w0():
        run_dir = runs_dir / name_32k
        zs_out = results_dir / f"{name_32k}_zero_shot.json"
        if not zs_out.is_file():
            run_stream([
                "bash", str(REPO_ROOT / "standard_sink/scripts/tpu_python.sh"), "0",
                str(REPO_ROOT / "standard_sink/scripts/evaluate_zero_shot.py"),
                str(run_dir), "--benchmarks", str(eval_dir),
                "--out", str(zs_out), "--batch", str(a.eval_batch),
            ], f"{name_32k}/zs")

        rc_out = results_dir / f"{name_32k}_recall.json"
        if not rc_out.is_file():
            run_stream([
                "bash", str(REPO_ROOT / "standard_sink/scripts/tpu_python.sh"), "0",
                str(REPO_ROOT / "standard_sink/scripts/evaluate_recall.py"),
                str(run_dir), "--benchmarks", str(recall_32k),
                "--out", str(rc_out), "--batch", str(a.eval_batch),
            ], f"{name_32k}/recall")

    with ThreadPoolExecutor(max_workers=2) as pool:
        e50 = pool.submit(eval_50k_on_w1)
        e32 = pool.submit(eval_32k_on_w0)
        e50.result()
        e32.result()

    # Summarize final results
    run_stream([
        PY, "-u", str(REPO_ROOT / "standard_sink/scripts/summarize_eval.py"),
        "--runs-dir", str(runs_dir), "--results-dir", str(results_dir),
    ], "summarize")

    status["phase"] = "completed"
    status["half_a_50k"]["state"] = "completed"
    status["half_b_32k"]["state"] = "completed"
    status["completed_at_ist"] = ist_now()
    status["updated_at_ist"] = ist_now()
    write_json(STATUS_FILE, status)
    print(f"\n[{ist_now()}] ALL TRAINING AND BENCHMARKS COMPLETED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
