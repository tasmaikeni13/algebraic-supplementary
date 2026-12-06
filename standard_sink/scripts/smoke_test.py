#!/usr/bin/env python3
"""Smoke test standard_sink on 1 TPU chip AND simultaneously on both 16-chip halves (32 chips total)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HALF_A = ("w1", "w5", "w3", "w4")
HALF_B = ("w6", "w7", "w2", "w0")
ALL_HOSTS = ("w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7")
PY = str(Path.home() / "venv/bin/python")


def single_chip_smoke():
    import jax
    import numpy as np
    from standard_sink.benchmarking import load_model, write_json
    from standard_sink.model import count_params
    from standard_sink.train import main as train_main

    if jax.default_backend() != "tpu":
        raise RuntimeError("single_chip_smoke must run on a TPU chip via tpu_python.sh")
    jax.config.update("jax_enable_x64", False)

    results = {}
    with tempfile.TemporaryDirectory(prefix="std_sink_smoke_") as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(42)
        for vocab_size, expected_params in ((50257, 123_552_144), (32768, 110_120_592)):
            for fn in ("train.npy", "valid.npy"):
                np.save(root / f"{vocab_size}_{fn}", rng.integers(0, vocab_size, 2048 * 2 + 1, dtype=np.uint16))
            run = root / f"run_{vocab_size}"
            t0 = time.monotonic()
            rc = train_main([
                "--preset", "standard_sink", "--size", "125m",
                "--seq-len", "2048", "--steps", "2", "--batch", "1", "--micro", "1",
                "--eval-batch", "1", "--eval-tokens", "2048",
                "--seed", "42", "--lr", "0.0015", "--warmup", "1",
                "--train", str(root / f"{vocab_size}_train.npy"),
                "--valid", str(root / f"{vocab_size}_valid.npy"),
                "--log-every", "1", "--out", str(run), "--save-params",
                "--set", f"vocab_size={vocab_size}",
                "--set", "attn_impl=flash", "--set", "head_impl=fused",
            ])
            assert rc == 0
            cfg, params = load_model(run)
            n_params = count_params(params)
            assert n_params == expected_params, f"vocab={vocab_size}: got {n_params} != {expected_params}"
            sink_vals = np.asarray(params["layers"]["sink"])
            assert np.any(sink_vals != 0.0), "learned sink logits did not update after 2 AdamW steps"
            res = json.loads((run / "result.json").read_text())
            assert res["completed_steps"] == 2 and np.isfinite(res["final_eval_nll"])
            results[str(vocab_size)] = {
                "passed": True, "n_params": n_params, "eval_nll": res["final_eval_nll"],
                "sink_abs_max": float(np.max(np.abs(sink_vals))),
                "seconds": round(time.monotonic() - t0, 2),
            }
            del params
            jax.clear_caches()
    print("[single_chip_smoke] PASSED:", json.dumps(results), flush=True)
    return results


def eval_smoke():
    import jax
    from standard_sink.benchmarking import PUBLIC_TASKS, Scorer, load_model, read_dataset, write_json
    from standard_sink.recall_benchmarks import TASKS
    from standard_sink.scripts.evaluate_zero_shot import evaluate as public_evaluate
    from standard_sink.scripts.evaluate_recall import evaluate as recall_evaluate
    from standard_sink.train import main as train_main

    if jax.default_backend() != "tpu":
        raise RuntimeError("eval_smoke requires TPU")
    jax.config.update("jax_enable_x64", False)

    eval_dir = Path.home() / "data/evals"
    if not (eval_dir / "metadata.json").is_file():
        print("[eval_smoke] Skipping benchmark smoke (datasets not yet downloaded).", flush=True)
        return {"skipped": True}

    out = {}
    with tempfile.TemporaryDirectory(prefix="std_sink_eval_smoke_") as tmp:
        root = Path(tmp)
        import numpy as np
        rng = np.random.default_rng(7)
        for vocab_size, recall_dir in ((50257, Path.home() / "data/recall_gpt2"),
                                       (32768, Path.home() / "data/recall_llama32k")):
            if not (recall_dir / "metadata.json").is_file():
                continue
            for fn in ("train.npy", "valid.npy"):
                np.save(root / f"{vocab_size}_{fn}", rng.integers(0, vocab_size, 2048 * 2 + 1, dtype=np.uint16))
            run = root / f"run_{vocab_size}"
            train_main([
                "--preset", "standard_sink", "--size", "125m",
                "--seq-len", "2048", "--steps", "1", "--batch", "1", "--micro", "1",
                "--eval-batch", "1", "--eval-tokens", "2048",
                "--train", str(root / f"{vocab_size}_train.npy"),
                "--valid", str(root / f"{vocab_size}_valid.npy"),
                "--out", str(run), "--save-params",
                "--set", f"vocab_size={vocab_size}",
                "--set", "attn_impl=flash", "--set", "head_impl=fused",
                "--set", "d_model=128", "--set", "n_layers=1", "--set", "n_heads=2", "--set", "d_ff=256",
            ])
            subset = root / f"recall_sub_{vocab_size}"
            subset.mkdir(parents=True, exist_ok=True)
            meta = json.loads((recall_dir / "metadata.json").read_text())
            meta["datasets"] = {}
            for task in TASKS:
                rows, _ = read_dataset(recall_dir, task)
                examples = [next(r for r in rows if r["condition"] == c) for c in ("present", "absent", "short")]
                encoded = "".join(json.dumps(r) + "\n" for r in examples)
                (subset / f"{task}.jsonl").write_text(encoded)
                meta["datasets"][task] = {"rows": len(examples), "limited": True,
                                           "sha256": hashlib.sha256(encoded.encode()).hexdigest()}
            write_json(subset / "metadata.json", meta)

            cfg, params = load_model(run)
            scorer = Scorer(cfg, params, batch=1)
            pub, pub_preds = public_evaluate(scorer, eval_dir, list(PUBLIC_TASKS), limit=1)
            rec, rec_preds = recall_evaluate(scorer, subset, list(TASKS))
            assert set(pub["results"]) == set(PUBLIC_TASKS) and len(pub_preds) == len(PUBLIC_TASKS)
            assert set(rec["results"]) == set(TASKS) and len(rec_preds) == 3 * len(TASKS)
            out[str(vocab_size)] = {"passed": True, "public_tasks": len(pub_preds), "recall_examples": len(rec_preds)}
            del scorer, params
            jax.clear_caches()
    print("[eval_smoke] PASSED:", json.dumps(out), flush=True)
    return out


def dual_slice_smoke():
    import numpy as np
    from standard_sink.benchmarking import write_json

    group = "smoke_dual_standard_sink"
    syn_dir = REPO_ROOT / "runs" / group / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for vocab_size in (50257, 32768):
        for kind in ("train", "valid"):
            np.save(syn_dir / f"{vocab_size}_{kind}.npy", rng.integers(0, vocab_size, 1_048_576 + 1, dtype=np.uint16))

    subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/setup_workers.sh"), *ALL_HOSTS],
                   cwd=REPO_ROOT, check=True)
    local_hostname = subprocess.check_output(["hostname"], text=True).strip()
    for h in ALL_HOSTS:
        if subprocess.check_output(["ssh", h, "hostname"], text=True).strip() == local_hostname:
            continue
        subprocess.run(["ssh", h, f"mkdir -p {shlex.quote(str(syn_dir))}"], check=True)
        subprocess.run(["rsync", "-a", f"{syn_dir}/", f"{h}:{syn_dir}/"], check=True)

    job_50k = [{
        "name": "smoke_50k",
        "args": [
            "--preset", "standard_sink", "--size", "125m",
            "--seq-len", "2048", "--batch", "512", "--micro", "4", "--steps", "2",
            "--lr", "0.0015", "--wd", "0.1", "--warmup", "1", "--schedule", "cosine",
            "--seed", "42",
            "--train", str(syn_dir / "50257_train.npy"),
            "--valid", str(syn_dir / "50257_valid.npy"),
            "--eval-tokens", "65536", "--eval-batch", "4", "--log-every", "1",
            "--save-params",
            "--set", "vocab_size=50257", "--set", "attn_impl=flash", "--set", "head_impl=fused",
        ],
    }]
    job_32k = [{
        "name": "smoke_32k",
        "args": [
            "--preset", "standard_sink", "--size", "125m",
            "--seq-len", "2048", "--batch", "512", "--micro", "4", "--steps", "2",
            "--lr", "0.0015", "--wd", "0.1", "--warmup", "1", "--schedule", "cosine",
            "--seed", "42",
            "--train", str(syn_dir / "32768_train.npy"),
            "--valid", str(syn_dir / "32768_valid.npy"),
            "--eval-tokens", "65536", "--eval-batch", "4", "--log-every", "1",
            "--save-params",
            "--set", "vocab_size=32768", "--set", "attn_impl=flash", "--set", "head_impl=fused",
        ],
    }]
    j50_path = REPO_ROOT / "runs" / group / "jobs_50k.json"
    j32_path = REPO_ROOT / "runs" / group / "jobs_32k.json"
    write_json(j50_path, job_50k)
    write_json(j32_path, job_32k)

    def run_half(job_path, hosts, coord_port):
        subprocess.run([
            PY, str(REPO_ROOT / "standard_sink/scripts/run_slice.py"),
            str(job_path), "--group", group,
            "--hosts", ",".join(hosts),
            "--tpu-port", "8476", "--coord-port", str(coord_port),
            "--no-sync",
        ], cwd=REPO_ROOT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f50 = pool.submit(run_half, j50_path, HALF_A, 12345)
        f32 = pool.submit(run_half, j32_path, HALF_B, 12346)
        f50.result()
        f32.result()

    r50 = json.loads((REPO_ROOT / "runs" / group / "smoke_50k/result.json").read_text())
    r32 = json.loads((REPO_ROOT / "runs" / group / "smoke_32k/result.json").read_text())
    assert r50["devices"] == 16 and r50["processes"] == 4 and r50["n_params"] == 123_552_144
    assert r32["devices"] == 16 and r32["processes"] == 4 and r32["n_params"] == 110_120_592
    assert r50["completed_steps"] == 2 and np.isfinite(r50["final_eval_nll"])
    assert r32["completed_steps"] == 2 and np.isfinite(r32["final_eval_nll"])
    assert (REPO_ROOT / "runs" / group / "smoke_50k/params.npz").is_file()
    assert (REPO_ROOT / "runs" / group / "smoke_32k/params.npz").is_file()

    report = {
        "passed": True,
        "smoke_50k": {k: r50[k] for k in ("n_params", "devices", "processes", "accum", "final_eval_nll", "mean_tok_per_s")},
        "smoke_32k": {k: r32[k] for k in ("n_params", "devices", "processes", "accum", "final_eval_nll", "mean_tok_per_s")},
    }
    write_json(REPO_ROOT / "results/standard_sink/smoke_dual.json", report)
    print("[dual_slice_smoke] PASSED:", json.dumps(report, indent=2), flush=True)


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("chip", "eval", "dual", "all"), default="all")
    a = p.parse_args()
    on_single_chip = os.environ.get("TPU_CHIPS_PER_PROCESS_BOUNDS") == "1,1,1"
    if a.mode in ("chip", "all"):
        if on_single_chip:
            single_chip_smoke()
        else:
            subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/tpu_python.sh"), "0",
                            str(Path(__file__).resolve()), "--mode", "chip"], cwd=REPO_ROOT, check=True)
    if a.mode in ("eval", "all"):
        if on_single_chip:
            eval_smoke()
        else:
            subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/tpu_python.sh"), "0",
                            str(Path(__file__).resolve()), "--mode", "eval"], cwd=REPO_ROOT, check=True)
    if a.mode in ("dual", "all"):
        dual_slice_smoke()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
