#!/usr/bin/env python3
"""Run resumable data-parallel standard_sink jobs across a 16-chip v4-32 half-slice (or full slice)."""

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ALGEBRAIC_PYTHON = Path.home() / "venv" / "bin" / "python"
if not ALGEBRAIC_PYTHON.exists():
    ALGEBRAIC_PYTHON = Path(sys.executable)

HOST_IPS = {
    "w0": "10.130.0.32",
    "w1": "10.130.0.26",
    "w2": "10.130.0.29",
    "w3": "10.130.0.27",
    "w4": "10.130.0.28",
    "w5": "10.130.0.30",
    "w6": "10.130.0.33",
    "w7": "10.130.0.31",
}


def validate_completed_job(run: Path, job: dict):
    from dataclasses import asdict
    from standard_sink.config import build
    from standard_sink.train import get_args, parse_overrides
    from standard_sink.benchmarking import load_jsonl

    args = get_args([*job["args"], "--distributed", "--out", str(run)])
    expected_args = vars(args)
    required = ["meta.json", "result.json", "log.jsonl"] + (["params.npz"] if args.save_params else [])
    if any(not (run / name).is_file() for name in required):
        raise ValueError(f"incomplete run: {run}")
    meta = json.loads((run / "meta.json").read_text())
    result = json.loads((run / "result.json").read_text())
    ignore = {"out", "resume", "log_every", "ckpt_every", "keep_ckpts"}
    if any(meta["args"].get(k) != v for k, v in expected_args.items() if k not in ignore):
        raise ValueError(f"completed run used a different recipe: {run}")
    config = asdict(build(args.preset, args.size, **{**parse_overrides(args.set), "seq_len": args.seq_len}))
    steps = args.steps or math.ceil(args.tokens / (args.batch * args.seq_len))
    losses = [row for row in load_jsonl(run / "log.jsonl") if "loss" in row]
    if (meta["config"] != config or result["config"] != config or not losses
            or losses[-1]["step"] != steps or not math.isfinite(losses[-1]["loss"])
            or meta["total_steps"] != steps or result.get("completed_steps") != steps
            or not math.isfinite(result["final_eval_nll"])):
        raise ValueError(f"incomplete or incompatible training result: {run}")
    return result


def remote_command(job, group, hosts, task_idx, tpu_port, coord_port, python=ALGEBRAIC_PYTHON):
    if not group or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in group):
        raise ValueError("group must be a simple directory name")
    name = job["name"]
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-" for c in name):
        raise ValueError("job name must be a simple directory name")
    out = REPO_ROOT / "runs" / group / name
    command = [str(python), "-u", "-m", "standard_sink.train", "--distributed", *job["args"], "--out", str(out)]

    env_parts = [
        "JAX_PLATFORMS=tpu",
        "JAX_ENABLE_X64=0",
        f"PYTHONPATH={shlex.quote(str(REPO_ROOT))}:{shlex.quote(str(REPO_ROOT / 'src'))}",
    ]
    if len(hosts) == 4:
        ips = [HOST_IPS[h] for h in hosts]
        tpu_addrs = ",".join(f"{ip}:{tpu_port}" for ip in ips)
        coord_addr = f"{ips[0]}:{coord_port}"
        env_parts.extend([
            "TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1",
            "TPU_PROCESS_BOUNDS=1,2,2",
            f"TPU_PROCESS_ADDRESSES={shlex.quote(tpu_addrs)}",
            f"TPU_PROCESS_PORT={tpu_port}",
            f"CLOUD_TPU_TASK_ID={task_idx}",
            f"JAX_COORDINATOR_ADDRESS={shlex.quote(coord_addr)}",
            "JAX_NUM_PROCESSES=4",
            f"JAX_PROCESS_ID={task_idx}",
        ])
    env_str = " ".join(env_parts)
    return (
        f"mkdir -p {shlex.quote(str(out.parent))} && cd {shlex.quote(str(REPO_ROOT))} && "
        f"{env_str} {shlex.join(command)} > {shlex.quote(str(out))}.\"$(hostname)\".log 2>&1"
    )


def fetch_last_log_line(host, log_path: Path, is_local: bool):
    try:
        if is_local:
            if not log_path.is_file():
                return None
            lines = log_path.read_text().splitlines()
            return lines[-1] if lines else None
        res = subprocess.run(
            ["ssh", host, f"tail -n 1 {shlex.quote(str(log_path))} 2>/dev/null || true"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        line = res.stdout.strip()
        return line or None
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path)
    p.add_argument("--group", required=True)
    p.add_argument("--hosts", default="w1,w5,w3,w4")
    p.add_argument("--tpu-port", type=int, default=8476)
    p.add_argument("--coord-port", type=int, default=12345)
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("--skip-done", action="store_true")
    a = p.parse_args()

    hosts = a.hosts.split(",")
    jobs = json.loads(a.jobs.read_text())
    if not hosts or len(hosts) != len(set(hosts)) or any(h not in HOST_IPS for h in hosts):
        p.error(f"hosts must be distinct valid host aliases ({list(HOST_IPS)})")
    names = [j["name"] for j in jobs]
    if len(names) != len(set(names)):
        p.error("job names must be unique")

    if not a.no_sync:
        subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/setup_workers.sh"), *hosts],
                       cwd=REPO_ROOT, check=True)

    root = REPO_ROOT / "runs" / a.group
    root.mkdir(parents=True, exist_ok=True)
    local_hostname = subprocess.check_output(["hostname"], text=True).strip()
    main_host = hosts[0]
    main_is_local = (subprocess.check_output(["ssh", main_host, "hostname"], text=True).strip() == local_hostname)

    for job in jobs:
        name = job["name"]
        out_dir = root / name
        if a.skip_done and (out_dir / "result.json").exists():
            try:
                validate_completed_job(out_dir, job)
                print(f"Reuse complete training run {name}", flush=True)
                continue
            except Exception as e:
                print(f"Validation failed for {name} ({e}); re-running...", flush=True)

        t0 = time.monotonic()
        commands = [remote_command(job, a.group, hosts, i, a.tpu_port, a.coord_port) for i in range(len(hosts))]
        processes = [subprocess.Popen(["ssh", h, cmd]) for h, cmd in zip(hosts, commands)]
        log_jsonl_path = out_dir / "log.jsonl"
        last_logged_step = -1
        try:
            while any(pr.poll() is None for pr in processes):
                failed = [pr.returncode for pr in processes if pr.poll() not in (None, 0)]
                if failed:
                    raise RuntimeError(f"{name}: a worker failed with exit codes {failed}; see runs/{a.group}/*.log")
                last_line = fetch_last_log_line(main_host, log_jsonl_path, main_is_local)
                if last_line:
                    try:
                        last_entry = json.loads(last_line)
                        step = last_entry.get("step")
                        if step is not None and step != last_logged_step and "loss" in last_entry:
                            last_logged_step = step
                            loss = last_entry.get("loss", float("nan"))
                            gnorm = last_entry.get("gnorm", float("nan"))
                            lr = last_entry.get("lr", float("nan"))
                            tok_s = last_entry.get("tok_per_s", 0)
                            print(f"[{name}] step {step} | loss {loss:.4f} | gnorm {gnorm:.3f} | lr {lr:.2e} | {tok_s:,.0f} tok/s", flush=True)
                    except Exception:
                        pass
                time.sleep(5)
            codes = [pr.wait() for pr in processes]
            if any(codes):
                raise RuntimeError(f"{name}: worker exit codes {codes}")
        finally:
            for pr in processes:
                if pr.poll() is None:
                    pr.terminate()
            for pr in processes:
                pr.wait()

        # Sync outputs from main_host (hosts[0]) back to coordinator (w0) if remote
        out_dir.mkdir(parents=True, exist_ok=True)
        if not main_is_local:
            subprocess.run(
                ["rsync", "-a", "--exclude", "ckpt", f"{main_host}:{shlex.quote(str(out_dir))}/",
                 f"{shlex.quote(str(out_dir))}/"],
                check=True,
            )
            # Also copy worker log from main_host for diagnostics
            subprocess.run(
                ["bash", "-c", f"scp -q {main_host}:{shlex.quote(str(out_dir))}.*.log {shlex.quote(str(out_dir.parent))}/ || true"],
                check=False,
            )

        # Prune intermediate checkpoints across all workers in this slice
        for h in hosts:
            subprocess.run(
                ["ssh", h, f"rm -rf {shlex.quote(str(out_dir / 'ckpt'))} 2>/dev/null || true"],
                check=False,
            )

        print(f"{name}: completed in {(time.monotonic()-t0)/60:.1f} min", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
