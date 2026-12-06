#!/usr/bin/env python3
"""Parallel FineWeb-Edu preparation across all 8 TPU pod workers (1,920 CPUs total).

Produces bit-exact document-disjoint 2.5B train + 10M valid arrays for BOTH:
  - 50k GPT-2 BPE (tiktoken, EOT=50256) -> synced to Half A (w1, w5, w3, w4)
  - 32k LLaMA BPE (BPE32kTokenizer, EOT=2) -> synced to Half B (w6, w7, w2, w0)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASET = "HuggingFaceFW/fineweb-edu"
DATASET_PATH = "sample/10BT"
EOT_GPT2 = 50256
EOT_32K = 2

ALL_HOSTS = ("w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7")
HALF_A = ("w1", "w5", "w3", "w4")
HALF_B = ("w6", "w7", "w2", "w0")

_GPT2_ENC = None
_LLAMA_ENC = None


def _init_worker():
    global _GPT2_ENC, _LLAMA_ENC
    os.environ["RAYON_NUM_THREADS"] = "4"
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    import tiktoken
    from standard_sink.tokenizer import get_tokenizer
    _GPT2_ENC = tiktoken.get_encoding("gpt2")
    _LLAMA_ENC = get_tokenizer()


def _encode_chunk(texts):
    g_docs = _GPT2_ENC.encode_ordinary_batch(texts, num_threads=4)
    l_docs = _LLAMA_ENC.encode_ordinary_batch(texts, num_threads=4)
    g_tokens = [np.asarray(d + [EOT_GPT2], dtype=np.uint16) for d in g_docs if d]
    l_tokens = [np.asarray(d + [EOT_32K], dtype=np.uint16) for d in l_docs if d]
    g_lens = np.asarray([len(x) for x in g_tokens], dtype=np.int32)
    l_lens = np.asarray([len(x) for x in l_tokens], dtype=np.int32)
    g_flat = np.concatenate(g_tokens) if g_tokens else np.empty(0, dtype=np.uint16)
    l_flat = np.concatenate(l_tokens) if l_tokens else np.empty(0, dtype=np.uint16)
    return g_flat, g_lens, l_flat, l_lens


def resolve_shards(revision="main", dataset_path=DATASET_PATH):
    response = requests.get(f"https://huggingface.co/api/datasets/{DATASET}/revision/{revision}", timeout=60)
    response.raise_for_status()
    pinned = response.json()["sha"]
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{pinned}/{dataset_path}"
    shards = []
    while url:
        response = requests.get(url, params={"recursive": "true", "limit": 1000}, timeout=60)
        response.raise_for_status()
        shards.extend(row["path"] for row in response.json()
                      if row["type"] == "file" and row["path"].endswith(".parquet"))
        url = response.links.get("next", {}).get("url")
    return pinned, sorted(shards)


def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".download")
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(16 * 1024 * 1024):
                        fh.write(chunk)
            tmp.replace(destination)
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_valid_from_shard0(flat: np.ndarray, lens: np.ndarray, valid_tokens: int):
    """Match prepare_fineweb_edu.py exact document-level validation split."""
    valid = np.empty(valid_tokens, dtype=np.uint16)
    v_pos = 0
    doc_idx = 0
    offset = 0
    while v_pos < valid_tokens and doc_idx < len(lens):
        dlen = int(lens[doc_idx])
        take = min(dlen, valid_tokens - v_pos)
        valid[v_pos:v_pos + take] = flat[offset:offset + take]
        v_pos += take
        offset += dlen
        doc_idx += 1
    if v_pos != valid_tokens:
        raise RuntimeError(f"Shard 0 smaller than valid_tokens={valid_tokens}")
    # Remaining whole documents after the document that filled validation
    train_tail = flat[offset:]
    return valid, train_tail


def worker_shard_main(shard_idx: int, shard_path: str, pinned: str, work_dir: Path, valid_tokens: int):
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    local_pq = work_dir / f"shard_{shard_idx}.parquet"
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{pinned}/{shard_path}"
    print(f"[shard {shard_idx}] Downloading {shard_path}...", flush=True)
    download_file(url, local_pq)
    shard_sha = sha256_file(local_pq)
    print(f"[shard {shard_idx}] Downloaded in {time.monotonic()-t0:.1f}s; reading text...", flush=True)

    table = pq.read_table(str(local_pq), columns=["text"])
    texts = table["text"].to_pylist()
    del table
    local_pq.unlink(missing_ok=True)

    chunk_size = 1024
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    del texts

    g_parts, g_lens_parts = [], []
    l_parts, l_lens_parts = [], []
    n_procs = max(1, min(60, (os.cpu_count() or 32) // 4))
    with ProcessPoolExecutor(max_workers=n_procs, initializer=_init_worker) as pool:
        for gf, gl, lf, ll in pool.map(_encode_chunk, chunks, chunksize=2):
            if len(gf):
                g_parts.append(gf)
                if shard_idx == 0:
                    g_lens_parts.append(gl)
            if len(lf):
                l_parts.append(lf)
                if shard_idx == 0:
                    l_lens_parts.append(ll)

    g_all = np.concatenate(g_parts)
    l_all = np.concatenate(l_parts)
    del g_parts, l_parts

    if shard_idx == 0:
        g_valid, g_train = split_valid_from_shard0(g_all, np.concatenate(g_lens_parts), valid_tokens)
        l_valid, l_train = split_valid_from_shard0(l_all, np.concatenate(l_lens_parts), valid_tokens)
        np.save(work_dir / "valid_gpt2.npy", g_valid)
        np.save(work_dir / "valid_llama32k.npy", l_valid)
        g_train.tofile(work_dir / f"shard_{shard_idx}_gpt2.bin")
        l_train.tofile(work_dir / f"shard_{shard_idx}_llama32k.bin")
        g_count, l_count = len(g_train), len(l_train)
    else:
        g_all.tofile(work_dir / f"shard_{shard_idx}_gpt2.bin")
        l_all.tofile(work_dir / f"shard_{shard_idx}_llama32k.bin")
        g_count, l_count = len(g_all), len(l_all)

    meta = {
        "shard_idx": shard_idx,
        "path": shard_path,
        "sha256": shard_sha,
        "gpt2_train_tokens": int(g_count),
        "llama32k_train_tokens": int(l_count),
        "seconds": round(time.monotonic() - t0, 1),
    }
    (work_dir / f"shard_{shard_idx}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[shard {shard_idx}] Done in {meta['seconds']}s: gpt2={g_count:,}, llama32k={l_count:,}", flush=True)


def assemble_and_sync(tok_kind: str, vocab_size: int, eot: int, out_dir: Path,
                      shard_hosts: list[tuple[int, str]], work_dir: Path,
                      pinned: str, target_train: int, target_valid: int,
                      target_hosts: tuple[str, ...]):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "fineweb_train_2_5B.npy"
    valid_path = out_dir / "fineweb_valid.npy"
    meta_path = out_dir / "fineweb_metadata.json"

    # Fetch valid_<tok>.npy and shard_*_<tok>.bin from shard hosts until target_train filled
    local_hostname = subprocess.check_output(["hostname"], text=True).strip()
    host_names = {h: subprocess.check_output(["ssh", h, "hostname"], text=True).strip() for h in set(w for _, w in shard_hosts)}

    def fetch(host, remote_file: Path, local_file: Path):
        if host_names[host] == local_hostname:
            if remote_file != local_file:
                shutil.copy2(remote_file, local_file)
            return
        subprocess.run(["scp", "-q", f"{host}:{remote_file}", str(local_file)], check=True)

    local_tmp = work_dir / f"assemble_{tok_kind}"
    local_tmp.mkdir(parents=True, exist_ok=True)
    fetch(shard_hosts[0][1], work_dir / f"valid_{tok_kind}.npy", valid_path)

    train_tmp = train_path.with_suffix(".npy.incomplete")
    train_mm = np.lib.format.open_memmap(train_tmp, mode="w+", dtype=np.uint16, shape=(target_train,))
    pos = 0
    used_sources = []
    for shard_idx, host in shard_hosts:
        if pos >= target_train:
            break
        shard_meta_local = local_tmp / f"shard_{shard_idx}_meta.json"
        fetch(host, work_dir / f"shard_{shard_idx}_meta.json", shard_meta_local)
        sm = json.loads(shard_meta_local.read_text())
        used_sources.append({"path": sm["path"], "sha256": sm["sha256"]})

        bin_local = local_tmp / f"shard_{shard_idx}_{tok_kind}.bin"
        fetch(host, work_dir / f"shard_{shard_idx}_{tok_kind}.bin", bin_local)
        arr = np.memmap(bin_local, dtype=np.uint16, mode="r")
        take = min(len(arr), target_train - pos)
        train_mm[pos:pos + take] = arr[:take]
        pos += take
        del arr
        bin_local.unlink(missing_ok=True)
        print(f"[assemble {tok_kind}] +{take:,} from shard {shard_idx} -> {pos:,}/{target_train:,}", flush=True)

    train_mm.flush()
    del train_mm
    if pos != target_train:
        raise RuntimeError(f"{tok_kind}: collected only {pos:,}/{target_train:,} tokens")
    train_tmp.replace(train_path)

    meta = {
        "dataset": DATASET,
        "dataset_path": DATASET_PATH,
        "tokenizer": tok_kind,
        "vocab_size": vocab_size,
        "document_separator": eot,
        "train_tokens": target_train,
        "valid_tokens": target_valid,
        "sweep_tokens": 0,
        "train_file": train_path.name,
        "valid_file": valid_path.name,
        "sweep_file": None,
        "complete": True,
        "source_revision": pinned,
        "source_shards": used_sources,
        "validation_documents_disjoint": True,
        "seconds": round(time.monotonic() - t0, 1),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(local_tmp, ignore_errors=True)

    # Sync out_dir in parallel to all target workers on this half-slice
    procs = []
    for h in target_hosts:
        if host_names.get(h) == local_hostname or (
            h in target_hosts and subprocess.check_output(["ssh", h, "hostname"], text=True).strip() == local_hostname
        ):
            continue
        subprocess.run(["ssh", h, f"mkdir -p {shlex.quote(str(out_dir))}"], check=True)
        procs.append((h, subprocess.Popen(["rsync", "-a", f"{out_dir}/", f"{h}:{out_dir}/"])))
    for h, pr in procs:
        if pr.wait() != 0:
            raise RuntimeError(f"rsync {out_dir} to {h} failed")
    print(f"[assemble {tok_kind}] Complete & synced to {target_hosts} in {time.monotonic()-t0:.1f}s!", flush=True)


def coordinator_main(args):
    t_all = time.monotonic()
    pinned, shards = resolve_shards()
    n_shards = args.num_shards
    shard_workers = ALL_HOSTS[:n_shards]
    work_dir = Path("/tmp/fw_prep")

    # Sync standard_sink first to all 8 workers so worker_shard_main runs identically everywhere
    subprocess.run(["bash", str(REPO_ROOT / "standard_sink/scripts/setup_workers.sh"), *ALL_HOSTS],
                   cwd=REPO_ROOT, check=True)

    py = str(Path.home() / "venv/bin/python")
    procs = []
    for idx, host in enumerate(shard_workers):
        cmd = (
            f"cd {shlex.quote(str(REPO_ROOT))} && "
            f"PYTHONPATH={shlex.quote(str(REPO_ROOT))}:{shlex.quote(str(REPO_ROOT / 'src'))} "
            f"{shlex.quote(py)} -u standard_sink/scripts/prepare_fineweb_parallel.py "
            f"--worker-shard {idx} --shard-path {shlex.quote(shards[idx])} "
            f"--pinned {shlex.quote(pinned)} --work-dir {shlex.quote(str(work_dir))} "
            f"--valid-tokens {args.valid_tokens}"
        )
        procs.append((idx, host, subprocess.Popen(["ssh", host, cmd])))

    # Simultaneously prepare public evals + recall benchmarks on w5, w6, w7 if requested
    bench_procs = []
    if args.with_benchmarks:
        bench_cmds = [
            ("evals", [py, "-u", str(REPO_ROOT / "standard_sink/scripts/prepare_eval_benchmarks.py"),
                       "--output-dir", str(Path.home() / "data/evals")]),
            ("recall_gpt2", [py, "-u", str(REPO_ROOT / "standard_sink/scripts/prepare_recall_benchmarks.py"),
                             "--config", str(REPO_ROOT / "standard_sink/configs/comparison_125m_50k.json"),
                             "--output-dir", str(Path.home() / "data/recall_gpt2"), "--tokenizer", "gpt2"]),
            ("recall_llama32k", [py, "-u", str(REPO_ROOT / "standard_sink/scripts/prepare_recall_benchmarks.py"),
                                 "--config", str(REPO_ROOT / "standard_sink/configs/comparison_125m_32k.json"),
                                 "--output-dir", str(Path.home() / "data/recall_llama32k"), "--tokenizer", "llama32k"]),
        ]
        for label, bcmd in bench_cmds:
            bench_procs.append((label, subprocess.Popen(bcmd, cwd=REPO_ROOT)))

    for idx, host, pr in procs:
        if pr.wait() != 0:
            raise RuntimeError(f"Shard {idx} failed on {host}")
    for label, pr in bench_procs:
        if pr.wait() != 0:
            raise RuntimeError(f"Benchmark prep {label} failed")

    shard_hosts = [(idx, host) for idx, host in enumerate(shard_workers)]
    # Assemble BOTH 50k (for Half A) and 32k (for Half B) in parallel from w0!
    out_50k = Path.home() / "data/fw25_gpt2"
    out_32k = Path.home() / "data/fw25_llama32k"

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        f50 = pool.submit(
            assemble_and_sync, "gpt2", 50257, EOT_GPT2, out_50k, shard_hosts,
            work_dir, pinned, args.train_tokens, args.valid_tokens, HALF_A,
        )
        f32 = pool.submit(
            assemble_and_sync, "llama32k", 32768, EOT_32K, out_32k, shard_hosts,
            work_dir, pinned, args.train_tokens, args.valid_tokens, HALF_B,
        )
        f50.result()
        f32.result()

    # Clean /tmp/fw_prep across all 8 workers
    for h in ALL_HOSTS:
        subprocess.run(["ssh", h, f"rm -rf {shlex.quote(str(work_dir))}"], check=False)

    print(f"ALL FineWeb-Edu 2.5B (50k + 32k) & benchmark datasets ready in {time.monotonic()-t_all:.1f}s!", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-tokens", type=int, default=2_500_000_000)
    p.add_argument("--valid-tokens", type=int, default=10_000_000)
    p.add_argument("--num-shards", type=int, default=5)
    p.add_argument("--with-benchmarks", action="store_true")
    # Worker / assemble subcommands
    p.add_argument("--worker-shard", type=int, default=None)
    p.add_argument("--shard-path", type=str, default=None)
    p.add_argument("--pinned", type=str, default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/fw_prep"))
    p.add_argument("--assemble", choices=("gpt2", "llama32k"), default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--shard-hosts-json", type=str, default=None)
    args = p.parse_args()

    if args.worker_shard is not None:
        worker_shard_main(args.worker_shard, args.shard_path, args.pinned, args.work_dir, args.valid_tokens)
        return 0
    if args.assemble is not None:
        shard_hosts = [tuple(x) for x in json.loads(args.shard_hosts_json)]
        if args.assemble == "gpt2":
            assemble_and_sync("gpt2", 50257, EOT_GPT2, args.out_dir, shard_hosts, args.work_dir,
                              args.pinned, args.train_tokens, args.valid_tokens, HALF_A)
        else:
            assemble_and_sync("llama32k", 32768, EOT_32K, args.out_dir, shard_hosts, args.work_dir,
                              args.pinned, args.train_tokens, args.valid_tokens, HALF_B)
        return 0

    coordinator_main(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
