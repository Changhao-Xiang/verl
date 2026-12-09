#!/usr/bin/env python3
"""8x Thinking-Mode Rollout & Rejection Sampling for Vero 3-domain Mix dataset.

Uses official Qwen3.5-4B Thinking Mode recommended sampling parameters:
  temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
  presence_penalty=1.5, repetition_penalty=1.0, enable_thinking=True

Scores all 8 rollouts with `reward_vero.compute_score` (official Vero template),
logs every sample resumably to JSONL, and exports filtered verl parquets
dropping all-correct (8/8) and all-wrong (0/8) samples.
"""

import argparse
import asyncio
import base64
import glob
import io
import json
import math
import os
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = 300_000_000

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

SRC_MIX_DIR = Path("/home/zfs01/xiangch/datasets/train/Vero-600k/verl_3domain_vero/mix_train")
OUT_ROOT = Path("/home/zfs01/xiangch/datasets/train/Vero-600k/verl_3domain_vero_filtered")
WORK_DIR = Path(os.environ.get("VERL_OUTPUT_ROOT", "/home/zfs01/xiangch/outputs/verl")) / "vero_rs_qwen35_4b"


def _init_scorer():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"


def _score_batch_item(args):
    """Score 8 rollouts for one sample in a dedicated CPU worker."""
    data_source, ground_truth, extra_info, texts = args
    from reward_vero import compute_score

    scores = []
    accs = []
    fmts = []
    for text in texts:
        try:
            r = compute_score(data_source, text, ground_truth, extra_info=extra_info)
            scores.append(round(float(r["score"]), 6))
            accs.append(round(float(r["accuracy"]), 6))
            fmts.append(round(float(r["format"]), 6))
        except Exception:
            scores.append(0.0)
            accs.append(0.0)
            fmts.append(0.0)
    return scores, accs, fmts


def resize_image_bytes(raw_bytes: bytes, max_pixels: int = 262144) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        if im.width * im.height > max_pixels:
            scale = math.sqrt(max_pixels / (im.width * im.height))
            new_w = max(16, int(im.width * scale))
            new_h = max(16, int(im.height * scale))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), "image/jpeg"


def build_openai_messages(prompt_msgs: list[dict], img_bytes: bytes, max_pixels: int) -> list[dict]:
    resized, mime = resize_image_bytes(img_bytes, max_pixels=max_pixels)
    b64 = base64.b64encode(resized).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"

    out = []
    for m in prompt_msgs:
        role = m["role"]
        content = m["content"]
        if role == "user" and "<image>" in content:
            parts = content.split("<image>")
            blocks = []
            for idx, part in enumerate(parts):
                if part:
                    blocks.append({"type": "text", "text": part})
                if idx < len(parts) - 1:
                    blocks.append({"type": "image_url", "image_url": {"url": data_url}})
            out.append({"role": role, "content": blocks})
        else:
            out.append({"role": role, "content": content})
    return out


def reconstruct_full_response(choice: dict) -> str:
    """Reassemble <think>...</think>... whether vLLM splits reasoning_content or not."""
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    if reasoning:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content


def classify_keep(accs: list[float], n: int) -> str:
    if len(accs) < n:
        return "incomplete"
    if all(a >= 1.0 - 1e-6 for a in accs):
        return "drop_all_correct"
    if all(a <= 1e-6 for a in accs):
        return "drop_all_wrong"
    return "keep"


def wait_for_endpoints(endpoints: list[str], timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    ready = set()
    while len(ready) < len(endpoints):
        for ep in endpoints:
            if ep in ready:
                continue
            try:
                with urllib.request.urlopen(f"{ep.rstrip('/')}/models", timeout=3) as resp:
                    if resp.status == 200:
                        ready.add(ep)
                        print(f"[READY] {ep}", flush=True)
            except Exception:
                pass
        if len(ready) < len(endpoints):
            if time.time() > deadline:
                raise TimeoutError(f"vLLM endpoints not ready: {set(endpoints) - ready}")
            time.sleep(5)


async def run_rollouts(args) -> None:
    endpoints = [ep.rstrip("/") for ep in args.endpoints]
    wait_for_endpoints(endpoints, timeout_s=args.wait_ready_s)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    results_path = WORK_DIR / "rollout_8x_results.jsonl"

    done_ids: set[str] = set()
    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done_ids.add(rec["uid"])
                except Exception:
                    continue
    print(f"Resuming: {len(done_ids)} samples already scored in {results_path}", flush=True)

    train_files = sorted(glob.glob(str(SRC_MIX_DIR / "train-*.parquet")))
    assert train_files, f"No train-*.parquet found in {SRC_MIX_DIR}"

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    scorer_pool = ProcessPoolExecutor(max_workers=args.scorer_workers, initializer=_init_scorer)
    loop = asyncio.get_running_loop()

    stats = Counter()
    t0 = time.time()
    rr_counter = 0

    timeout = aiohttp.ClientTimeout(total=args.request_timeout_s)
    connector = aiohttp.TCPConnector(limit=args.concurrency * 2)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        out_f = results_path.open("a", encoding="utf-8")

        async def process_one(uid: str, row: dict, ep: str):
            async with sem:
                messages = await loop.run_in_executor(
                    None,
                    build_openai_messages,
                    row["prompt"],
                    row["images"][0]["bytes"],
                    args.max_pixels,
                )
                payload = {
                    "model": args.model_name,
                    "messages": messages,
                    "n": args.n,
                    "max_tokens": args.max_tokens,
                    # Official Qwen3.5-4B Thinking Mode (general tasks)
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "min_p": args.min_p,
                    "presence_penalty": args.presence_penalty,
                    "repetition_penalty": args.repetition_penalty,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                choices = None
                last_err = None
                for attempt in range(3):
                    try:
                        async with session.post(f"{ep}/chat/completions", json=payload) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                choices = data["choices"]
                                break
                            last_err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(2 * (attempt + 1))

                if choices is None:
                    print(f"[ERR] uid={uid} ep={ep}: {last_err}", flush=True)
                    stats["errors"] += 1
                    return

                texts = [reconstruct_full_response(c) for c in choices]
                finish_reasons = [c.get("finish_reason") for c in choices]
                ei = dict(row["extra_info"] or {})
                gt = str(row["reward_model"]["ground_truth"])
                scores, accs, fmts = await loop.run_in_executor(
                    scorer_pool,
                    _score_batch_item,
                    (row["data_source"], gt, ei, texts),
                )
                decision = classify_keep(accs, args.n)
                cat = ei.get("vero_category") or row.get("ability") or "unknown"
                record = {
                    "uid": uid,
                    "id": row["id"],
                    "category": cat,
                    "data_source": row["data_source"],
                    "reward_type": ei.get("reward_type"),
                    "scores": scores,
                    "accuracies": accs,
                    "formats": fmts,
                    "finish_reasons": finish_reasons,
                    "mean_score": round(sum(scores) / len(scores), 6),
                    "mean_acc": round(sum(accs) / len(accs), 6),
                    "mean_fmt": round(sum(fmts) / len(fmts), 6),
                    "decision": decision,
                }
                async with write_lock:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()
                    stats["done"] += 1
                    stats[f"{cat}:{decision}"] += 1
                    if stats["done"] % 100 == 0:
                        elapsed = time.time() - t0
                        rate = stats["done"] / max(elapsed, 1e-3)
                        print(
                            f"[PROGRESS] session_done={stats['done']} total_done={len(done_ids) + stats['done']} "
                            f"rate={rate:.2f} prompts/s ({rate * args.n:.1f} rollouts/s) "
                            f"errors={stats['errors']} counts={dict(sorted((k,v) for k,v in stats.items() if ':' in k))}",
                            flush=True,
                        )

        pending: set[asyncio.Task] = set()
        max_inflight = args.concurrency * 2
        scheduled = 0

        for shard_idx, fpath in enumerate(train_files):
            pf = pq.ParquetFile(fpath)
            row_offset = 0
            for batch in pf.iter_batches(batch_size=128):
                rows = batch.to_pylist()
                for local_i, r in enumerate(rows):
                    uid = f"{shard_idx}:{row_offset + local_i}"
                    if uid in done_ids:
                        continue
                    if args.limit and scheduled >= args.limit:
                        break
                    ep = endpoints[rr_counter % len(endpoints)]
                    rr_counter += 1
                    task = asyncio.create_task(process_one(uid, r, ep))
                    pending.add(task)
                    task.add_done_callback(pending.discard)
                    scheduled += 1
                    if len(pending) >= max_inflight:
                        await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                row_offset += len(rows)
                if args.limit and scheduled >= args.limit:
                    break
            if args.limit and scheduled >= args.limit:
                break

        if pending:
            await asyncio.gather(*pending)
        out_f.close()

    scorer_pool.shutdown(wait=True)
    print(f"[ROLLOUT_DONE] session_done={stats['done']} errors={stats['errors']}", flush=True)


def export_filtered_parquets(args) -> None:
    results_path = WORK_DIR / "rollout_8x_results.jsonl"
    assert results_path.exists(), f"Missing {results_path}"

    records: dict[str, dict] = {}
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["uid"]] = rec

    train_files = sorted(glob.glob(str(SRC_MIX_DIR / "train-*.parquet")))
    schema = pq.ParquetFile(train_files[0]).schema_arrow

    summary = {
        "total_scored": len(records),
        "per_category": defaultdict(lambda: Counter()),
    }
    for rec in records.values():
        cat = rec["category"]
        summary["per_category"][cat][rec["decision"]] += 1
        k_pass = sum(1 for a in rec["accuracies"] if a >= 1.0 - 1e-6)
        summary["per_category"][cat][f"exact_pass_{k_pass}_of_{args.n}"] += 1

    # Write filtered parquets: mix_train + per-category folders, resizing images <= max_pixels for fast future loading.
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    writers = {}
    out_dirs = {"mix_train": OUT_ROOT / "mix_train"}
    for cat in ("counting_grounding_search", "stem", "captioning_IF"):
        out_dirs[cat] = OUT_ROOT / cat
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("train-*.parquet"):
            old.unlink()

    kept_counts = Counter()
    bufs = defaultdict(list)

    def flush_key(key: str):
        if not bufs[key]:
            return
        if key not in writers:
            writers[key] = pq.ParquetWriter(out_dirs[key] / "train-00000-of-00001.parquet", schema, compression="zstd")
        writers[key].write_table(pa.Table.from_pylist(bufs[key], schema=schema))
        bufs[key].clear()

    for shard_idx, fpath in enumerate(train_files):
        pf = pq.ParquetFile(fpath)
        row_offset = 0
        for batch in pf.iter_batches(batch_size=128):
            rows = batch.to_pylist()
            for local_i, r in enumerate(rows):
                uid = f"{shard_idx}:{row_offset + local_i}"
                rec = records.get(uid)
                if not rec or rec["decision"] != "keep":
                    continue
                resized_bytes, _ = resize_image_bytes(r["images"][0]["bytes"], max_pixels=args.max_pixels)
                r["images"] = [{"bytes": resized_bytes, "path": None}]
                cat = rec["category"]
                bufs["mix_train"].append(r)
                bufs[cat].append(r)
                kept_counts["mix_train"] += 1
                kept_counts[cat] += 1
                if len(bufs["mix_train"]) >= 256:
                    flush_key("mix_train")
                if len(bufs[cat]) >= 256:
                    flush_key(cat)
            row_offset += len(rows)

    for key in list(bufs.keys()):
        flush_key(key)
    for w in writers.values():
        w.close()

    out_summary = {
        "total_scored": summary["total_scored"],
        "kept_counts": dict(kept_counts),
        "per_category": {k: dict(sorted(v.items())) for k, v in summary["per_category"].items()},
        "sampling_params": {
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "max_tokens": args.max_tokens,
            "enable_thinking": True,
        },
    }
    (OUT_ROOT / "rejection_sampling_summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print("[EXPORT_DONE]", json.dumps(out_summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoints", nargs="+", default=["http://127.0.0.1:18400/v1", "http://127.0.0.1:18401/v1"])
    parser.add_argument("--model-name", default="qwen35-4b")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=12288)
    # Official Qwen3.5-4B Thinking Mode (general tasks)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--scorer-workers", type=int, default=8)
    parser.add_argument("--request-timeout-s", type=int, default=600)
    parser.add_argument("--wait-ready-s", type=int, default=600)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing (0 = all 21,000).")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    if not args.export_only:
        asyncio.run(run_rollouts(args))
    if not args.skip_export:
        export_filtered_parquets(args)


if __name__ == "__main__":
    main()
