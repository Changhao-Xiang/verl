#!/usr/bin/env python3
"""Build Vero-prompted balanced 3-domain Mix train/val parquet files for verl.

Reads sharded parquets from:
  /home/zfs01/xiangch/datasets/train/Vero-600k/verl_by_category/{counting_grounding_search,stem,captioning_IF}
Prepends the official Vero system prompt to every sample, balances train rows
across the 3 domains (1:1:1), shuffles deterministically, and writes streaming
sharded parquets under:
  /home/zfs01/xiangch/datasets/train/Vero-600k/verl_3domain_vero/
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

_DATA_ROOT = Path(os.environ.get("VERL_DATA_ROOT", "/home/zfs01/xiangch/datasets"))
SRC_ROOT = _DATA_ROOT / "train/Vero-600k/verl_by_category"
OUT_ROOT = _DATA_ROOT / "train/Vero-600k/verl_3domain_vero"
SYS_PROMPT_PATH = Path(__file__).resolve().parent / "vero_system_prompt.txt"
CATEGORIES = ("counting_grounding_search", "stem", "captioning_IF")


def build_split(split: str, per_domain_limit: int | None, seed: int, shard_gb: float, sys_prompt: str, out_root: Path = OUT_ROOT) -> dict:
    rng = random.Random(seed)
    # 1. Index available row counts per shard for each category (zero image loading).
    selected_indices: dict[Path, set[int]] = {}
    counts_by_cat: dict[str, int] = {}
    schema = None

    for cat in CATEGORIES:
        files = sorted((SRC_ROOT / cat).glob(f"{split}-*.parquet"))
        assert files, f"No {split} parquet files found under {SRC_ROOT / cat}"
        file_ranges = []
        total = 0
        for f in files:
            pf = pq.ParquetFile(f)
            if schema is None:
                schema = pf.schema_arrow
            n = pf.metadata.num_rows
            file_ranges.append((f, total, total + n))
            total += n

        if per_domain_limit is not None and per_domain_limit > 0 and total > per_domain_limit:
            chosen = set(rng.sample(range(total), per_domain_limit))
            counts_by_cat[cat] = per_domain_limit
        else:
            chosen = None
            counts_by_cat[cat] = total

        for f, start, end in file_ranges:
            if chosen is None:
                selected_indices[f] = set(range(end - start))
            else:
                local = {g - start for g in chosen if start <= g < end}
                if local:
                    selected_indices[f] = local

    assert schema is not None

    # 2. Interleave batches across categories so mix shards are well-mixed even before verl's DataLoader shuffle.
    out_dir = out_root / f"mix_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    for old in out_dir.glob("*.partial"):
        old.unlink()

    def iter_category_rows(cat: str):
        for f in sorted((SRC_ROOT / cat).glob(f"{split}-*.parquet")):
            keep = selected_indices.get(f)
            if not keep:
                continue
            pf = pq.ParquetFile(f)
            offset = 0
            for batch in pf.iter_batches(batch_size=256):
                rows = batch.to_pylist()
                for i, r in enumerate(rows):
                    if (offset + i) in keep:
                        r["prompt"] = [{"role": "system", "content": sys_prompt}] + list(r["prompt"])
                        ei = dict(r["extra_info"] or {})
                        if not str(ei.get("reward_type") or "").strip():
                            ei["reward_type"] = "string_match"
                        r["extra_info"] = ei
                        yield r
                offset += len(rows)

    iters = {cat: iter_category_rows(cat) for cat in CATEGORIES}
    active = list(CATEGORIES)

    shard_bytes = int(shard_gb * 1024 * 1024 * 1024)
    shard_idx = 0
    writer = None
    current_partial: Path | None = None
    current_bytes = 0
    shard_paths: list[Path] = []
    total_written = 0
    cat_written = Counter()
    rt_written = Counter()
    buf: list[dict] = []
    t0 = time.time()

    def open_next_shard():
        nonlocal shard_idx, writer, current_partial, current_bytes
        if writer is not None:
            writer.close()
            assert current_partial is not None
            tmp = out_dir / f"tmp-{shard_idx:05d}.parquet"
            current_partial.replace(tmp)
            shard_paths.append(tmp)
            shard_idx += 1
        current_partial = out_dir / f"tmp-{shard_idx:05d}.partial"
        writer = pq.ParquetWriter(current_partial, schema, compression="zstd")
        current_bytes = 0

    def flush_buf():
        nonlocal current_bytes, total_written
        if not buf:
            return
        rng.shuffle(buf)
        table = pa.Table.from_pylist(buf, schema=schema)
        assert writer is not None
        writer.write_table(table)
        current_bytes += sum(len(r["images"][0]["bytes"]) for r in buf)
        total_written += len(buf)
        buf.clear()
        if current_bytes >= shard_bytes:
            open_next_shard()

    open_next_shard()
    while active:
        next_active = []
        for cat in active:
            try:
                row = next(iters[cat])
                buf.append(row)
                cat_written[cat] += 1
                rt_written[row["extra_info"]["reward_type"]] += 1
                next_active.append(cat)
            except StopIteration:
                pass
        active = next_active
        if len(buf) >= 300:
            flush_buf()
            if total_written % 3000 < 300:
                print(f"  [mix_{split}] written={total_written} elapsed={time.time()-t0:.1f}s", flush=True)
    flush_buf()

    if writer is not None:
        writer.close()
        assert current_partial is not None
        if current_partial.exists() and current_partial.stat().st_size > 0 and (current_bytes > 0 or not shard_paths):
            tmp = out_dir / f"tmp-{shard_idx:05d}.parquet"
            current_partial.replace(tmp)
            shard_paths.append(tmp)
        else:
            current_partial.unlink(missing_ok=True)

    final_shards = []
    num_shards = len(shard_paths)
    for i, tmp in enumerate(shard_paths):
        final = out_dir / f"{split}-{i:05d}-of-{num_shards:05d}.parquet"
        tmp.replace(final)
        final_shards.append(
            {
                "file": final.name,
                "path": str(final),
                "bytes": final.stat().st_size,
                "rows": pq.ParquetFile(final).metadata.num_rows,
            }
        )

    print(f"[mix_{split}] DONE total={total_written} shards={num_shards} cats={dict(cat_written)}", flush=True)
    return {
        "rows": total_written,
        "num_shards": num_shards,
        "shards": final_shards,
        "per_category_rows": dict(cat_written),
        "reward_types": dict(rt_written),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-domain-train", type=int, default=7000, help="Max train rows per domain (<=0 means all rows).")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-gb", type=float, default=2.0)
    args = parser.parse_args()

    limit = None if args.per_domain_train <= 0 else args.per_domain_train
    sys_prompt = SYS_PROMPT_PATH.read_text(encoding="utf-8").strip()
    args.out_root.mkdir(parents=True, exist_ok=True)
    train_info = build_split("train", limit, args.seed, args.shard_gb, sys_prompt, out_root=args.out_root)
    val_info = build_split("val", None, args.seed, args.shard_gb, sys_prompt, out_root=args.out_root)
    manifest = {
        "system_prompt_file": str(SYS_PROMPT_PATH),
        "per_domain_train_limit": limit,
        "seed": args.seed,
        "mix_train": train_info,
        "mix_val": val_info,
    }
    manifest_path = args.out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved manifest to", manifest_path, flush=True)


if __name__ == "__main__":
    main()
