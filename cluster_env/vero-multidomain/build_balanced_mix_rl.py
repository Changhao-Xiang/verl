#!/usr/bin/env python3
"""Build a 1:1:1 balanced 3-domain Mix RL dataset for GRPO + Dynamic Sampling.

Designed under the assumption that currently all-wrong (0/4) hard samples can become
solvable mid/late in RL training and get re-admitted by dynamic sampling, while
already-mastered all-correct (4/4) samples are excluded.

Selection policy (deterministic, seed=42):
- Anchor per-domain budget on `stem` (the smallest domain after dropping 4/4):
    stem: all `keep` (1,855) + all `drop_all_wrong` (1,683) = 3,538
- Match the same per-domain budget (3,538) for `counting_grounding_search` and
  `captioning_IF` (total 10,614 prompts, exact 1:1:1 balance):
  * captioning_IF: all `drop_all_wrong` (771) + 2,767 `nz_var` keep (`max(acc) > min(acc)`)
  * counting_grounding_search: 771 `drop_all_wrong` + 2,767 stratified `keep` (1/4, 2/4, 3/4)

Outputs pre-resized (<=16,777,216 px) shuffled & domain-interleaved parquets under:
  /home/zfs01/xiangch/datasets/train/Vero-600k/verl_3domain_vero_balanced_ds/
"""

import argparse
import glob
import io
import json
import math
import os
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = 300_000_000

_DATA_ROOT = Path(os.environ.get("VERL_DATA_ROOT", "/home/zfs01/xiangch/datasets"))
_OUT_ROOT_DEFAULT = _DATA_ROOT / "train/Vero-600k/verl_3domain_vero_balanced_ds"
_SRC_MIX_DEFAULT = _DATA_ROOT / "train/Vero-600k/verl_3domain_vero/mix_train"
_RS_JSONL_DEFAULT = (
    Path(os.environ.get("VERL_OUTPUT_ROOT", "/home/zfs01/xiangch/outputs/verl"))
    / "vero_rs_qwen35_4b/rollout_4x_results.jsonl"
)
CATEGORIES = ("counting_grounding_search", "stem", "captioning_IF")


def resize_image_bytes(raw_bytes: bytes, max_pixels: int = 16777216) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        if im.width * im.height > max_pixels:
            scale = math.sqrt(max_pixels / (im.width * im.height))
            new_w = max(16, int(im.width * scale))
            new_h = max(16, int(im.height * scale))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def stratified_sample(items: list[dict], k: int, key_fn, rng: random.Random) -> list[dict]:
    if k >= len(items):
        return list(items)
    groups = defaultdict(list)
    for item in items:
        groups[key_fn(item)].append(item)
    total = len(items)
    chosen: list[dict] = []
    remainders: list[tuple[float, str]] = []
    alloc: dict[str, int] = {}
    for gkey, glist in sorted(groups.items()):
        exact = k * len(glist) / total
        n_take = int(math.floor(exact))
        alloc[gkey] = n_take
        remainders.append((exact - n_take, gkey))
    leftover = k - sum(alloc.values())
    remainders.sort(reverse=True)
    for _, gkey in remainders[:leftover]:
        alloc[gkey] += 1
    for gkey, glist in sorted(groups.items()):
        glist_sorted = sorted(glist, key=lambda r: r["uid"])
        chosen.extend(rng.sample(glist_sorted, alloc[gkey]))
    return chosen


def select_uids(
    records: list[dict],
    target_per_domain: int | None,
    hard_cap: int | None,
    seed: int,
    keep_only: bool = False,
) -> tuple[dict[str, dict], dict]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if keep_only:
            if rec["decision"] == "keep":
                by_cat[rec["category"]].append(rec)
        elif rec["decision"] != "drop_all_correct":
            by_cat[rec["category"]].append(rec)

    if target_per_domain is None or target_per_domain <= 0:
        target_per_domain = min(len(by_cat[c]) for c in CATEGORIES)

    # Default hard (all_wrong) cap for over-represented domains matches captioning_IF's full all_wrong count
    if keep_only:
        hard_cap = 0
    elif hard_cap is None or hard_cap <= 0:
        if_all_wrong = sum(1 for r in by_cat["captioning_IF"] if r["decision"] == "drop_all_wrong")
        hard_cap = min(if_all_wrong, target_per_domain)

    selected: dict[str, dict] = {}
    stats = {}

    for cat in CATEGORIES:
        pool = by_cat[cat]
        keep_nz = [r for r in pool if r["decision"] == "keep" and max(r["accuracies"]) - min(r["accuracies"]) > 1e-6]
        keep_zv = [r for r in pool if r["decision"] == "keep" and max(r["accuracies"]) - min(r["accuracies"]) <= 1e-6]
        all_wrong = [r for r in pool if r["decision"] == "drop_all_wrong"]

        if len(pool) <= target_per_domain:
            chosen = list(pool)
        else:
            n_hard = min(len(all_wrong), hard_cap)
            n_keep = target_per_domain - n_hard
            chosen_hard = rng.sample(sorted(all_wrong, key=lambda r: r["uid"]), n_hard)
            if len(keep_nz) >= n_keep:
                # Stratify by exact pass count (for binary tasks) or mean_acc decile (for continuous IF)
                def _bucket(r: dict) -> str:
                    if cat == "captioning_IF":
                        return f"acc_{int(r['mean_acc'] * 5)}"
                    k_pass = sum(1 for a in r["accuracies"] if a >= 1.0 - 1e-6)
                    return f"pass_{k_pass}"

                chosen_keep = stratified_sample(keep_nz, n_keep, _bucket, rng)
            else:
                need_zv = n_keep - len(keep_nz)
                chosen_keep = list(keep_nz) + rng.sample(sorted(keep_zv, key=lambda r: r["uid"]), min(need_zv, len(keep_zv)))
            chosen = chosen_keep + chosen_hard

        for r in chosen:
            selected[r["uid"]] = r

        dec_c = Counter(r["decision"] for r in chosen)
        nz_c = sum(1 for r in chosen if r["decision"] == "keep" and max(r["accuracies"]) - min(r["accuracies"]) > 1e-6)
        ds_c = Counter(r["data_source"] for r in chosen)
        rt_c = Counter(r["reward_type"] for r in chosen)
        per_r_toks = [r["completion_tokens"] / 4.0 for r in chosen]
        stats[cat] = {
            "total": len(chosen),
            "keep": dec_c["keep"],
            "keep_nz_var": nz_c,
            "all_wrong": dec_c["drop_all_wrong"],
            "all_wrong_ratio": round(dec_c["drop_all_wrong"] / max(len(chosen), 1), 4),
            "avg_tokens_per_rollout_12k": round(statistics.mean(per_r_toks), 1),
            "avg_tokens_per_rollout_8k": round(statistics.mean(min(x, 8192) for x in per_r_toks), 1),
            "avg_tokens_per_rollout_4k": round(statistics.mean(min(x, 4096) for x in per_r_toks), 1),
            "data_sources": dict(sorted(ds_c.items())),
            "reward_types": dict(sorted(rt_c.items())),
        }

    return selected, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rs-jsonl", type=Path, default=_RS_JSONL_DEFAULT)
    parser.add_argument("--src-dir", type=Path, default=_SRC_MIX_DEFAULT)
    parser.add_argument("--out-root", type=Path, default=_OUT_ROOT_DEFAULT)
    parser.add_argument("--per-domain", type=int, default=0, help="Target prompts per domain (<=0 = auto anchor on smallest domain).")
    parser.add_argument("--hard-cap", type=int, default=0, help="Max all_wrong prompts for larger domains (<=0 = match captioning_IF all_wrong).")
    parser.add_argument("--keep-only", action="store_true", help="Keep only Phase-0 `keep` (0 < acc < 1) prompts; drop both all_correct and all_wrong.")
    parser.add_argument("--max-pixels", type=int, default=16777216)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    records = [json.loads(l) for l in args.rs_jsonl.open("r", encoding="utf-8") if l.strip()]
    selected, cat_stats = select_uids(
        records,
        args.per_domain or None,
        args.hard_cap or None,
        args.seed,
        keep_only=args.keep_only,
    )
    print(f"Selected {len(selected)} total prompts across 3 domains:", json.dumps(cat_stats, indent=2), flush=True)

    train_files = sorted(glob.glob(str(args.src_dir / "train-*.parquet")))
    assert train_files, f"No train-*.parquet in {args.src_dir}"
    schema = pq.ParquetFile(train_files[0]).schema_arrow

    rows_by_cat: dict[str, list[dict]] = defaultdict(list)
    seen = 0
    for shard_idx, fpath in enumerate(train_files):
        pf = pq.ParquetFile(fpath)
        row_offset = 0
        for batch in pf.iter_batches(batch_size=256):
            rows = batch.to_pylist()
            for local_i, r in enumerate(rows):
                uid = f"{shard_idx}:{row_offset + local_i}"
                rec = selected.get(uid)
                if rec is None:
                    continue
                resized = resize_image_bytes(r["images"][0]["bytes"], max_pixels=args.max_pixels)
                r["images"] = [{"bytes": resized, "path": None}]
                rows_by_cat[rec["category"]].append(r)
                seen += 1
                if seen % 2000 == 0:
                    print(f"  processed {seen}/{len(selected)} rows ({time.time()-t0:.1f}s)", flush=True)
            row_offset += len(rows)

    assert seen == len(selected), f"Expected {len(selected)} rows, matched {seen}"

    rng = random.Random(args.seed)
    args.out_root.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES:
        rng.shuffle(rows_by_cat[cat])
        cdir = args.out_root / cat
        cdir.mkdir(parents=True, exist_ok=True)
        for old in cdir.glob("train-*.parquet"):
            old.unlink()
        pq.write_table(pa.Table.from_pylist(rows_by_cat[cat], schema=schema), cdir / "train-00000-of-00001.parquet", compression="zstd")

    # Domain-interleaved + block-shuffled mix_train so every GRPO batch sees ~1:1:1 domains.
    mix_rows: list[dict] = []
    max_len = max(len(rows_by_cat[c]) for c in CATEGORIES)
    for i in range(max_len):
        triplet = [rows_by_cat[c][i] for c in CATEGORIES if i < len(rows_by_cat[c])]
        rng.shuffle(triplet)
        mix_rows.extend(triplet)

    mdir = args.out_root / "mix_train"
    mdir.mkdir(parents=True, exist_ok=True)
    for old in mdir.glob("train-*.parquet"):
        old.unlink()
    pq.write_table(pa.Table.from_pylist(mix_rows, schema=schema), mdir / "train-00000-of-00001.parquet", compression="zstd")

    src_val = args.src_dir.parent / "mix_val"
    dst_val = args.out_root / "mix_val"
    if src_val.is_dir() and not dst_val.exists() and not dst_val.is_symlink():
        dst_val.symlink_to(os.path.relpath(src_val, args.out_root))

    manifest = {
        "purpose": (
            "1:1:1 balanced 3-domain pure-keep RL dataset for standard GRPO (0 < acc < 1 only)"
            if args.keep_only
            else "1:1:1 balanced 3-domain Mix RL dataset for GRPO + Dynamic Sampling (drops 4/4 all_correct, keeps active nz_var + hard 0/4 all_wrong)"
        ),
        "keep_only": args.keep_only,
        "source_rs_jsonl": str(args.rs_jsonl),
        "source_mix_dir": str(args.src_dir),
        "seed": args.seed,
        "max_pixels": args.max_pixels,
        "total_mix_train": len(mix_rows),
        "per_category": cat_stats,
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {len(mix_rows)} rows to {args.out_root} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
