#!/usr/bin/env python3
"""Download zlab-princeton/Vero-600k by its 6 original categories and convert
into streaming, sharded verl-format parquet files.

Examples:
  # 1) Download & convert all 6 categories (requires active HF network/proxy):
  bash /home/zfs01/xiangch/verl/cluster_env/run.sh \
    python /home/zfs01/xiangch/verl/dataset/prepare_vero_by_category.py --download

  # 2) Download & convert selected categories only:
  bash /home/zfs01/xiangch/verl/cluster_env/run.sh \
    python /home/zfs01/xiangch/verl/dataset/prepare_vero_by_category.py \
    --download --categories stem counting_grounding_search spatial_action captioning_IF

  # 3) Convert already-downloaded raw parquet files only (offline):
  bash /home/zfs01/xiangch/verl/cluster_env/run.sh \
    python /home/zfs01/xiangch/verl/dataset/prepare_vero_by_category.py --convert-only
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPO = "zlab-princeton/Vero-600k"
VERO_REV = "a7ee5f0ecd80d91ef5fefebf7694ecc0d2c6c34a"
VERO_ROOT = Path("/home/zfs01/xiangch/datasets/train/Vero-600k")
OUT_ROOT = VERO_ROOT / "verl_by_category"

ALL_CATEGORIES = (
    "captioning_IF",
    "chart_ocr",
    "counting_grounding_search",
    "knowledge_recognition",
    "spatial_action",
    "stem",
)

VERL_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("data_source", pa.string()),
        (
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        ("role", pa.string()),
                        ("content", pa.string()),
                    ]
                )
            ),
        ),
        ("ability", pa.string()),
        (
            "reward_model",
            pa.struct(
                [
                    ("style", pa.string()),
                    ("ground_truth", pa.string()),
                ]
            ),
        ),
        (
            "extra_info",
            pa.struct(
                [
                    ("split", pa.string()),
                    ("index", pa.int64()),
                    ("domain", pa.string()),
                    ("answer", pa.string()),
                    ("question", pa.string()),
                    ("reward_type", pa.string()),
                    ("tolerance", pa.float64()),
                    ("vero_config", pa.string()),
                    ("vero_category", pa.string()),
                ]
            ),
        ),
        (
            "images",
            pa.list_(
                pa.struct(
                    [
                        ("bytes", pa.binary()),
                        ("path", pa.string()),
                    ]
                )
            ),
        ),
    ]
)


def parse_readme_configs(readme_path: Path) -> dict[str, list[str]]:
    text = readme_path.read_text(encoding="utf-8")
    front = text.split("---", 2)[1]
    meta = yaml.safe_load(front)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for item in meta["dataset_info"]:
        cfg = item["config_name"]
        cat = cfg.split("-", 1)[0]
        by_cat[cat].append(cfg)
    return {cat: sorted(cfgs) for cat, cfgs in by_cat.items()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_repo_files(endpoint: str, rev: str) -> list[dict]:
    url = f"{endpoint.rstrip('/')}/api/datasets/{REPO}/revision/{rev}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "vero-prepare/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = json.load(resp)
    return info.get("siblings", [])


def download_one(job: tuple[str, str, str | None, int | None]) -> dict:
    rfilename, url, expected_sha, expected_size = job
    dest = VERO_ROOT / rfilename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_size is None or dest.stat().st_size == expected_size:
            if not expected_sha or sha256_file(dest) == expected_sha:
                print(f"[SKIP] {rfilename}", flush=True)
                return {"path": rfilename, "bytes": dest.stat().st_size, "status": "reused"}
    partial = dest.with_name(dest.name + ".partial")
    print(f"[DOWN] {rfilename}", flush=True)
    cmd = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
        "--silent",
        "--show-error",
        "-C",
        "-",
        "--output",
        str(partial),
        f"{url}?download=true",
    ]
    subprocess.run(cmd, check=True)
    if expected_sha:
        actual = sha256_file(partial)
        if actual != expected_sha:
            partial.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {rfilename}: got {actual}, expected {expected_sha}")
    partial.replace(dest)
    print(f"[DONE] {rfilename} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return {"path": rfilename, "bytes": dest.stat().st_size, "status": "downloaded"}


def download_configs(configs: list[str], endpoint: str, workers: int) -> None:
    wanted_prefixes = tuple(cfg + "/" for cfg in configs)
    print(f"Fetching file list from {endpoint} (rev={VERO_REV})...", flush=True)
    siblings = fetch_repo_files(endpoint, VERO_REV)
    jobs = []
    for entry in siblings:
        rfilename = entry["rfilename"]
        if rfilename.startswith(wanted_prefixes) and rfilename.endswith(".parquet"):
            lfs = entry.get("lfs") or {}
            url = f"{endpoint.rstrip('/')}/datasets/{REPO}/resolve/{VERO_REV}/{rfilename}"
            jobs.append((rfilename, url, lfs.get("sha256"), lfs.get("size") or entry.get("size")))
    print(f"Found {len(jobs)} parquet files for {len(configs)} configs: {configs}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(download_one, jobs))
    reused = sum(1 for r in results if r["status"] == "reused")
    downloaded = sum(1 for r in results if r["status"] == "downloaded")
    print(f"Download summary: {downloaded} downloaded, {reused} reused.", flush=True)


def convert_row(row: dict, config: str, category: str) -> dict:
    image = row.get("image")
    if not image or not image.get("bytes"):
        raise ValueError(f"Missing image bytes in {config}: id={row.get('id')}")
    prompt = row["prompt"]
    if isinstance(prompt, dict):
        prompt = [
            {"role": str(r), "content": str(c)}
            for r, c in zip(prompt["role"], prompt["content"], strict=True)
        ]
    else:
        prompt = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]

    rm = row["reward_model"]
    extra = dict(row["extra_info"] or {})
    tolerance = extra.get("tolerance")
    if tolerance is not None:
        tolerance = float(tolerance)
    index_val = extra.get("index")
    if index_val is not None:
        index_val = int(index_val)

    return {
        "id": str(row["id"]),
        "data_source": str(row["data_source"]),
        "prompt": prompt,
        "ability": str(row.get("ability") or category),
        "reward_model": {
            "style": str(rm.get("style", "rule")),
            "ground_truth": "" if rm.get("ground_truth") is None else str(rm["ground_truth"]),
        },
        "extra_info": {
            "split": "" if extra.get("split") is None else str(extra["split"]),
            "index": index_val,
            "domain": "" if extra.get("domain") is None else str(extra["domain"]),
            "answer": "" if extra.get("answer") is None else str(extra["answer"]),
            "question": "" if extra.get("question") is None else str(extra["question"]),
            "reward_type": "" if extra.get("reward_type") is None else str(extra["reward_type"]),
            "tolerance": tolerance,
            "vero_config": config,
            "vero_category": category,
        },
        "images": [{"bytes": image["bytes"], "path": None}],
    }


def has_nonempty_if_instructions(row: dict) -> bool:
    rt = str((row.get("extra_info") or {}).get("reward_type") or "").strip().lower()
    if rt not in {"instruction_following", "instruction_following_llm_judge"}:
        return True
    gt = (row.get("reward_model") or {}).get("ground_truth")
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except Exception:
            return False
    if not isinstance(gt, dict):
        return False
    insts = gt.get("instructions")
    return isinstance(insts, list) and len(insts) > 0


def convert_category_split(
    category: str,
    configs: list[str],
    split: str,
    out_dir: Path,
    shard_bytes: int,
    batch_size: int,
    filter_empty_if: bool = False,
) -> dict:
    raw_files: list[tuple[str, Path]] = []
    present_configs: list[str] = []
    missing_configs: list[str] = []
    for cfg in configs:
        cfg_dir = VERO_ROOT / cfg
        files = sorted(cfg_dir.glob(f"{split}-*.parquet")) if cfg_dir.is_dir() else []
        if files:
            present_configs.append(cfg)
            for f in files:
                raw_files.append((cfg, f))
        else:
            missing_configs.append(cfg)

    if not raw_files:
        return {
            "rows": 0,
            "dropped_empty_if": 0,
            "shards": [],
            "present_configs": [],
            "missing_configs": missing_configs,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shards for this split before rewriting.
    for old in out_dir.glob(f"{split}-*.parquet"):
        old.unlink()
    for old in out_dir.glob(f"{split}-*.partial"):
        old.unlink()

    shard_idx = 0
    writer = None
    current_partial: Path | None = None
    current_bytes = 0
    total_rows = 0
    dropped_empty_if = 0
    shard_paths: list[Path] = []
    per_config_rows: dict[str, int] = defaultdict(int)

    def open_next_shard():
        nonlocal shard_idx, writer, current_partial, current_bytes
        if writer is not None:
            writer.close()
            assert current_partial is not None
            final_tmp = out_dir / f"{split}-tmp-{shard_idx:05d}.parquet"
            current_partial.replace(final_tmp)
            shard_paths.append(final_tmp)
            shard_idx += 1
        current_partial = out_dir / f"{split}-tmp-{shard_idx:05d}.partial"
        writer = pq.ParquetWriter(current_partial, VERL_SCHEMA, compression="zstd")
        current_bytes = 0

    open_next_shard()
    t0 = time.time()
    for cfg, path in raw_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size):
            converted = []
            for r in batch.to_pylist():
                if filter_empty_if and not has_nonempty_if_instructions(r):
                    dropped_empty_if += 1
                    continue
                converted.append(convert_row(r, cfg, category))
            if not converted:
                continue
            table = pa.Table.from_pylist(converted, schema=VERL_SCHEMA)
            assert writer is not None
            writer.write_table(table)
            batch_img_bytes = sum(len(r["images"][0]["bytes"]) for r in converted)
            current_bytes += batch_img_bytes
            n = len(converted)
            total_rows += n
            per_config_rows[cfg] += n
            if current_bytes >= shard_bytes:
                open_next_shard()
        print(
            f"  [{category}/{split}] finished {cfg}/{path.name} "
            f"(cumulative rows={total_rows}, dropped_empty_if={dropped_empty_if}, elapsed={time.time() - t0:.1f}s)",
            flush=True,
        )

    if writer is not None:
        writer.close()
        assert current_partial is not None
        if current_partial.exists() and current_partial.stat().st_size > 0 and (current_bytes > 0 or not shard_paths):
            final_tmp = out_dir / f"{split}-tmp-{shard_idx:05d}.parquet"
            current_partial.replace(final_tmp)
            shard_paths.append(final_tmp)
        else:
            current_partial.unlink(missing_ok=True)

    # Rename shards to standard HuggingFace/verl naming: split-00000-of-NNNNN.parquet
    final_shards = []
    num_shards = len(shard_paths)
    for i, tmp_path in enumerate(shard_paths):
        final_path = out_dir / f"{split}-{i:05d}-of-{num_shards:05d}.parquet"
        tmp_path.replace(final_path)
        final_shards.append(
            {
                "file": final_path.name,
                "path": str(final_path),
                "bytes": final_path.stat().st_size,
                "rows": pq.ParquetFile(final_path).metadata.num_rows,
            }
        )

    return {
        "rows": total_rows,
        "dropped_empty_if": dropped_empty_if,
        "num_shards": num_shards,
        "shards": final_shards,
        "present_configs": present_configs,
        "missing_configs": missing_configs,
        "per_config_rows": dict(per_config_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & convert Vero-600k to verl parquet by category.")
    parser.add_argument("--download", action="store_true", help="Download raw Vero-600k parquet files first.")
    parser.add_argument("--convert-only", action="store_true", help="Convert locally downloaded raw files only.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(ALL_CATEGORIES),
        choices=list(ALL_CATEGORIES),
        help="Original Vero-600k categories to process (ignored when --configs is set).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Specific Vero-600k config names to download/convert (grouped by their original category).",
    )
    parser.add_argument(
        "--filter-empty-if",
        action="store_true",
        help="Drop instruction-following rows whose ground_truth JSON has an empty instructions list.",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="Hugging Face endpoint URL (e.g. https://huggingface.co or https://hf-mirror.com).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel download workers.")
    parser.add_argument(
        "--shard-gb",
        type=float,
        default=2.0,
        help="Approx uncompressed image bytes per output parquet shard (default: 2.0 GB).",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Streaming arrow batch size.")
    args = parser.parse_args()

    if not args.download and not args.convert_only:
        parser.error("Specify either --download or --convert-only.")

    by_cat = parse_readme_configs(VERO_ROOT / "README.md")
    all_valid_configs = {c for cfgs in by_cat.values() for c in cfgs}
    if args.configs:
        unknown = [c for c in args.configs if c not in all_valid_configs]
        if unknown:
            parser.error(f"Unknown Vero-600k config(s): {unknown}")
        selected_by_cat: dict[str, list[str]] = defaultdict(list)
        for c in args.configs:
            selected_by_cat[c.split("-", 1)[0]].append(c)
        selected_configs = list(args.configs)
    else:
        selected_by_cat = {cat: by_cat.get(cat, []) for cat in args.categories}
        selected_configs = [c for cat in args.categories for c in selected_by_cat[cat]]

    if args.download:
        download_configs(selected_configs, args.endpoint, args.workers)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"repo": REPO, "revision": VERO_REV, "categories": {}}

    shard_bytes = int(args.shard_gb * 1024 * 1024 * 1024)
    for cat, configs in sorted(selected_by_cat.items()):
        print(f"=== Converting category: {cat} ({len(configs)} selected configs: {configs}) ===", flush=True)
        cat_dir = OUT_ROOT / cat
        train_info = convert_category_split(
            cat, configs, "train", cat_dir, shard_bytes, args.batch_size, filter_empty_if=args.filter_empty_if
        )
        val_info = convert_category_split(
            cat, configs, "val", cat_dir, shard_bytes, args.batch_size, filter_empty_if=args.filter_empty_if
        )
        manifest["categories"][cat] = {
            "selected_configs": configs,
            "filter_empty_if": args.filter_empty_if,
            "train": train_info,
            "val": val_info,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"=== Done {cat}: train={train_info['rows']} rows ({len(train_info['shards'])} shards, dropped_empty_if={train_info['dropped_empty_if']}), "
            f"val={val_info['rows']} rows ({len(val_info['shards'])} shards, dropped_empty_if={val_info['dropped_empty_if']}) ===",
            flush=True,
        )

    print(f"Manifest saved to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
