#!/usr/bin/env python3
"""Download pinned OPD data and validate/convert the WeMath Vero subset.

Run with: uv run --python 3.12 --with pyarrow --with pillow prepare_opd_data.py
"""
import concurrent.futures
import hashlib
import io
import json
import subprocess
import time
import urllib.request
import warnings
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
TRAIN_ROOT = Path('/home/zfs01/xiangch/datasets/train')
EVAL_ROOT = Path('/home/zfs01/xiangch/datasets/eval')


def data_path(relative):
    path = Path(relative)
    if path.parts[:2] == ('Rethinking-OPD', 'test_data'):
        return EVAL_ROOT / path
    if path.parts[0] in ('Rethinking-OPD', 'Vero-600k'):
        return TRAIN_ROOT / path
    return EVAL_ROOT / path

OPD_REV = "ac26e38d6f1572eb027597b48a9f4e01f6915ef8"
VERO_REV = "a7ee5f0ecd80d91ef5fefebf7694ecc0d2c6c34a"
SFT_REV = "446c66461ccc04fa74cb2dfe2f645ecb9ce7d694"
CONFIGS = ("stem-wemath20_standard", "stem-wemath20_pro")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(job):
    relative, url, expected = job
    dest = data_path(relative)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (not expected or digest(dest) == expected):
        print("Reusing", relative, flush=True)
    else:
        partial = dest.with_name(dest.name + ".partial")
        print("Downloading", relative, flush=True)
        # A unique query avoids expired signed redirects in intermediate caches.
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "5", "--retry-all-errors",
            "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
            "--silent", "--show-error", "--output", str(partial),
            url + "?download=true&opd_download=" + str(time.time_ns()),
        ], check=True)
        if expected and digest(partial) != expected:
            raise ValueError(f"SHA256 mismatch: {relative}")
        partial.replace(dest)
    result = {"path": relative, "source_url": url, "bytes": dest.stat().st_size,
              "sha256": digest(dest)}
    if dest.suffix == ".parquet":
        table = pq.read_table(dest)
        result.update(rows=len(table), columns=table.column_names)
    elif dest.suffix == ".jsonl":
        rows = 0
        with dest.open() as f:
            for line in f:
                json.loads(line)
                rows += 1
        result["rows"] = rows
    print("Verified", relative, result.get("rows", ""), flush=True)
    return result


def jobs():
    # The published processed prompts are sufficient for the OPD runs; avoid
    # downloading all 1.2M OpenThoughts conversations or raw DeepMath solutions.
    files = ["datasets/" + name for name in (
        "dapo-math-17k.parquet", "dapo-math-17k-processed.parquet",
        "OpenThoughts3_opd.parquet", "DeepMath_deduped.parquet",
    )]
    files += [f"scripts/val/data/{name}/test.parquet" for name in (
        "AIME24", "AIME25", "AMC23", "BRUMO25", "CMIMC25", "HMMT25",
        "MATH-500", "Minerva", "Olympiad-Bench",
    )]
    files += ["README.md", "scripts/infer/dedup_deepmath.py",
              "scripts/val/eval/gen_vllm.py", "on_policy_distillation.sh"]
    for file in files:
        local = file.removeprefix("datasets/")
        if file.startswith("scripts/val/data/"):
            local = "test_data/" + file.removeprefix("scripts/val/data/")
        elif not file.startswith("datasets/"):
            local = "upstream/" + file
        yield ("Rethinking-OPD/" + local,
               f"https://raw.githubusercontent.com/Thinking-Space/Rethinking-OPD/{OPD_REV}/{file}", None)
    repo = "zlab-princeton/Vero-600k"
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/revision/{VERO_REV}?blobs=true") as f:
        info = json.load(f)
    for file in info["siblings"]:
        name = file["rfilename"]
        if name == "README.md" or name.startswith(tuple(c + "/" for c in CONFIGS)):
            yield ("Vero-600k/" + name,
                   f"https://huggingface.co/datasets/{repo}/resolve/{VERO_REV}/{name}",
                   file.get("lfs", {}).get("sha256"))
    repo = "Thinking-Space/OpenThought3-Qwen3-4B"
    for name, sha in [("README.md", None), ("data/train.jsonl", "9c482e9518c527d5bfdf9d19a9195bbd472518fa24fa1935f22c32e7671aebbb")]:
        yield ("Rethinking-OPD/OpenThought3-Qwen3-4B/" + name,
               f"https://huggingface.co/datasets/{repo}/resolve/{SFT_REV}/{name}", sha)


def convert_vero():
    report = {}
    combined = {"train": [], "val": []}
    clean_tables = []
    val_images, val_questions = set(), set()
    for config in CONFIGS:
        for file in sorted((TRAIN_ROOT / "Vero-600k" / config).glob("val-*.parquet")):
            for row in pq.read_table(file).to_pylist():
                val_images.add(hashlib.sha256(row["image"]["bytes"]).hexdigest())
                val_questions.add(" ".join(row["extra_info"]["question"].split()))
    keys = {"train": set(), "val": set()}
    image_keys = {"train": set(), "val": set()}
    question_keys = {"train": set(), "val": set()}
    verified_images = set()
    large_images = []
    largest_image = {"pixels": 0}
    for config in CONFIGS:
        report[config] = {}
        for split in ("train", "val"):
            rows = []
            clean_mask = []
            files = sorted((TRAIN_ROOT / "Vero-600k" / config).glob(split + "-*.parquet"))
            if not files:
                raise ValueError(f"No files for {config}/{split}")
            for file in files:
                for row in pq.read_table(file).to_pylist():
                    image = row.pop("image")
                    if not image or not image.get("bytes"):
                        raise ValueError(f"Missing embedded image: {row['id']}")
                    image_sha = hashlib.sha256(image["bytes"]).hexdigest()
                    if image_sha not in verified_images:
                        with warnings.catch_warnings(record=True):
                            with Image.open(io.BytesIO(image["bytes"])) as im:
                                dimensions = {"id": row["id"], "width": im.width,
                                              "height": im.height, "pixels": im.width * im.height}
                                if dimensions["pixels"] > largest_image["pixels"]:
                                    largest_image = dimensions
                                if dimensions["pixels"] > Image.MAX_IMAGE_PIXELS:
                                    large_images.append(dimensions)
                                im.verify()
                        verified_images.add(image_sha)
                    prompt = row["prompt"]
                    if isinstance(prompt, dict):
                        prompt = [{"role": r, "content": c} for r, c in
                                  zip(prompt["role"], prompt["content"], strict=True)]
                    assert sum(m["content"].count("<image>") for m in prompt) == 1
                    assert row["reward_model"]["ground_truth"]
                    row["prompt"] = prompt
                    row["images"] = [{"bytes": image["bytes"], "path": None}]
                    row["extra_info"]["vero_config"] = config
                    question = row["extra_info"].get("question") or prompt[0]["content"]
                    normalized = " ".join(question.split())
                    keys[split].add((normalized, image_sha))
                    image_keys[split].add(image_sha)
                    question_keys[split].add(normalized)
                    rows.append(row)
                    clean_mask.append(image_sha not in val_images and normalized not in val_questions)
            table = pa.Table.from_pylist(rows)
            dest = TRAIN_ROOT / "Vero-600k" / "verl" / config / f"{split}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, dest, compression="zstd")
            combined[split].append(table)
            report[config][split] = len(rows)
            if split == "train":
                clean = table.filter(pa.array(clean_mask))
                pq.write_table(clean, dest.with_name("train_clean.parquet"), compression="zstd")
                clean_tables.append(clean)
                report[config]["train_clean"] = len(clean)
                report[config]["train_removed_for_val_overlap"] = len(table) - len(clean)
            print("Converted", config, split, len(rows), flush=True)
    for split, tables in combined.items():
        dest = TRAIN_ROOT / "Vero-600k" / "verl" / f"{split}.parquet"
        pq.write_table(pa.concat_tables(tables), dest, compression="zstd")
    report["combined"] = {split: sum(len(t) for t in tables) for split, tables in combined.items()}
    pq.write_table(pa.concat_tables(clean_tables), TRAIN_ROOT / "Vero-600k" / "verl" / "train_clean.parquet", compression="zstd")
    report["combined"]["train_clean"] = sum(len(t) for t in clean_tables)
    report["cleaning_rule"] = "Exclude training rows with image SHA256 OR whitespace-normalized question present in either validation config. Original splits preserved."
    report["train_val_overlap"] = {
        "question_and_image": len(keys["train"] & keys["val"]),
        "image": len(image_keys["train"] & image_keys["val"]),
        "normalized_question": len(question_keys["train"] & question_keys["val"]),
    }
    report["verified_unique_images"] = len(verified_images)
    report["largest_image"] = largest_image
    report["unique_images_exceeding_pillow_warning_threshold"] = len(large_images)
    return report


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        downloaded = list(pool.map(download, jobs()))
    report = convert_vero()
    generated = []
    for dest in sorted((TRAIN_ROOT / "Vero-600k" / "verl").rglob("*.parquet")):
        generated.append({"path": str(dest), "bytes": dest.stat().st_size,
                          "rows": pq.read_metadata(dest).num_rows, "sha256": digest(dest)})
    manifest = {"revisions": {"Thinking-Space/Rethinking-OPD": OPD_REV,
                              "zlab-princeton/Vero-600k": VERO_REV,
                              "Thinking-Space/OpenThought3-Qwen3-4B": SFT_REV},
                "downloaded": downloaded, "generated": generated, "vero_validation": report}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
