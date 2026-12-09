#!/usr/bin/env python3
"""Use all downloaded WeMath rows for training; reserve MathVision for eval.

uv run --python 3.12 --with pyarrow --with pillow dataset/prepare_multimodal_eval.py
"""
import concurrent.futures
import hashlib
import io
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from prepare_opd_data import ROOT, TRAIN_ROOT, EVAL_ROOT, CONFIGS, digest, download

MATHVISION_REV = "2837ddb3f13abaf6b3997c12d80753e5470bd46a"
SYSTEM_PROMPT = (
    "Solve the following mathematics problem, analyzing the accompanying "
    "image. If answer options are provided, choose the single best one. "
    "Reason step by step, then on the final line output ONLY your answer "
    "in the form:\nANSWER: <your final answer>"
)


def normalized_question(question):
    return " ".join(re.sub(r"<image\d*>", "", question).split())


def main():
    files = [
        ("README.md", None), ("eval.yaml", None),
        ("data/test-00000-of-00001-3532b8d3f1b4047a.parquet",
         "bcb3078a77bd6ee0e4e22135d53b9a48604fcd1b62dec69e279e812ba4dd7d37"),
        ("data/testmini-00000-of-00001-f8ff70fcb2f29b1d.parquet",
         "303b551466029f694b201ed61d9115bc9cff370006e8908cbe85c0495e79e76d"),
    ]
    base = f"https://huggingface.co/datasets/MathLLMs/MathVision/resolve/{MATHVISION_REV}/"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(download, [("MathVision/" + p, base + p, h) for p, h in files]))

    train_image_hashes, train_questions = set(), set()
    generated = []
    combined = []
    training_counts = {}
    for config in CONFIGS:
        source = TRAIN_ROOT / "Vero-600k" / "verl" / config
        table = pa.concat_tables([pq.read_table(source / "train.parquet"),
                                  pq.read_table(source / "val.parquet")])
        pq.write_table(table, source / "train_all.parquet", compression="zstd")
        combined.append(table)
        training_counts[config] = len(table)
        for batch in table.to_batches(max_chunksize=64):
            for row in batch.to_pylist():
                train_image_hashes.add(hashlib.sha256(row["images"][0]["bytes"]).hexdigest())
                train_questions.add(normalized_question(row["extra_info"]["question"]))
    merged = pa.concat_tables(combined)
    pq.write_table(merged, TRAIN_ROOT / "Vero-600k/verl/train_all.parquet", compression="zstd")
    training_counts["total"] = len(merged)
    del merged, combined, table

    overlap_report = {}
    ids = {}
    for split in ("test", "testmini"):
        raw_files = sorted((EVAL_ROOT / "MathVision/data").glob(split + "-*.parquet"))
        rows, image_matches, question_matches = [], [], []
        for file in raw_files:
            for raw in pq.read_table(file).to_pylist():
                image = raw["decoded_image"]
                if not image or not image.get("bytes"):
                    raise ValueError(f"Missing MathVision image: {raw['id']}")
                with Image.open(io.BytesIO(image["bytes"])) as im:
                    im.verify()
                if hashlib.sha256(image["bytes"]).hexdigest() in train_image_hashes:
                    image_matches.append(raw["id"])
                if normalized_question(raw["question"]) in train_questions:
                    question_matches.append(raw["id"])
                options = raw["options"] or []
                # MathVision embeds a single combined image, while its original
                # question may contain numbered references to multiple figures.
                question = "<image>\n" + re.sub(r"<image\d*>", "", raw["question"]).strip()
                if options:
                    question += "\n" + "\n".join(f"{chr(65+i)}. {text}" for i, text in enumerate(options))
                # Some choices reference subfigures with numbered image tags too.
                question = re.sub(r"<image\d+>", "", question)
                if not raw["answer"]:
                    raise ValueError(f"Missing MathVision answer: {raw['id']}")
                rows.append({
                    "id": raw["id"], "data_source": "MathVision", "ability": "math",
                    "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": question}],
                    "images": [{"bytes": image["bytes"], "path": None}],
                    "reward_model": {"style": "rule", "ground_truth": raw["answer"]},
                    "extra_info": {"split": split, "question": raw["question"],
                                   "options": options, "answer": raw["answer"],
                                   "solution": raw["solution"], "level": raw["level"],
                                   "subject": raw["subject"], "image_path": raw["image"],
                                   "reward_type": "multiple_choice" if options else "math_answer",
                                   "answer_format": "ANSWER: <your final answer>"},
                })
        if not rows:
            raise ValueError(f"No MathVision rows: {split}")
        ids[split] = {r["id"] for r in rows}
        output = EVAL_ROOT / "MathVision/verl" / f"{split}.parquet"
        output.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), output, compression="zstd")
        overlap_report[split] = {"rows": len(rows), "exact_image_matches": image_matches,
                                 "normalized_question_matches": question_matches}
        print("MathVision", split, overlap_report[split], flush=True)

    for p in sorted((TRAIN_ROOT / "Vero-600k/verl").rglob("train_all.parquet")) + sorted((EVAL_ROOT / "MathVision/verl").glob("*.parquet")):
        generated.append({"path": str(p), "bytes": p.stat().st_size,
                          "sha256": digest(p), "rows": pq.read_metadata(p).num_rows})
    report = {
        "training_scope": "All downloaded WeMath standard/pro rows, including upstream train and val; not all 59 Vero configs.",
        "training_counts": training_counts,
        "MathLLMs/MathVision_revision": MATHVISION_REV,
        "downloaded": downloaded, "generated": generated,
        "train_eval_overlap": overlap_report,
        "testmini_ids_in_test": len(ids["testmini"] & ids["test"]),
        "overlap_check_limit": "Exact embedded image byte SHA256 and whitespace-normalized question without image tags; no semantic or decoded-pixel comparison; only downloaded WeMath checked.",
    }
    (ROOT / "multimodal_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(training_counts), flush=True)


if __name__ == "__main__":
    main()
