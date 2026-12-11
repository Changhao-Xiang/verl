#!/usr/bin/env python3
"""Build verl-compatible validation parquets for 3 OOD benchmarks:
- ZoomBench (845 rows: 621 mcq + 224 blank) -> data_source='eval_zoombench'
- MathVision testmini (304 rows: 190 MC + 114 open) -> data_source='eval_mathvision_testmini'
- MM-IFEval-500-lite rule-verifiable main split (264 rows: 79 P-Level + 185 C-Level rule_based)
  -> data_source='eval_mm_ifeval_p' (79) and 'eval_mm_ifeval_c_rule' (185)

Uses the exact Arrow schema of `verl_3domain_vero/mix_val` so `RLHFDataset` can
concatenate `mix_val` and all OOD eval parquets cleanly without schema conflicts.
Images are capped at `<= 16,777,216` px JPEG (matching Qwen3.5's `mm_processor_kwargs.longest_edge`).
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = 300_000_000

_THIS_DIR = Path(__file__).resolve().parent
_DATA_ROOT = Path(os.environ.get("VERL_DATA_ROOT", "/home/zfs01/xiangch/datasets"))
_SCHEMA_SRC_DEFAULT = _DATA_ROOT / "train/Vero-600k/verl_3domain_vero/mix_val/val-00000-of-00001.parquet"
_OUT_DIR_DEFAULT = _DATA_ROOT / "eval/verl_val_ood_3domain"


def load_system_prompt() -> str:
    return (_THIS_DIR / "vero_system_prompt.txt").read_text(encoding="utf-8").strip()


def resize_image_obj(img_obj: Any, max_pixels: int = 16777216) -> bytes:
    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
        raw = img_obj["bytes"]
        im = Image.open(io.BytesIO(raw))
    elif isinstance(img_obj, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img_obj))
    elif isinstance(img_obj, Image.Image):
        im = img_obj
    elif isinstance(img_obj, str):
        if os.path.isfile(img_obj):
            im = Image.open(img_obj)
        else:
            b64 = img_obj.split(",", 1)[-1] if img_obj.startswith("data:image") else img_obj
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
    else:
        raise ValueError(f"Unsupported image object type: {type(img_obj)}")

    with im:
        im = im.convert("RGB")
        if im.width * im.height > max_pixels:
            scale = math.sqrt(max_pixels / (im.width * im.height))
            new_w = max(16, int(im.width * scale))
            new_h = max(16, int(im.height * scale))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def make_row(
    *,
    row_id: str,
    data_source: str,
    user_text: str,
    system_prompt: str | None,
    ability: str,
    ground_truth: str,
    extra_answer: str,
    reward_type: str,
    domain: str,
    vero_config: str,
    vero_category: str,
    index: int,
    image_bytes: bytes,
) -> dict[str, Any]:
    prompt: list[dict[str, str]] = []
    if system_prompt:
        prompt.append({"role": "system", "content": system_prompt})
    user_content = user_text if "<image>" in user_text else f"<image>\n{user_text}"
    prompt.append({"role": "user", "content": user_content})

    return {
        "id": row_id,
        "data_source": data_source,
        "prompt": prompt,
        "ability": ability,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": "val",
            "index": int(index),
            "domain": domain,
            "answer": extra_answer,
            "question": user_content,
            "reward_type": reward_type,
            "tolerance": None,
            "vero_config": vero_config,
            "vero_category": vero_category,
        },
        "images": [{"bytes": image_bytes, "path": None}],
    }


def build_zoombench(eval_root: Path, system_prompt: str, max_pixels: int) -> list[dict[str, Any]]:
    files = sorted(glob.glob(str(eval_root / "ZoomBench/data/*.parquet")))
    assert files, f"No ZoomBench parquet under {eval_root / 'ZoomBench/data'}"
    rows: list[dict[str, Any]] = []
    idx = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        # Read only needed columns (skip crop_image) in small batches to keep RAM low.
        for batch in pf.iter_batches(batch_size=32, columns=["id", "query", "response", "question_type", "image"]):
            for doc in batch.to_pylist():
                q = str(doc["query"]).strip()
                qtype = str(doc.get("question_type") or "").strip().lower()
                if qtype == "mcq":
                    user_text = f"{q}\n\nPut the final option letter inside \\boxed{{}}."
                    reward_type = "eval_zoombench_mcq"
                else:
                    user_text = f"{q}\n\nPut your concise final answer inside \\boxed{{}}."
                    reward_type = "eval_zoombench_blank"
                gt = str(doc["response"]).strip()
                img_bytes = resize_image_obj(doc["image"], max_pixels=max_pixels)
                rows.append(
                    make_row(
                        row_id=f"zoombench_{doc.get('id', idx)}",
                        data_source="eval_zoombench",
                        user_text=user_text,
                        system_prompt=system_prompt,
                        ability="perception",
                        ground_truth=gt,
                        extra_answer=gt,
                        reward_type=reward_type,
                        domain="perception",
                        vero_config="eval-zoombench",
                        vero_category="counting_grounding_search",
                        index=idx,
                        image_bytes=img_bytes,
                    )
                )
                idx += 1
                if idx % 200 == 0:
                    print(f"  [ZoomBench] processed {idx} rows", flush=True)
    return rows


def build_mathvision(eval_root: Path, system_prompt: str, max_pixels: int) -> list[dict[str, Any]]:
    files = sorted(glob.glob(str(eval_root / "MathVision/data/testmini-*.parquet")))
    assert files, f"No MathVision testmini parquet under {eval_root / 'MathVision/data'}"
    rows: list[dict[str, Any]] = []
    idx = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=64, columns=["id", "question", "options", "answer", "decoded_image"]):
            for doc in batch.to_pylist():
                q = re.sub(r"<image\d*>", "", str(doc["question"])).strip()
                options = [str(o) for o in (doc.get("options") or [])]
                if options:
                    opts_txt = "\n".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options))
                    user_text = f"{q}\n\nOptions:\n{opts_txt}\n\nPut the final option letter inside \\boxed{{}}."
                else:
                    user_text = f"{q}\n\nPut your final answer inside \\boxed{{}}."
                gt = str(doc["answer"]).strip()
                extra_payload = json.dumps({"target": gt, "options": options}, ensure_ascii=False)
                img_bytes = resize_image_obj(doc["decoded_image"], max_pixels=max_pixels)
                rows.append(
                    make_row(
                        row_id=f"mathvision_testmini_{doc.get('id', idx)}",
                        data_source="eval_mathvision_testmini",
                        user_text=user_text,
                        system_prompt=system_prompt,
                        ability="stem",
                        ground_truth=gt,
                        extra_answer=extra_payload,
                        reward_type="eval_mathvision",
                        domain="stem",
                        vero_config="eval-mathvision_testmini",
                        vero_category="stem",
                        index=idx,
                        image_bytes=img_bytes,
                    )
                )
                idx += 1
    return rows


def build_mm_ifeval(eval_root: Path, max_pixels: int) -> list[dict[str, Any]]:
    files = sorted(glob.glob(str(eval_root / "MM-IFEval-500-lite/data/mmifeval_qwen3_zs/*.parquet")))
    assert files, f"No MM-IFEval-500-lite parquet under {eval_root / 'MM-IFEval-500-lite'}"
    rows: list[dict[str, Any]] = []
    skipped = Counter()
    idx = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(
            batch_size=64, columns=["index", "id", "tag", "infer_type", "question", "answer", "constraints", "image"]
        ):
            for doc in batch.to_pylist():
                infer_type = str(doc.get("infer_type") or "")
                tag = str(doc.get("tag") or "")
                if infer_type != "main":
                    skipped[f"non_main:{infer_type}"] += 1
                    continue

                q = str(doc["question"]).strip()
                if tag == "P-Level":
                    raw_ans = doc.get("answer")
                    gt_str = raw_ans if isinstance(raw_ans, str) else json.dumps(raw_ans, ensure_ascii=False)
                    extra_payload = json.dumps({"answer": raw_ans}, ensure_ascii=False)
                    data_source = "eval_mm_ifeval_p"
                    reward_type = "eval_mm_ifeval_p"
                else:
                    raw_cons = doc.get("constraints")
                    try:
                        parsed_cons = json.loads(raw_cons) if isinstance(raw_cons, str) else raw_cons
                    except Exception:
                        parsed_cons = []
                    rb_cons = [
                        c
                        for c in (parsed_cons or [])
                        if isinstance(c, dict) and (c.get("judge") or {}).get("method") == "rule_based"
                    ]
                    if not rb_cons:
                        skipped["c_level_llm_judge_only"] += 1
                        continue
                    gt_str = f"rule_based:{len(rb_cons)}"
                    extra_payload = json.dumps({"constraints": rb_cons}, ensure_ascii=False)
                    data_source = "eval_mm_ifeval_c_rule"
                    reward_type = "eval_mm_ifeval_c"

                img_bytes = resize_image_obj(doc["image"], max_pixels=max_pixels)
                # No \boxed{} system prompt for MM-IFEval so C-Level format constraints stay unconflicted.
                rows.append(
                    make_row(
                        row_id=f"mm_ifeval_{doc.get('index', idx)}_{doc.get('id', '')}",
                        data_source=data_source,
                        user_text=q,
                        system_prompt=None,
                        ability="captioning_IF",
                        ground_truth=gt_str,
                        extra_answer=extra_payload,
                        reward_type=reward_type,
                        domain="captioning_IF",
                        vero_config="eval-mm_ifeval_500_lite",
                        vero_category="captioning_IF",
                        index=idx,
                        image_bytes=img_bytes,
                    )
                )
                idx += 1
    print(f"  [MM-IFEval-500-lite] kept={len(rows)} skipped={dict(skipped)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, default=_DATA_ROOT / "eval")
    parser.add_argument("--schema-src", type=Path, default=_SCHEMA_SRC_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=_OUT_DIR_DEFAULT)
    parser.add_argument("--max-pixels", type=int, default=16777216)
    args = parser.parse_args()

    t0 = time.time()
    schema = pq.ParquetFile(args.schema_src).schema_arrow
    system_prompt = load_system_prompt()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("val_zoombench.parquet", lambda: build_zoombench(args.eval_root, system_prompt, args.max_pixels)),
        ("val_mathvision_testmini.parquet", lambda: build_mathvision(args.eval_root, system_prompt, args.max_pixels)),
        ("val_mm_ifeval_lite.parquet", lambda: build_mm_ifeval(args.eval_root, args.max_pixels)),
    ]

    manifest: dict[str, Any] = {
        "schema_source": str(args.schema_src),
        "max_pixels": args.max_pixels,
        "benchmarks": {},
        "total_rows": 0,
    }
    for fname, fn in builders:
        t_b = time.time()
        rows = fn()
        out_path = args.out_dir / fname
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out_path, compression="zstd")
        ds_counts = Counter(r["data_source"] for r in rows)
        rt_counts = Counter(r["extra_info"]["reward_type"] for r in rows)
        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        manifest["benchmarks"][fname] = {
            "rows": len(rows),
            "size_mb": size_mb,
            "data_sources": dict(sorted(ds_counts.items())),
            "reward_types": dict(sorted(rt_counts.items())),
        }
        manifest["total_rows"] += len(rows)
        print(
            f"[OK] {fname}: {len(rows)} rows, {size_mb} MB, data_sources={dict(ds_counts)} ({time.time() - t_b:.1f}s)",
            flush=True,
        )

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {manifest['total_rows']} OOD val rows to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
