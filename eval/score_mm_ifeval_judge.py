#!/usr/bin/env python3
"""Official MM-IFEval-500-lite Stage-2 VLM/LLM Judge Scorer.

Reads `samples_vero_mm_ifeval*.jsonl` produced by `lmms-eval --log_samples` together with
the offline parquet dataset (`/home/zfs01/xiangch/datasets/eval/MM-IFEval-500-lite`),
and scores all 296 `main` items (79 P-Level + 217 C-Level using rule_based + direct_gpt + cmp_gpt)
following `SYuan03/MM-IFEngine/eval_mmifeval/score_multi_constraint_mp_with_image_v11.py`.

Default judge: DeepSeek API (`deepseek-flash`, `https://api.deepseek.com/v1`,
`reasoning_effort="low"`, default temperature).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import aiohttp
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "eval" / "lmms_tasks"))
sys.path.insert(0, str(REPO_ROOT / "eval" / "third_party"))

from common import strip_thinking  # noqa: E402
from mm_ifeval import function_and_compare as _fc  # noqa: E402


def generate_eval_pt(constraints: list[dict[str, Any]], prediction: str) -> str:
    constraints_str = "\n".join(
        [f"Constraint_{i + 1}: {c['value']}" for i, c in enumerate(constraints)]
    )
    return (
        "Your task is to evaluate whether the response from an AI assistant adheres to all of the given constraints. "
        "Please follow the requirements below to make the judgment:\n"
        "1. Be strict and consistent in your assessment.\n"
        "2. You should refer to the content of image to make the judgment.\n"
        "3. For each constraint, if the response fails to fully meet the constraint, give it a score of 0. Otherwise, give it a score of 1.\n\n"
        f"<start of response>\n{prediction}\n<end of response>\n\n"
        f"<start of constraint list>\n{constraints_str}\n<end of constraint list>\n\n"
        "You must evaluate and provide an explanation for each constraint listed, ensuring no constraint is omitted. "
        "At the end, summarize the scores for all constraints in one sentence.\n\n"
        "Your output should strictly follow the format below:\n"
        "Judgement: ...\n"
        "Summary: Score of constraint_1: x/1, Score of constraint_2: x/1, Score of constraint_3: x/1, ..., Score of constraint_n: x/1.\n"
    )


def generate_eval_pt_vision(question: str, prediction: str, ground_truth: str) -> str:
    return (
        "You are an expert evaluator. Your task is to extract the answer from the model output and compare it with "
        "the ground truth list to determine whether the model answer covers all the points in the ground truth list. "
        "The ground truth list is provided as a JSON array of strings, and the model answer is a text string. "
        "An answer is considered correct if every element from the ground truth list appears in the model answer "
        "(substring matching is acceptable). The order does not matter.\n\n"
        "Your response should only be 'right' if the model answer fully covers the ground truth, or 'wrong' if it does not. "
        "Do not provide any additional commentary.\n\n"
        f"Question: {question}\n"
        f"Response from the model: {prediction}\n"
        f"Ground Truth List: {ground_truth}\n"
    )


def generate_cmp_pt(constraint: str, pred_with_constraint: str, pred_without_constraint: str) -> str:
    return (
        "You are an expert in judging whether the response follows the given constraint. "
        "Your task is to assess whether the model's response satisfies the given constraint and return True or False. "
        "I will provide you with the constraint and the model's response under this constraint. "
        "To assist with your evaluation, I will also provide you with the model's response to the same question without the constraint.\n\n"
        f"<start of constraint>\n{constraint}\n<end of constraint>\n\n"
        f"<start of response under the constraint>\n{pred_with_constraint}\n<end of response under the constraint>\n\n"
        f"<start of response without the constraint>\n{pred_without_constraint}\n<end of response without the constraint>\n\n"
        "**Please follow the steps below to evaluate**:\n"
        "Step 1. Compare the model's response under the constraint with its response without the constraint. "
        "If you believe these two answers are very similar, it means the model has not fully considered the impact of the constraint on the answer. Please return False.\n"
        "Step 2. Compare the model's response under the constraint with the content of the constraint. "
        "If you believe the model's response does not meet the requirements specified in the constraint, return False. "
        "Otherwise, if the response effectively satisfies the constraint, return True.\n\n"
        "Start by briefly explaining your reasoning based on the above steps. At the end, provide a one-sentence summary of your evaluation.\n\n"
        "Your output must strictly follow this format:\n"
        "Reasoning: ...\n"
        'Summary: "True" / "False".\n'
    )


def parse_direct_scores(raw_score: str) -> dict[str, float]:
    cleaned = re.sub(r"\*", "", re.sub(r"\s+", " ", raw_score).strip())
    matches = re.findall(r"Score\s+of\s+([a-zA-Z0-9_\-]+):\s*(\d+)\s*/\s*(\d+)", cleaned, re.IGNORECASE)
    if not matches:
        raise ValueError(f"Cannot parse direct_gpt scores: {raw_score[:300]}")
    out: dict[str, float] = {}
    for name, num, den in matches:
        d = max(int(den), 1)
        out[name.strip().lower().replace(" ", "_")] = int(num) / d
    return out


def parse_vision_score(raw_score: str) -> float:
    s = raw_score.strip().lower()
    if s == "right":
        return 1.0
    if s == "wrong":
        return 0.0
    if re.search(r"\bright\b", s):
        return 1.0
    if re.search(r"\bwrong\b", s):
        return 0.0
    raise ValueError(f"Cannot parse vision judge response: {raw_score[:200]}")


def parse_cmp_score(raw_score: str) -> float:
    idx = raw_score.lower().rfind("summary")
    tail = raw_score[idx + len("summary") :] if idx != -1 else raw_score
    m = re.search(r"\b(true|false)\b", tail, re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse cmp_gpt response: {raw_score[:300]}")
    return 1.0 if m.group(1).lower() == "true" else 0.0


def encode_image_data_url(b64_or_bytes: Any, max_edge: int = 1024) -> str:
    raw = base64.b64decode(b64_or_bytes.split(",", 1)[-1]) if isinstance(b64_or_bytes, str) else bytes(b64_or_bytes)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_dataset_rows(dataset_glob: str) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    files = sorted(glob.glob(dataset_glob))
    if not files:
        raise FileNotFoundError(f"No parquet files matched {dataset_glob}")
    rows_list: list[dict[str, Any]] = []
    rows_by_index: dict[int, dict[str, Any]] = {}
    for f in files:
        tb = pq.read_table(f)
        cols = tb.column_names
        for i in range(tb.num_rows):
            row = {c: tb[c][i].as_py() for c in cols}
            rows_list.append(row)
            rows_by_index[int(row["index"])] = row
    return rows_list, rows_by_index


def load_sample_predictions(samples_jsonl: str, ds_rows_list: list[dict[str, Any]]) -> dict[int, str]:
    preds: dict[int, str] = {}
    with open(samples_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc = rec.get("doc")
            if isinstance(doc, dict) and "index" in doc:
                idx = int(doc["index"])
            else:
                doc_id = int(rec["doc_id"])
                idx = int(ds_rows_list[doc_id]["index"])
            resps = rec.get("filtered_resps")
            if not resps:
                resps = rec.get("resps")
            if isinstance(resps, str):
                raw_pred = resps
            elif isinstance(resps, list) and resps:
                first = resps[0]
                raw_pred = first[0] if isinstance(first, list) and first else str(first)
            else:
                raw_pred = ""
            post, _ = strip_thinking(raw_pred)
            preds[idx] = post
    return preds


async def call_judge(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    image_data_url: str | None = None,
    max_tokens: int = 4096,
    retries: int = 4,
    usage_stats: dict[str, int] | None = None,
) -> str:
    content: Any
    if image_data_url is not None:
        content = [
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": prompt},
        ]
    else:
        content = prompt

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }
    if "deepseek" in base_url.lower() or "deepseek" in model.lower():
        payload["reasoning_effort"] = "low"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = base_url.rstrip("/") + "/chat/completions"

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            async with sem:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        txt = await resp.text()
                        raise RuntimeError(f"HTTP {resp.status}: {txt[:300]}")
                    data = await resp.json()
                    if usage_stats is not None:
                        u = data.get("usage") or {}
                        pt_det = u.get("prompt_tokens_details") or {}
                        ct_det = u.get("completion_tokens_details") or {}
                        cached = int(u.get("prompt_cache_hit_tokens") or pt_det.get("cached_tokens") or 0)
                        reasoning = int(ct_det.get("reasoning_tokens") or 0)
                        usage_stats["api_calls"] = usage_stats.get("api_calls", 0) + 1
                        usage_stats["prompt_tokens"] = usage_stats.get("prompt_tokens", 0) + int(u.get("prompt_tokens") or 0)
                        usage_stats["completion_tokens"] = usage_stats.get("completion_tokens", 0) + int(u.get("completion_tokens") or 0)
                        usage_stats["total_tokens"] = usage_stats.get("total_tokens", 0) + int(u.get("total_tokens") or 0)
                        usage_stats["cached_tokens"] = usage_stats.get("cached_tokens", 0) + cached
                        usage_stats["reasoning_tokens"] = usage_stats.get("reasoning_tokens", 0) + reasoning
                    msg = data["choices"][0]["message"]["content"] or ""
                    post, _ = strip_thinking(msg)
                    return post.strip()
        except Exception as e:
            last_err = e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Judge call failed after {retries} retries: {type(last_err).__name__}: {last_err}")


async def score_all(args: argparse.Namespace) -> dict[str, Any]:
    ds_rows_list, ds_rows = load_dataset_rows(args.dataset_glob)
    preds_by_index = load_sample_predictions(args.samples_jsonl, ds_rows_list)

    main_items: list[dict[str, Any]] = []
    aux_preds: dict[str, dict[str, str]] = {}
    for idx, row in sorted(ds_rows.items()):
        if idx not in preds_by_index:
            continue
        pred = preds_by_index[idx]
        if row.get("infer_type") == "main":
            row_copy = dict(row)
            row_copy["prediction"] = pred
            main_items.append(row_copy)
        else:
            del_cons = row.get("del_cons")
            if isinstance(del_cons, str):
                try:
                    parsed = json.loads(del_cons)
                    if isinstance(parsed, list) and len(parsed) == 1:
                        del_cons = str(parsed[0])
                except Exception:
                    pass
            aux_preds.setdefault(str(row["id"]), {})[str(del_cons)] = pred

    out_dir = Path(args.output_dir)
    existing_by_index: dict[int, dict[str, Any]] = {}
    if getattr(args, "resume", False):
        details_path = out_dir / "mm_ifeval_judge_details.jsonl"
        if details_path.exists():
            with open(details_path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if "error" not in rec:
                        existing_by_index[int(rec["index"])] = rec

    pending_items = [it for it in main_items if int(it["index"]) not in existing_by_index]
    print(
        f"[mm_ifeval_judge] Loaded {len(main_items)} main items and {sum(len(v) for v in aux_preds.values())} aux items "
        f"(cached={len(existing_by_index)}, pending={len(pending_items)}).",
        flush=True,
    )

    usage_stats: dict[str, int] = {
        "api_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    sem = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=90, sock_connect=15, sock_read=60)
    connector = aiohttp.TCPConnector(limit=args.concurrency * 2)
    done_cnt = 0
    total_cnt = len(pending_items)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector, trust_env=True) as session:
        async def judge_one(item: dict[str, Any]) -> dict[str, Any]:
            nonlocal done_cnt
            try:
                res = await _judge_one_inner(item)
            except Exception as e:
                print(f"[mm_ifeval_judge] WARN item index={item.get('index')} id={item.get('id')} failed: {e}", flush=True)
                res = {
                    "index": item["index"],
                    "id": str(item.get("id") or ""),
                    "tag": str(item.get("tag") or ""),
                    "total_score": 0.0,
                    "error": str(e),
                }
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == total_cnt:
                print(f"[mm_ifeval_judge] Progress: {done_cnt}/{total_cnt}", flush=True)
            return res

        async def _judge_one_inner(item: dict[str, Any]) -> dict[str, Any]:
            tag = str(item.get("tag") or "")
            item_id = str(item.get("id") or "")
            pred = item["prediction"]

            if tag == "P-Level":
                pt = generate_eval_pt_vision(item["question"], pred, str(item["answer"]))
                raw = await call_judge(
                    session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, pt, max_tokens=4096, usage_stats=usage_stats
                )
                try:
                    sc = parse_vision_score(raw)
                except Exception:
                    sc = 0.0
                return {
                    "index": item["index"],
                    "id": item_id,
                    "tag": tag,
                    "total_score": sc,
                    "judge_raw": raw,
                }

            constraints = json.loads(item["constraints"]) if isinstance(item["constraints"], str) else (item["constraints"] or [])
            direct_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "direct_gpt"]
            rule_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "rule_based"]
            cmp_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "cmp_gpt"]

            scores_by_method: dict[str, list[float]] = {"rule_based": [], "direct_gpt": [], "cmp_gpt": []}
            per_constraint: dict[str, float] = {}

            # 1. rule_based
            for c in rule_list:
                ok = True
                for fd in (c.get("judge") or {}).get("verify_funcs") or []:
                    fn = getattr(_fc, fd["func"], None)
                    if fn is None:
                        ok = False
                        break
                    try:
                        if not fn(pred, *(fd.get("params") or [])):
                            ok = False
                            break
                    except Exception:
                        ok = False
                        break
                val = 1.0 if ok else 0.0
                per_constraint[c["key"]] = val
                scores_by_method["rule_based"].append(val)

            # 2. direct_gpt (with image)
            direct_raw = ""
            if direct_list:
                img_url = encode_image_data_url(item["image"])
                pt = generate_eval_pt(direct_list, pred)
                for _ in range(3):
                    direct_raw = await call_judge(
                        session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, pt, image_data_url=img_url, usage_stats=usage_stats
                    )
                    try:
                        parsed = parse_direct_scores(direct_raw)
                        for i, c in enumerate(direct_list):
                            v = float(parsed.get(f"constraint_{i + 1}", 0.0))
                            per_constraint[c["key"]] = v
                            scores_by_method["direct_gpt"].append(v)
                        break
                    except Exception:
                        continue
                else:
                    for c in direct_list:
                        per_constraint[c["key"]] = 0.0
                        scores_by_method["direct_gpt"].append(0.0)

            # 3. cmp_gpt
            cmp_raws: dict[str, str] = {}
            for c in cmp_list:
                aux_p = aux_preds.get(item_id, {}).get(c["key"], "")
                if not aux_p:
                    # Fallback to direct_gpt-style check if aux row missing
                    pt = generate_eval_pt([c], pred)
                    raw = await call_judge(session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, pt, usage_stats=usage_stats)
                    cmp_raws[c["key"]] = raw
                    try:
                        val = float(parse_direct_scores(raw).get("constraint_1", 0.0))
                    except Exception:
                        val = 0.0
                else:
                    pt = generate_cmp_pt(c["value"], pred, aux_p)
                    val = 0.0
                    for _ in range(3):
                        raw = await call_judge(session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, pt, usage_stats=usage_stats)
                        cmp_raws[c["key"]] = raw
                        try:
                            val = parse_cmp_score(raw)
                            break
                        except Exception:
                            continue
                per_constraint[c["key"]] = val
                scores_by_method["cmp_gpt"].append(val)

            all_vals = list(per_constraint.values())
            total_score = sum(all_vals) / max(len(all_vals), 1)
            return {
                "index": item["index"],
                "id": item_id,
                "tag": tag,
                "total_score": total_score,
                "per_constraint": per_constraint,
                "scores_by_method": scores_by_method,
                "direct_raw": direct_raw,
                "cmp_raws": cmp_raws,
            }

        new_results = await asyncio.gather(*(judge_one(it) for it in pending_items))
        new_by_index = {int(r["index"]): r for r in new_results}
        results = [existing_by_index[int(it["index"])] if int(it["index"]) in existing_by_index else new_by_index[int(it["index"])] for it in main_items]

    p_scores = [r["total_score"] for r in results if r["tag"] == "P-Level"]
    c_scores = [r["total_score"] for r in results if r["tag"] != "P-Level"]
    all_scores = [r["total_score"] for r in results]
    m_rule = [v for r in results if "scores_by_method" in r for v in r["scores_by_method"]["rule_based"]]
    m_direct = [v for r in results if "scores_by_method" in r for v in r["scores_by_method"]["direct_gpt"]]
    m_cmp = [v for r in results if "scores_by_method" in r for v in r["scores_by_method"]["cmp_gpt"]]

    summary = {
        "judge_model": args.judge_model,
        "num_main_items": len(results),
        "num_p_level": len(p_scores),
        "num_c_level": len(c_scores),
        "num_errors": sum(1 for r in results if "error" in r),
        "overall_acc": sum(all_scores) / max(len(all_scores), 1),
        "p_level_acc": sum(p_scores) / max(len(p_scores), 1),
        "c_level_acc": sum(c_scores) / max(len(c_scores), 1),
        "c_rule_based_acc": sum(m_rule) / max(len(m_rule), 1),
        "c_direct_gpt_acc": sum(m_direct) / max(len(m_direct), 1),
        "c_cmp_gpt_acc": sum(m_cmp) / max(len(m_cmp), 1),
        "token_usage": usage_stats,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "mm_ifeval_judge_details.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "mm_ifeval_judge_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-jsonl", required=True, help="Path to lmms-eval samples_vero_mm_ifeval*.jsonl")
    ap.add_argument(
        "--dataset-glob",
        default="/home/zfs01/xiangch/datasets/eval/MM-IFEval-500-lite/data/mmifeval_qwen3_zs/*.parquet",
    )
    ap.add_argument("--judge-base-url", default=os.getenv("MM_IFEVAL_JUDGE_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--judge-api-key", default=os.getenv("MM_IFEVAL_JUDGE_API_KEY", ""))
    ap.add_argument("--judge-model", default=os.getenv("MM_IFEVAL_JUDGE_MODEL", "deepseek-flash"))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="Skip items without errors in existing details jsonl")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    asyncio.run(score_all(args))


if __name__ == "__main__":
    main()
