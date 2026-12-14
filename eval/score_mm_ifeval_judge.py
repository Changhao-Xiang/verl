#!/usr/bin/env python3
"""Official MM-IFEval-500-lite Stage-2 Judge Scorer (OpenRouter Decisions API).

Reads `samples_vero_mm_ifeval*.jsonl` produced by `lmms-eval --log_samples` together with
the offline parquet dataset (`/home/zfs01/xiangch/datasets/eval/MM-IFEval-500-lite`),
and scores all 296 `main` items (79 P-Level + 217 C-Level using rule_based + direct_gpt + cmp_gpt)
following `SYuan03/MM-IFEngine/eval_mmifeval/score_multi_constraint_mp_with_image_v11.py`.

Judge backend: OpenRouter Decisions API (`google/gemini-decision-1`,
`https://openrouter.ai/api/alpha/decisions`, multimodal input, 0 output tokens).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import io
import json
import os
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


def _record_usage(usage_stats: dict[str, Any] | None, data: dict[str, Any]) -> None:
    if usage_stats is None:
        return
    u = data.get("usage") or {}
    pt_det = u.get("prompt_tokens_details") or {}
    ct_det = u.get("completion_tokens_details") or {}
    in_tok = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    out_tok = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
    tot_tok = int(u.get("total_tokens") or (in_tok + out_tok))
    cached = int(u.get("prompt_cache_hit_tokens") or pt_det.get("cached_tokens") or 0)
    reasoning = int(ct_det.get("reasoning_tokens") or 0)
    usage_stats["api_calls"] = usage_stats.get("api_calls", 0) + 1
    usage_stats["input_tokens"] = usage_stats.get("input_tokens", 0) + in_tok
    usage_stats["output_tokens"] = usage_stats.get("output_tokens", 0) + out_tok
    usage_stats["total_tokens"] = usage_stats.get("total_tokens", 0) + tot_tok
    usage_stats["cached_tokens"] = usage_stats.get("cached_tokens", 0) + cached
    usage_stats["reasoning_tokens"] = usage_stats.get("reasoning_tokens", 0) + reasoning
    if "cost" in u:
        usage_stats["cost_usd"] = float(usage_stats.get("cost_usd", 0.0)) + float(u.get("cost") or 0.0)


def extract_noul_prob(
    answers: dict[str, Any],
    key: str,
    usage_stats: dict[str, Any] | None = None,
    context: str = "",
) -> tuple[float, bool]:
    """Extract noul probability and flag OpenRouter refusal/missing-noul responses."""
    ans_obj = answers.get(key)
    if not isinstance(ans_obj, dict) or ans_obj.get("type") == "refusal" or ans_obj.get("noul") is None:
        if usage_stats is not None:
            usage_stats["refusals"] = usage_stats.get("refusals", 0) + 1
        print(
            f"[decisions] WARN refusal/missing noul ({context} key={key}): {str(ans_obj)[:200]}",
            flush=True,
        )
        return 0.0, True
    return float(ans_obj["noul"]), False


async def call_decision(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    model: str,
    state: Any,
    questions: dict[str, Any],
    retries: int = 4,
    usage_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/decisions"):
        url = url + "/decisions"
    payload = {"model": model, "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            async with sem:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        txt = await resp.text()
                        raise RuntimeError(f"HTTP {resp.status}: {txt[:300]}")
                    data = await resp.json()
                    _record_usage(usage_stats, data)
                    return data.get("answers") or {}
        except Exception as e:
            last_err = e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Decision call failed after {retries} retries: {type(last_err).__name__}: {last_err}")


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
        f"(model={args.judge_model}, cached={len(existing_by_index)}, pending={len(pending_items)}).",
        flush=True,
    )

    usage_stats: dict[str, Any] = {
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "refusals": 0,
        "cost_usd": 0.0,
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
                state = (
                    f"Question: {item['question']}\n\n"
                    f"Response from the model: {pred}\n\n"
                    f"Ground Truth List: {item['answer']}"
                )
                questions = {
                    "covers_all": {
                        "type": "noul",
                        "instructions": "Does the model response cover every element in the Ground Truth List (substring or semantic match acceptable, order does not matter)?",
                        "criteria": {
                            "true": "Every element from the Ground Truth List appears in or is semantically covered by the model response.",
                            "false": "At least one element from the Ground Truth List is missing or contradicted in the model response.",
                        },
                    }
                }
                ans = await call_decision(
                    session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, state, questions, usage_stats=usage_stats
                )
                prob, is_refusal = extract_noul_prob(
                    ans, "covers_all", usage_stats=usage_stats, context=f"mm_ifeval P-Level idx={item['index']}"
                )
                sc = 1.0 if (not is_refusal and prob >= 0.5) else 0.0
                out_p: dict[str, Any] = {"index": item["index"], "id": item_id, "tag": tag, "total_score": sc, "prob": prob, "judge_raw": ans}
                if is_refusal:
                    out_p["refusal"] = True
                return out_p

            constraints = json.loads(item["constraints"]) if isinstance(item["constraints"], str) else (item["constraints"] or [])
            direct_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "direct_gpt"]
            rule_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "rule_based"]
            cmp_list = [c for c in constraints if (c.get("judge") or {}).get("method") == "cmp_gpt"]

            scores_by_method: dict[str, list[float]] = {"rule_based": [], "direct_gpt": [], "cmp_gpt": []}
            per_constraint: dict[str, float] = {}
            probs: dict[str, float] = {}
            refused_keys: list[str] = []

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
            direct_raw: Any = ""
            if direct_list:
                img_url = encode_image_data_url(item["image"])
                state = [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    f"Evaluate whether the following AI assistant response adheres to each constraint, referring to the image above when needed.\n\n<start of response>\n{pred}\n<end of response>",
                ]
                questions = {
                    f"c_{i}": {
                        "type": "noul",
                        "instructions": f"Does the response strictly satisfy this constraint: {c['value']}",
                        "criteria": {
                            "true": "The response fully meets the constraint.",
                            "false": "The response fails to meet or violates the constraint.",
                        },
                    }
                    for i, c in enumerate(direct_list)
                }
                ans = await call_decision(
                    session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, state, questions, usage_stats=usage_stats
                )
                direct_raw = ans
                for i, c in enumerate(direct_list):
                    prob, is_refusal = extract_noul_prob(
                        ans, f"c_{i}", usage_stats=usage_stats, context=f"mm_ifeval direct idx={item['index']}"
                    )
                    v = 1.0 if (not is_refusal and prob >= 0.5) else 0.0
                    per_constraint[c["key"]] = v
                    probs[c["key"]] = prob
                    if is_refusal:
                        refused_keys.append(c["key"])
                    scores_by_method["direct_gpt"].append(v)

            # 3. cmp_gpt
            cmp_raws: dict[str, Any] = {}
            for c in cmp_list:
                aux_p = aux_preds.get(item_id, {}).get(c["key"], "")
                if not aux_p:
                    state = f"<start of response>\n{pred}\n<end of response>"
                    instr = f"Does the response strictly satisfy this constraint: {c['value']}"
                else:
                    state = (
                        f"<start of response under the constraint>\n{pred}\n<end of response under the constraint>\n\n"
                        f"<start of response without the constraint>\n{aux_p}\n<end of response without the constraint>"
                    )
                    instr = (
                        f"Compare the response under the constraint with the response without the constraint. "
                        f"Does the response under the constraint incorporate the constraint's impact (differ meaningfully from the unconstrained response) "
                        f"AND strictly satisfy the constraint: {c['value']}?"
                    )
                questions = {
                    "follows": {
                        "type": "noul",
                        "instructions": instr,
                        "criteria": {
                            "true": "The response adapts to the constraint and fully satisfies its requirements.",
                            "false": "The response ignores the constraint (too similar to unconstrained) OR fails to satisfy the constraint.",
                        },
                    }
                }
                ans = await call_decision(
                    session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, state, questions, usage_stats=usage_stats
                )
                cmp_raws[c["key"]] = ans
                prob, is_refusal = extract_noul_prob(
                    ans, "follows", usage_stats=usage_stats, context=f"mm_ifeval cmp idx={item['index']} c={c['key']}"
                )
                val = 1.0 if (not is_refusal and prob >= 0.5) else 0.0
                probs[c["key"]] = prob
                if is_refusal:
                    refused_keys.append(c["key"])
                per_constraint[c["key"]] = val
                scores_by_method["cmp_gpt"].append(val)

            all_vals = list(per_constraint.values())
            total_score = sum(all_vals) / max(len(all_vals), 1)
            out_rec: dict[str, Any] = {
                "index": item["index"],
                "id": item_id,
                "tag": tag,
                "total_score": total_score,
                "per_constraint": per_constraint,
                "scores_by_method": scores_by_method,
                "direct_raw": direct_raw,
                "cmp_raws": cmp_raws,
            }
            if probs:
                out_rec["probs"] = probs
            if refused_keys:
                out_rec["refused_keys"] = refused_keys
            return out_rec

        new_results = await asyncio.gather(*(judge_one(it) for it in pending_items))
        new_by_index = {int(r["index"]): r for r in new_results}
        results = [
            existing_by_index[int(it["index"])] if int(it["index"]) in existing_by_index else new_by_index[int(it["index"])]
            for it in main_items
        ]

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
        "num_refusals": usage_stats["refusals"],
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
    ap.add_argument(
        "--judge-base-url",
        default="https://openrouter.ai/api/alpha/decisions",
    )
    ap.add_argument(
        "--judge-api-key",
        default=os.getenv("OPENROUTER_API_KEY", ""),
    )
    ap.add_argument(
        "--judge-model",
        default="google/gemini-decision-1",
    )
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="Skip items without errors in existing details jsonl")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    if not args.judge_api_key:
        raise SystemExit("ERROR: --judge-api-key (or OPENROUTER_API_KEY) is required")
    asyncio.run(score_all(args))


if __name__ == "__main__":
    main()
