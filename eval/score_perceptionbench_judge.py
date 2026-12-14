#!/usr/bin/env python3
"""Official MoonshotAI/PerceptionBench Stage-2 Judge Scorer (OpenRouter Decisions API).

Reads ``samples_vero_perceptionbench*.jsonl`` produced by ``lmms-eval --log_samples``,
strips ``<think>...</think>`` reasoning blocks, and grades each prediction against
its reference answer via OpenRouter Decisions API (``google/gemini-decision-1``,
``https://openrouter.ai/api/alpha/decisions``, 0 output tokens).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "eval" / "lmms_tasks"))

from common import strip_thinking  # noqa: E402
from score_mm_ifeval_judge import _record_usage, call_decision, extract_noul_prob  # noqa: E402

DECISION_INSTRUCTIONS = (
    "Grade the student's answer against the reference answer based on the question. "
    "Rules: "
    "(1) Judge solely by whether the student's final result matches the reference answer (focusing on the final answer after phrases like 'Final answer:'); correct solution steps with a wrong final answer must be judged False. "
    "(2) For multiple-choice questions, if the student's selected option differs from the reference option, judge False. "
    "(3) If there are multiple sub-questions or multiple answers, all must match without extra wrong answers. "
    "(4) For numerical answers, integers or values with <= 4 sig figs must match exactly (others within 4 sig figs), and equivalent algebraic forms are acceptable."
)


def normalize_escape(s: str) -> str:
    """Match official MoonshotAI/PerceptionBench/eval/eval.py normalization."""
    wl = " 0123456789-"
    s = re.sub(rf"\\+[{wl}]", r"\\\\" + " ", s)
    s = re.sub(rf"\\+(?![{wl}])", r"\\", s)
    return re.sub(r"\\+n", "\n", s)


def load_samples(
    samples_jsonl: str,
    dataset_parquet: str = "/home/zfs01/xiangch/datasets/eval/PerceptionBench/perceptionbench_3subtasks.parquet",
) -> list[dict[str, Any]]:
    ds_rows: list[dict[str, Any]] | None = None
    items: list[dict[str, Any]] = []
    with open(samples_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc = rec.get("doc")
            if not isinstance(doc, dict) or "index" not in doc:
                if ds_rows is None:
                    import pyarrow.parquet as pq

                    tb = pq.read_table(
                        dataset_parquet,
                        columns=["index", "error_category", "source_bmk", "problem", "hint", "answer"],
                    )
                    ds_rows = [{c: tb[c][i].as_py() for c in tb.column_names} for i in range(tb.num_rows)]
                doc = ds_rows[int(rec["doc_id"])]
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
            post, has_think = strip_thinking(raw_pred)
            problem = str(doc.get("problem") or "")
            hint = str(doc.get("hint") or "").strip()
            if hint:
                problem = f"{problem}\nNote: {hint}"
            items.append(
                {
                    "index": int(doc["index"]),
                    "error_category": str(doc.get("error_category") or ""),
                    "source_bmk": str(doc.get("source_bmk") or ""),
                    "problem": problem,
                    "reference_answer": str(doc.get("answer") or "").strip(),
                    "prediction": post,
                    "has_closed_think": has_think,
                }
            )
    items.sort(key=lambda x: x["index"])
    return items


async def score_all(args: argparse.Namespace) -> dict[str, Any]:
    items = load_samples(args.samples_jsonl)
    print(
        f"[perceptionbench_judge] Loaded {len(items)} items from {args.samples_jsonl} "
        f"(model={args.judge_model})",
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
    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=args.concurrency * 2)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector, trust_env=True) as session:
        async def judge_one(item: dict[str, Any]) -> dict[str, Any]:
            pred = item["prediction"].strip()
            if not pred or pred.startswith("[error]"):
                return {
                    **item,
                    "judge_result": 0,
                    "judge_reason": "empty or failed model prediction",
                    "judge_parsed_ok": True,
                    "judge_raw": "",
                }

            state = (
                f"========== [Question] ==========\n{normalize_escape(item['problem']).strip()}\n"
                f"========== [Student Answer] ==========\n{normalize_escape(pred).strip()}\n"
                f"========== [Reference Answer] ==========\n{normalize_escape(item['reference_answer']).strip()}"
            )
            questions = {
                "is_correct": {
                    "type": "noul",
                    "instructions": DECISION_INSTRUCTIONS,
                    "criteria": {
                        "true": "The student's final answer matches or is equivalent to the reference answer.",
                        "false": "The student's final answer differs from, contradicts, misses parts of, or adds wrong options to the reference answer.",
                    },
                }
            }
            ans = await call_decision(
                session, sem, args.judge_base_url, args.judge_api_key, args.judge_model, state, questions, usage_stats=usage_stats
            )
            prob, is_refusal = extract_noul_prob(
                ans, "is_correct", usage_stats=usage_stats, context=f"perceptionbench idx={item['index']}"
            )
            ok = (not is_refusal) and (prob >= 0.5)
            return {
                **item,
                "judge_result": 1 if ok else 0,
                "judge_prob": prob,
                "judge_reason": "decision_refusal" if is_refusal else f"decision_noul={prob:.4f}",
                "judge_parsed_ok": not is_refusal,
                "judge_raw": ans,
            }

        results = await asyncio.gather(*(judge_one(it) for it in items))

    tot = Counter()
    cor = Counter()
    parse_fallbacks = 0
    for r in results:
        cat = r["error_category"] or "unknown"
        tot[cat] += 1
        cor[cat] += int(r["judge_result"])
        if not r["judge_parsed_ok"]:
            parse_fallbacks += 1

    total_n = max(len(results), 1)
    summary = {
        "judge_model": args.judge_model,
        "num_items": len(results),
        "overall_acc": sum(cor.values()) / total_n,
        "per_category": {cat: cor[cat] / max(tot[cat], 1) for cat in sorted(tot)},
        "per_category_counts": {cat: {"correct": cor[cat], "total": tot[cat]} for cat in sorted(tot)},
        "num_refusals": usage_stats["refusals"],
        "num_parse_fallbacks": parse_fallbacks,
        "token_usage": usage_stats,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "perceptionbench_judge_details.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "perceptionbench_judge_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-jsonl", required=True, help="Path to lmms-eval samples_vero_perceptionbench*.jsonl")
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
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    if not args.judge_api_key:
        raise SystemExit("ERROR: --judge-api-key (or OPENROUTER_API_KEY) is required")
    asyncio.run(score_all(args))


if __name__ == "__main__":
    main()
