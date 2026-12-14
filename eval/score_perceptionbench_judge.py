#!/usr/bin/env python3
"""Official MoonshotAI/PerceptionBench Stage-2 LLM-as-a-Judge Scorer.

Reads ``samples_vero_perceptionbench*.jsonl`` produced by ``lmms-eval --log_samples``,
strips ``<think>...</think>`` reasoning blocks, and grades each prediction against
its reference answer using the official ``MoonshotAI/PerceptionBench`` teacher-grading
prompt (``eval/third_party/perceptionbench/judge_prompt.txt``).

Default judge matches the project's DeepSeek API configuration (``deepseek-flash``,
``https://api.deepseek.com/v1``, ``reasoning_effort="low"``, default temperature).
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

JUDGE_TEMPLATE_PATH = REPO_ROOT / "eval" / "third_party" / "perceptionbench" / "judge_prompt.txt"


def normalize_escape(s: str) -> str:
    """Match official MoonshotAI/PerceptionBench/eval/eval.py normalization."""
    wl = " 0123456789-"
    s = re.sub(rf"\\+[{wl}]", r"\\\\" + " ", s)
    s = re.sub(rf"\\+(?![{wl}])", r"\\", s)
    return re.sub(r"\\+n", "\n", s)


def decode_judge(resp: str) -> tuple[bool, str, bool]:
    """Return (is_correct, reason, parsed_ok)."""
    text = str(resp or "").strip()
    if "[reason]" not in text or "[judge]" not in text:
        return False, "No [reason] or [judge] in output", False
    reason = text.split("[judge]", 1)[0].split("[reason]")[-1].strip()
    verdict = text.split("[judge]", 1)[-1].strip().lower()
    if "true" in verdict and "false" not in verdict:
        return True, reason[:240], True
    if "false" in verdict and "true" not in verdict:
        return False, reason[:240], True
    m = re.search(r"\b(true|false)\b", verdict)
    if m:
        return m.group(1) == "true", reason[:240], True
    return False, f"Unparseable verdict: {verdict[:80]}", False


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


async def call_judge(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 4096,
    retries: int = 4,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
                    msg = data["choices"][0]["message"]["content"] or ""
                    post, _ = strip_thinking(msg)
                    return post.strip()
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Judge call failed after {retries} retries: {type(last_err).__name__}: {last_err}")


async def score_all(args: argparse.Namespace) -> dict[str, Any]:
    template = Path(args.judge_prompt).read_text(encoding="utf-8")
    items = load_samples(args.samples_jsonl)
    print(f"[perceptionbench_judge] Loaded {len(items)} items from {args.samples_jsonl}", flush=True)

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

            prompt = (
                template.replace("{problem}", normalize_escape(item["problem"]).strip())
                .replace("{reference_answer}", normalize_escape(item["reference_answer"]).strip())
                .replace("{assistant_answer}", normalize_escape(pred).strip())
            )

            raw = ""
            ok, reason, parsed_ok = False, "", False
            for _ in range(3):
                raw = await call_judge(
                    session,
                    sem,
                    args.judge_base_url,
                    args.judge_api_key,
                    args.judge_model,
                    prompt,
                    max_tokens=args.max_tokens,
                )
                ok, reason, parsed_ok = decode_judge(raw)
                if parsed_ok:
                    break

            return {
                **item,
                "judge_result": 1 if ok else 0,
                "judge_reason": reason,
                "judge_parsed_ok": parsed_ok,
                "judge_raw": raw,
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
        "num_parse_fallbacks": parse_fallbacks,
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
    ap.add_argument("--judge-prompt", default=str(JUDGE_TEMPLATE_PATH))
    ap.add_argument(
        "--judge-base-url",
        default=os.getenv("PERCEPTION_BENCH_JUDGE_BASE_URL")
        or os.getenv("MM_IFEVAL_JUDGE_BASE_URL")
        or "https://api.deepseek.com/v1",
    )
    ap.add_argument(
        "--judge-api-key",
        default=os.getenv("PERCEPTION_BENCH_JUDGE_API_KEY") or os.getenv("MM_IFEVAL_JUDGE_API_KEY") or "",
    )
    ap.add_argument(
        "--judge-model",
        default=os.getenv("PERCEPTION_BENCH_JUDGE_MODEL") or os.getenv("MM_IFEVAL_JUDGE_MODEL") or "deepseek-flash",
    )
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    if not args.judge_api_key:
        raise SystemExit("ERROR: --judge-api-key (or PERCEPTION_BENCH_JUDGE_API_KEY / MM_IFEVAL_JUDGE_API_KEY) is required")
    asyncio.run(score_all(args))


if __name__ == "__main__":
    main()
