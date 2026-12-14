"""Offline lmms-eval task for HR-Bench-4K (800 rows, single & cross perception MC)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import (  # noqa: E402
    build_chat_messages,
    extract_choice_letter,
    load_vero_system_prompt,
    strip_thinking,
    to_pil_rgb,
)


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    q = str(doc["question"]).strip()
    opts = "\n".join(f"{k}. {doc[k]}" for k in ("A", "B", "C", "D") if doc.get(k) is not None)
    return f"{q}\n\nOptions:\n{opts}\n\nPut the final option letter inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, dict[str, Any]]:
    pred_raw = results[0] if results else ""
    post, _ = strip_thinking(pred_raw)
    pred = extract_choice_letter(post, valid_letters="ABCD")
    target = str(doc["answer"]).strip().upper()
    rec = {
        "category": str(doc.get("category") or "").strip().lower(),
        "correct": 1.0 if pred == target else 0.0,
    }
    return {"hrbench_avg": rec, "hrbench_single": rec, "hrbench_cross": rec}


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def agg_avg(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results])


def agg_single(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if r["category"] == "single"])


def agg_cross(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if r["category"] == "cross"])
