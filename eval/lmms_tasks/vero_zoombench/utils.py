"""Offline lmms-eval task for ZoomBench (845 rows: 621 mcq + 224 blank)."""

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
    grade_stem_response,
    load_vero_system_prompt,
    strip_thinking,
    to_pil_rgb,
)


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    q = str(doc["query"]).strip()
    qtype = str(doc.get("question_type") or "").strip().lower()
    if qtype == "mcq":
        return f"{q}\n\nPut the final option letter inside \\boxed{{}}."
    return f"{q}\n\nPut your concise final answer inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, dict[str, Any]]:
    pred_raw = results[0] if results else ""
    qtype = str(doc.get("question_type") or "").strip().lower()
    target = str(doc["response"]).strip()
    if qtype == "mcq":
        post, _ = strip_thinking(pred_raw)
        pred_letter = extract_choice_letter(post, valid_letters="ABCDEFGH")
        acc = 1.0 if pred_letter == target.upper() else 0.0
    else:
        acc = float(grade_stem_response(pred_raw, target, options=None)["acc"])
    rec = {"qtype": qtype, "correct": acc}
    return {"zoombench_acc": rec, "zoombench_mcq_acc": rec, "zoombench_blank_acc": rec}


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def agg_all(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results])


def agg_mcq(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if r["qtype"] == "mcq"])


def agg_blank(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if r["qtype"] != "mcq"])
