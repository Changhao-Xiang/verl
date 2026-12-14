"""Offline lmms-eval task for Vero 3-domain in-domain validation set (438 rows)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import VERO_DIR, build_chat_messages, to_pil_rgb  # noqa: E402

if str(VERO_DIR) not in sys.path:
    sys.path.insert(0, str(VERO_DIR))

from reward_vero import compute_score  # noqa: E402


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["images"][0])]


def doc_to_text(doc: dict[str, Any]) -> str:
    for m in doc["prompt"]:
        if m.get("role") == "user":
            return str(m.get("content", "")).replace("<image>", "").strip()
    return ""


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    img = to_pil_rgb(doc["images"][0])
    sys_prompt = None
    user_text = ""
    for m in doc["prompt"]:
        role = m.get("role")
        if role == "system":
            sys_prompt = str(m.get("content", ""))
        elif role == "user":
            user_text = str(m.get("content", "")).replace("<image>", "").strip()
    return build_chat_messages(img, user_text, system_prompt=sys_prompt)


def doc_to_target(doc: dict[str, Any]) -> str:
    return str((doc.get("reward_model") or {}).get("ground_truth", ""))


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, dict[str, Any]]:
    pred = results[0] if results else ""
    ei = dict(doc.get("extra_info") or {})
    gt = doc_to_target(doc)
    res = compute_score(doc.get("data_source", ""), pred, gt, extra_info=ei)
    cat = ei.get("vero_category") or doc.get("ability") or "unknown"
    rec = {
        "id": doc.get("id", ""),
        "category": cat,
        "reward_type": ei.get("reward_type", ""),
        "accuracy": float(res["accuracy"]),
        "format": float(res["format"]),
        "score": float(res["score"]),
    }
    return {
        "overall_acc": rec,
        "overall_fmt": rec,
        "overall_score": rec,
        "counting_acc": rec,
        "stem_acc": rec,
        "if_acc": rec,
    }


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def agg_overall_acc(results: list[dict[str, Any]]) -> float:
    return _mean([r["accuracy"] for r in results])


def agg_overall_fmt(results: list[dict[str, Any]]) -> float:
    return _mean([r["format"] for r in results])


def agg_overall_score(results: list[dict[str, Any]]) -> float:
    return _mean([r["score"] for r in results])


def agg_counting_acc(results: list[dict[str, Any]]) -> float:
    return _mean([r["accuracy"] for r in results if r["category"] == "counting_grounding_search"])


def agg_stem_acc(results: list[dict[str, Any]]) -> float:
    return _mean([r["accuracy"] for r in results if r["category"] == "stem"])


def agg_if_acc(results: list[dict[str, Any]]) -> float:
    return _mean([r["accuracy"] for r in results if r["category"] == "captioning_IF"])
