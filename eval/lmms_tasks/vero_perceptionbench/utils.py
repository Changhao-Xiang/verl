"""Offline lmms-eval task for MoonshotAI/PerceptionBench (3 selected subtasks, multi-image).

Covers 891 questions across three atomic visual perception subtasks:
  - fine_grained_recognition_error (290)
  - hallucination (271)
  - visual_counting_error (330)

Interleaves up to 6 images at exact ``<|image_N|>`` placeholder positions matching
official ``MoonshotAI/PerceptionBench/eval/eval.py``. Stage 1 logs a fast deterministic
rule/math_verify fallback score (``rule_acc`` and per-subtask rule accuracies); Stage 2
official Judge grading runs via ``eval/score_perceptionbench_judge.py``
(OpenRouter ``google/gemini-decision-1`` Decisions API).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import (  # noqa: E402
    grade_stem_response,
    load_vero_system_prompt,
    to_pil_rgb,
)

_IMAGE_PH_RE = re.compile(r"<\|image_(\d+)\|>")
_MCQ_OPTION_LINE_RE = re.compile(r"(?:^|\n)\s*([A-J])[\.\)]\s+(.+)")


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    raw_imgs = doc.get("images") or []
    return [to_pil_rgb(im) for im in raw_imgs if im is not None]


def _format_tail_suffix(doc: dict[str, Any]) -> str:
    parts: list[str] = []
    hint = str(doc.get("hint") or "").strip()
    if hint:
        parts.append(f"Note: {hint}")
    parts.append("Put your concise final answer inside \\boxed{}.")
    return "\n\n" + "\n".join(parts)


def doc_to_text(doc: dict[str, Any]) -> str:
    prob = str(doc.get("problem") or "").strip()
    return prob + _format_tail_suffix(doc)


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    imgs = doc_to_visual(doc)
    prob = str(doc.get("problem") or "")
    content: list[dict[str, Any]] = []
    last = 0
    used: set[int] = set()

    for m in _IMAGE_PH_RE.finditer(prob):
        img_idx = int(m.group(1))
        if 1 <= img_idx <= len(imgs):
            seg = prob[last : m.start()]
            if seg:
                content.append({"type": "text", "text": seg})
            content.append({"type": "image", "url": imgs[img_idx - 1]})
            used.add(img_idx - 1)
            last = m.end()

    tail = prob[last:] + _format_tail_suffix(doc)
    if tail.strip():
        content.append({"type": "text", "text": tail})

    # Append any image not explicitly referenced by a placeholder (matches official eval.py).
    for idx, im in enumerate(imgs):
        if idx not in used:
            content.append({"type": "image", "url": im})

    return [
        {"role": "system", "content": [{"type": "text", "text": load_vero_system_prompt()}]},
        {"role": "user", "content": content},
    ]


def _extract_inline_options(problem: str) -> list[str] | None:
    matches = _MCQ_OPTION_LINE_RE.findall(problem)
    if len(matches) >= 2:
        letters = [m[0] for m in matches]
        if letters[0] == "A":
            return [m[1].strip() for m in matches]
    return None


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, dict[str, Any]]:
    pred_raw = results[0] if results else ""
    target = str(doc.get("answer") or "").strip()
    options = _extract_inline_options(str(doc.get("problem") or ""))
    graded = grade_stem_response(pred_raw, target, options=options)

    rec = {
        "index": int(doc["index"]),
        "error_category": str(doc.get("error_category") or ""),
        "source_bmk": str(doc.get("source_bmk") or ""),
        "target": target,
        "extracted": graded["extracted"],
        "acc": float(graded["acc"]),
        "has_closed_think": bool(graded["has_closed_think"]),
    }
    return {
        "rule_acc": rec,
        "fgr_rule_acc": rec,
        "hallu_rule_acc": rec,
        "count_rule_acc": rec,
    }


def _mean_for_cat(items: list[dict[str, Any]], cat: str | None = None) -> float:
    vals = [float(x["acc"]) for x in items if cat is None or x.get("error_category") == cat]
    return sum(vals) / len(vals) if vals else 0.0


def agg_rule_acc(items: list[dict[str, Any]]) -> float:
    return _mean_for_cat(items, None)


def agg_fgr_rule_acc(items: list[dict[str, Any]]) -> float:
    return _mean_for_cat(items, "fine_grained_recognition_error")


def agg_hallu_rule_acc(items: list[dict[str, Any]]) -> float:
    return _mean_for_cat(items, "hallucination")


def agg_count_rule_acc(items: list[dict[str, Any]]) -> float:
    return _mean_for_cat(items, "visual_counting_error")
