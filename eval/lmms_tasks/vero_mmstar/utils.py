"""Offline lmms-eval task for MMStar (1,500 rows, MC letter extraction after </think>)."""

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


def _unquote(val: Any) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    return s.strip()


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    q = _unquote(doc["question"])
    return f"{q}\n\nPut the final option letter inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def doc_to_target(doc: dict[str, Any]) -> str:
    return _unquote(doc["answer"]).upper()


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred_raw = results[0] if results else ""
    post, _ = strip_thinking(pred_raw)
    pred_letter = extract_choice_letter(post, valid_letters="ABCD")
    target = doc_to_target(doc)
    return {"acc": 1.0 if pred_letter == target else 0.0}
