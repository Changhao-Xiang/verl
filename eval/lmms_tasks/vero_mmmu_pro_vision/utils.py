"""Offline lmms-eval task for MMMU-Pro vision (10 options, 1,730 rows)."""

from __future__ import annotations

import ast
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


def _parse_options(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return []


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    opts = _parse_options(doc.get("options"))
    valid = ", ".join(chr(65 + i) for i in range(len(opts))) if opts else "A-J"
    return (
        f"Answer the multiple-choice question shown in the image (valid options: {valid}). "
        "Put the final option letter inside \\boxed{}."
    )


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred_raw = results[0] if results else ""
    post, _ = strip_thinking(pred_raw)
    opts = _parse_options(doc.get("options"))
    valid = "ABCDEFGHIJ"[: max(len(opts), 10)]
    pred = extract_choice_letter(post, valid_letters=valid)
    target = str(doc["answer"]).strip().upper()
    return {"acc": 1.0 if pred == target else 0.0}
