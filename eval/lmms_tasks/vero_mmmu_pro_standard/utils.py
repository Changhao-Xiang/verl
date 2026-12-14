"""Offline lmms-eval task for MMMU-Pro standard (10 options, 1,730 rows, multi-image)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import (  # noqa: E402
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
    imgs = []
    for i in range(1, 8):
        val = doc.get(f"image_{i}")
        if val is not None:
            imgs.append(to_pil_rgb(val))
    return imgs


def doc_to_text(doc: dict[str, Any]) -> str:
    q = str(doc["question"]).strip()
    opts = _parse_options(doc.get("options"))
    opts_txt = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts))
    return f"{q}\n\nOptions:\n{opts_txt}\n\nPut the final option letter inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    imgs = doc_to_visual(doc)
    content: list[dict[str, Any]] = [{"type": "image", "url": im} for im in imgs]
    content.append({"type": "text", "text": doc_to_text(doc)})
    return [
        {"role": "system", "content": [{"type": "text", "text": load_vero_system_prompt()}]},
        {"role": "user", "content": content},
    ]


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred_raw = results[0] if results else ""
    post, _ = strip_thinking(pred_raw)
    opts = _parse_options(doc.get("options"))
    valid = "ABCDEFGHIJ"[: max(len(opts), 10)]
    pred = extract_choice_letter(post, valid_letters=valid)
    target = str(doc["answer"]).strip().upper()
    return {"acc": 1.0 if pred == target else 0.0}
