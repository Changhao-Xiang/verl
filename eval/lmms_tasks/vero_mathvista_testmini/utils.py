"""Offline lmms-eval task for MathVista testmini (1,000 rows, deterministic math_verify/MC)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import build_chat_messages, grade_stem_response, load_vero_system_prompt, to_pil_rgb  # noqa: E402


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["decoded_image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    choices = list(doc.get("choices") or [])
    q = str(doc.get("question") or "").strip()
    if choices:
        opts_txt = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
        return f"{q}\n\nOptions:\n{opts_txt}\n\nPut the final option letter inside \\boxed{{}}."
    query = str(doc.get("query") or q).strip()
    return f"{query}\n\nPut your final answer inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["decoded_image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = results[0] if results else ""
    choices = list(doc.get("choices") or [])
    scored = grade_stem_response(pred, str(doc["answer"]), options=choices if choices else None)
    return {"acc": float(scored["acc"])}
