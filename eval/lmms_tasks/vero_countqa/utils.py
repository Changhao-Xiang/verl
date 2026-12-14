"""Offline lmms-eval task for CountQA (Thinking Mode, Vero system prompt)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Optional

import datasets

_TASKS_ROOT = Path(__file__).resolve().parents[1]
if str(_TASKS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASKS_ROOT))

from common import (  # noqa: E402
    build_chat_messages,
    extract_boxed_or_tail,
    load_vero_system_prompt,
    strip_thinking,
    to_pil_rgb,
)

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_INT_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d,])|(?<![\d.])\d+(?!\.\d)")
_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _expand(batch: dict[str, list[Any]], indices: list[int]) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {
            k: [] for k in ("image", "question", "answer", "image_index", "qa_index", "is_focused")
        }
        for row, image_index in enumerate(indices):
            for qa_index, (q, a) in enumerate(zip(batch["questions"][row], batch["answers"][row])):
                out["image"].append(batch["image"][row])
                out["question"].append(str(q).strip())
                out["answer"].append(str(a).strip())
                out["image_index"].append(image_index)
                out["qa_index"].append(qa_index)
                out["is_focused"].append(bool(batch["is_focused"][row]))
        return out

    return dataset.map(_expand, batched=True, batch_size=16, with_indices=True, remove_columns=dataset.column_names)


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    return f"{doc['question']}\nProvide the exact count as a single integer inside \\boxed{{}}."


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=load_vero_system_prompt())


def parse_count(response: str) -> Optional[int]:
    post, _ = strip_thinking(response)
    if not post:
        return None
    # Prefer \boxed{...} if present; otherwise search post-</think> text
    boxed = extract_boxed_or_tail(post)
    for text in (boxed, post):
        m = _INT_RE.search(text)
        if m:
            return int(m.group().replace(",", ""))
        w = _WORD_RE.search(text)
        if w:
            return _NUMBER_WORDS[w.group(1).lower()]
    return None


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, dict[str, Any]]:
    pred = parse_count(results[0] if results else "")
    target = int(doc["answer"])
    rec = {
        "image_index": doc["image_index"],
        "qa_index": doc["qa_index"],
        "is_focused": bool(doc["is_focused"]),
        "target": target,
        "pred": pred,
        "correct": pred == target,
        "off_by_one": pred is not None and abs(pred - target) <= 1,
    }
    return {m: rec for m in ("countqa_acc", "countqa_off_by_one_acc", "countqa_focused_acc", "countqa_unfocused_acc")}


def _mean(vals: list[bool]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def agg_acc(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results])


def agg_off_by_one(results: list[dict[str, Any]]) -> float:
    return _mean([r["off_by_one"] for r in results])


def agg_focused(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if r["is_focused"]])


def agg_unfocused(results: list[dict[str, Any]]) -> float:
    return _mean([r["correct"] for r in results if not r["is_focused"]])
