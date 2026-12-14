"""Offline IFBench (300 prompts, 58 OOD programmatic constraints) task for lmms-eval.

Uses vendored AllenAI IFBench verifiers in ``eval/third_party/ifbench``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from common import strip_thinking

_THIRD_PARTY_DIR = Path(__file__).resolve().parents[2] / "third_party"
if str(_THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY_DIR))

from ifbench import instructions_registry  # noqa: E402


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return []


def doc_to_text(doc: dict[str, Any]) -> str:
    return str(doc["prompt"])


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    # Pure-text IFBench: do not prepend \boxed{} system prompt so formatting constraints stay unconflicted.
    return [
        {
            "role": "user",
            "content": [{"type": "text", "text": doc_to_text(doc)}],
        }
    ]


def _clean_kwargs(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if v is not None}


def _build_loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    return [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]


def _eval_ifbench_item(prompt: str, instruction_id_list: list[str], kwargs_list: list[dict[str, Any]], response: str) -> tuple[list[bool], list[bool]]:
    strict_list: list[bool] = []
    loose_list: list[bool] = []
    variants = _build_loose_variants(response) if response and response.strip() else []

    for idx, instruction_id in enumerate(instruction_id_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)
        kw = _clean_kwargs(kwargs_list[idx] if idx < len(kwargs_list) else {})
        instruction.build_description(**kw)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=prompt)

        def _safe_check(text: str) -> bool:
            if not text or not text.strip():
                return False
            try:
                return bool(instruction.check_following(text))
            except Exception:
                return False

        strict_ok = _safe_check(response)
        strict_list.append(strict_ok)

        if strict_ok:
            loose_list.append(True)
        else:
            loose_ok = any(_safe_check(v) for v in variants)
            loose_list.append(loose_ok)

    return strict_list, loose_list


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    pred = results[0] if results else ""
    post, has_think = strip_thinking(pred)
    inst_ids = list(doc.get("instruction_id_list") or [])
    kwargs_list = list(doc.get("kwargs") or [])

    if not inst_ids:
        strict_list, loose_list = [], []
    else:
        strict_list, loose_list = _eval_ifbench_item(str(doc["prompt"]), inst_ids, kwargs_list, post)

    payload = {
        "key": str(doc.get("key", "")),
        "prompt_strict": 1.0 if (strict_list and all(strict_list)) else 0.0,
        "prompt_loose": 1.0 if (loose_list and all(loose_list)) else 0.0,
        "inst_strict": [1.0 if x else 0.0 for x in strict_list],
        "inst_loose": [1.0 if x else 0.0 for x in loose_list],
        "has_closed_think": has_think,
    }
    return {
        "prompt_level_loose_acc": payload,
        "prompt_level_strict_acc": payload,
        "inst_level_loose_acc": payload,
        "inst_level_strict_acc": payload,
    }


def agg_prompt_loose(items: list[dict[str, Any]]) -> float:
    return sum(x["prompt_loose"] for x in items) / max(len(items), 1)


def agg_prompt_strict(items: list[dict[str, Any]]) -> float:
    return sum(x["prompt_strict"] for x in items) / max(len(items), 1)


def agg_inst_loose(items: list[dict[str, Any]]) -> float:
    flat = [v for x in items for v in x["inst_loose"]]
    return sum(flat) / max(len(flat), 1)


def agg_inst_strict(items: list[dict[str, Any]]) -> float:
    flat = [v for x in items for v in x["inst_strict"]]
    return sum(flat) / max(len(flat), 1)
