"""Offline MM-IFEval-500-lite task for lmms-eval.

Generates responses for all 500 items (296 main [79 P-Level + 217 C-Level] + 204 aux_cmp_gpt).
Computes deterministic metrics inline (P-Level answer coverage + C-Level rule_based constraints)
and logs clean post-</think> outputs for Stage 2 official VLM/LLM judge scoring via
``eval/score_mm_ifeval_judge.py``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from common import build_chat_messages, strip_thinking, to_pil_rgb

_THIRD_PARTY_DIR = Path(__file__).resolve().parents[2] / "third_party"
if str(_THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY_DIR))

from mm_ifeval import function_and_compare as _fc  # noqa: E402


def doc_to_visual(doc: dict[str, Any]) -> list[Any]:
    return [to_pil_rgb(doc["image"])]


def doc_to_text(doc: dict[str, Any]) -> str:
    return str(doc["question"]).strip()


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    # Do not prepend \boxed{} system prompt so C-Level format/style constraints stay unconflicted.
    return build_chat_messages(to_pil_rgb(doc["image"]), doc_to_text(doc), system_prompt=None)


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _eval_p_level_rule(post_think: str, answer_raw: Any) -> float:
    if not post_think:
        return 0.0
    try:
        gt_list = json.loads(answer_raw) if isinstance(answer_raw, str) else answer_raw
    except Exception:
        gt_list = [str(answer_raw)]
    if not isinstance(gt_list, list):
        gt_list = [str(gt_list)]
    gt_list = [str(x).strip() for x in gt_list if str(x).strip()]
    if not gt_list:
        return 0.0
    norm_pred = _normalize_text(post_think)
    norm_pred_nocomma = norm_pred.replace(",", "")
    for item in gt_list:
        ni = _normalize_text(item)
        if ni in norm_pred or ni.replace(",", "") in norm_pred_nocomma:
            continue
        return 0.0
    return 1.0


def _eval_c_level_rule_constraints(post_think: str, constraints_raw: Any) -> list[float]:
    try:
        constraints = json.loads(constraints_raw) if isinstance(constraints_raw, str) else constraints_raw
    except Exception:
        return []
    if not isinstance(constraints, list):
        return []
    scores: list[float] = []
    for cons in constraints:
        if not isinstance(cons, dict):
            continue
        judge = cons.get("judge") or {}
        if judge.get("method") != "rule_based":
            continue
        ok = True
        for func_dict in judge.get("verify_funcs") or []:
            fn = getattr(_fc, func_dict["func"], None)
            if fn is None:
                ok = False
                break
            try:
                if not fn(post_think, *(func_dict.get("params") or [])):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        scores.append(1.0 if ok else 0.0)
    return scores


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    pred = results[0] if results else ""
    post, has_think = strip_thinking(pred)
    tag = str(doc.get("tag") or "")
    infer_type = str(doc.get("infer_type") or "")

    p_score = None
    c_rule_scores: list[float] = []
    if infer_type == "main":
        if tag == "P-Level":
            p_score = _eval_p_level_rule(post, doc.get("answer"))
        else:
            c_rule_scores = _eval_c_level_rule_constraints(post, doc.get("constraints"))

    payload = {
        "index": doc.get("index"),
        "id": str(doc.get("id") or ""),
        "tag": tag,
        "infer_type": infer_type,
        "del_cons": doc.get("del_cons"),
        "p_score": p_score,
        "c_rule_scores": c_rule_scores,
        "has_closed_think": has_think,
    }
    return {
        "p_level_rule_acc": payload,
        "c_level_rule_acc": payload,
    }


def agg_p_level_rule(items: list[dict[str, Any]]) -> float:
    vals = [x["p_score"] for x in items if x["p_score"] is not None]
    return sum(vals) / max(len(vals), 1)


def agg_c_level_rule(items: list[dict[str, Any]]) -> float:
    flat = [v for x in items for v in (x.get("c_rule_scores") or [])]
    return sum(flat) / max(len(flat), 1)
