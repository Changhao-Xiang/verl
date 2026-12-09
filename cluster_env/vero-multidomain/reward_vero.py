"""Unified Vero-template reward for multi-domain RLVR (perception, reasoning, IF).

Uses official Vero <think>...</think><answer>...</answer> (+ \\boxed{} for concise
answer types) verification via `vero_reward.math_verify_reward_type_boxed`.
"""

import os
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from vero_reward.math_verify_reward_type_boxed import compute_score as _vero_compute_score


def _normalize_vero_response(solution_str: str) -> str:
    """Restore leading <think> if the chat template pre-filled it in the prompt."""
    text = str(solution_str or "").strip()
    if "</think>" in text and "<think>" not in text:
        text = "<think>\n" + text
    return text


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    info = dict(extra_info) if isinstance(extra_info, dict) else {}
    if not str(info.get("reward_type") or "").strip():
        info["reward_type"] = "string_match"

    format_score = float(os.getenv("VERO_FORMAT_SCORE", "0.2"))
    normalized = _normalize_vero_response(solution_str)
    result = _vero_compute_score(
        predict_str=normalized,
        ground_truth=str(ground_truth),
        use_boxed=True,
        format_score=format_score,
        extra_info=info,
    )
    return {
        "score": float(result["score"]),
        "accuracy": float(result["accuracy"]),
        "format": float(result["format"]),
    }
