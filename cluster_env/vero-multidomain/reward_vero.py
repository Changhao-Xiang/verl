"""Unified post-</think> Vero reward for multi-domain RLVR (perception, reasoning, IF).

Grades directly on the final answer outside `<think>...</think>` (no `<answer>`
wrapper tags required), reusing Vero's domain-specific accuracy verifiers
(`vero_reward.math_verify_reward_type_boxed.acc_reward`) for counting, STEM
(numeric / multiple_choice / string_match), and instruction following.
"""

import os
import re
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from vero_reward.eval_benchmarks import (
    EVAL_BOXED_REWARD_TYPES,
    EVAL_REWARD_TYPES,
    grade_eval_benchmark,
)
from vero_reward.math_verify_reward_type_boxed import (
    _BOXED_REWARD_TYPES,
    _extract_boxed_contents,
    _extract_reward_type,
    acc_reward as _vero_acc_reward,
)

_OUTER_ANSWER_RE = re.compile(r"^\s*<answer>(.*?)</answer>\s*$", re.DOTALL)


def _split_think_and_answer(solution_str: str) -> tuple[str, str, bool]:
    """Split response into (think_content, post_think_answer, has_closed_think).

    Handles Qwen3.5 chat templates that pre-fill `<think>\\n` in the prompt so the
    generated completion only contains the closing `</think>` tag.
    """
    text = str(solution_str or "").strip()
    if not text or "</think>" not in text:
        return "", "", False

    think_raw, answer_raw = text.rsplit("</think>", 1)
    think_clean = re.sub(r"^\s*<think>", "", think_raw, count=1).strip()
    answer_clean = answer_raw.strip()

    # Defensively unwrap accidental outer <answer>...</answer> tags if emitted.
    m = _OUTER_ANSWER_RE.match(answer_clean)
    if m:
        answer_clean = m.group(1).strip()

    return think_clean, answer_clean, True


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    info = dict(extra_info) if isinstance(extra_info, dict) else {}
    if not str(info.get("reward_type") or "").strip():
        info["reward_type"] = "string_match"

    format_score = float(os.getenv("VERO_FORMAT_SCORE", "0.2"))
    think_text, answer_text, has_closed_think = _split_think_and_answer(solution_str)

    if not has_closed_think or not answer_text:
        return {
            "score": 0.0,
            "accuracy": 0.0,
            "format": 0.0,
        }

    raw_reward_type = str(info.get("reward_type") or "").strip().lower()
    if raw_reward_type in EVAL_REWARD_TYPES:
        accuracy = float(grade_eval_benchmark(raw_reward_type, answer_text, str(ground_truth), info))
        if not think_text:
            formatting = 0.0
        elif raw_reward_type in EVAL_BOXED_REWARD_TYPES:
            boxed = _extract_boxed_contents(answer_text)
            formatting = 1.0 if (boxed and boxed[-1].strip()) else 0.5
        else:
            formatting = 1.0
        # For OOD eval benchmarks, expose pure accuracy as `score` so verl's
        # `val-core/<data_source>/reward/mean@1` directly tracks benchmark accuracy.
        return {
            "score": float(accuracy),
            "accuracy": float(accuracy),
            "format": float(formatting),
        }

    reward_type = _extract_reward_type(info)

    accuracy = float(
        _vero_acc_reward(
            predict_str=answer_text,
            ground_truth=str(ground_truth),
            use_boxed=True,
            extra_info=info,
        )
    )

    # Format reward: 1.0 if </think> is closed with non-empty thinking & answer
    # (plus a valid \boxed{...} for concise boxed reward types; 0.5 otherwise).
    if not think_text:
        formatting = 0.0
    elif reward_type in _BOXED_REWARD_TYPES:
        boxed = _extract_boxed_contents(answer_text)
        formatting = 1.0 if (boxed and boxed[-1].strip()) else 0.5
    else:
        formatting = 1.0

    score = (1.0 - format_score) * accuracy + format_score * formatting
    return {
        "score": float(score),
        "accuracy": float(accuracy),
        "format": float(formatting),
    }
