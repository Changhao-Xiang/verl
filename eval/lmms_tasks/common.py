"""Shared helpers for offline Vero multi-domain lmms-eval tasks."""

from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import Image

Image.MAX_IMAGE_PIXELS = 300_000_000

REPO_ROOT = Path(__file__).resolve().parents[2]
VERO_DIR = REPO_ROOT / "cluster_env" / "vero-multidomain"
if str(VERO_DIR) not in sys.path:
    sys.path.insert(0, str(VERO_DIR))

from vero_reward.math_verify_reward_type_boxed import (  # noqa: E402
    _extract_boxed_contents,
    acc_reward as _vero_acc_reward,
)

_VERO_SYS_PROMPT: Optional[str] = None
_OUTER_ANSWER_RE = re.compile(r"^\s*<answer>(.*?)</answer>\s*$", re.DOTALL)
_LETTER_CHOICE_RE = re.compile(r"(?:^|\b)(?:option\s+|choice\s+|answer\s*(?:is|:)?\s*)?\(?([A-J])\)?(?:\b|$)", re.IGNORECASE)


def load_vero_system_prompt() -> str:
    global _VERO_SYS_PROMPT
    if _VERO_SYS_PROMPT is None:
        _VERO_SYS_PROMPT = (VERO_DIR / "vero_system_prompt.txt").read_text(encoding="utf-8").strip()
    return _VERO_SYS_PROMPT


def to_pil_rgb(img_obj: Any) -> Image.Image:
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
        return Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    if isinstance(img_obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_obj)).convert("RGB")
    if isinstance(img_obj, str):
        if os.path.isfile(img_obj):
            return Image.open(img_obj).convert("RGB")
        import base64

        b64 = img_obj.split(",", 1)[-1] if img_obj.startswith("data:image") else img_obj
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    raise ValueError(f"Unsupported image object type: {type(img_obj)}")


def strip_thinking(response: str) -> tuple[str, bool]:
    """Return (post_think_text, has_closed_think)."""
    text = str(response or "").strip()
    if "</think>" in text:
        post = text.rsplit("</think>", 1)[-1].strip()
        m = _OUTER_ANSWER_RE.match(post)
        if m:
            post = m.group(1).strip()
        return post, True
    return text, False


def extract_boxed_or_tail(post_think: str) -> str:
    boxed = _extract_boxed_contents(post_think)
    if boxed and boxed[-1].strip():
        return boxed[-1].strip()
    return post_think.strip()


def extract_choice_letter(post_think: str, valid_letters: str = "ABCDEFGHIJ") -> Optional[str]:
    """Extract a multiple-choice option letter from post-</think> response."""
    candidate = extract_boxed_or_tail(post_think)
    c_strip = candidate.strip().strip("().*: ")
    if len(c_strip) == 1 and c_strip.upper() in valid_letters:
        return c_strip.upper()
    # Leading letter like "B. ..." or "(B) ..."
    m = re.match(r"^\(?([A-J])\)?(?:[\.\:\)\s]|$)", candidate.strip())
    if m and m.group(1).upper() in valid_letters:
        return m.group(1).upper()
    # Explicit "answer is B" / "choice: B" patterns near the end
    matches = list(
        re.finditer(
            r"(?:final\s+answer|correct\s+(?:answer|choice|option)|answer|option|choice)\s*(?:is|:|=)\s*\**\(?([A-J])\)?\**(?:\b|$)",
            post_think,
            re.IGNORECASE,
        )
    )
    if matches:
        letter = matches[-1].group(1).upper()
        if letter in valid_letters:
            return letter
    # Fallback: last standalone capital letter line
    for line in reversed(post_think.splitlines()):
        s = line.strip().strip("*.:() ")
        if len(s) == 1 and s.upper() in valid_letters:
            return s.upper()
    return None


def grade_stem_response(response: str, target: str, options: Optional[list[str]] = None) -> dict[str, Any]:
    """Deterministic rule + math_verify grading for Thinking-mode STEM/MC benchmarks."""
    post, has_think = strip_thinking(response)
    if not post:
        return {"acc": 0.0, "has_closed_think": has_think, "extracted": ""}

    target_clean = str(target or "").strip()
    extracted = extract_boxed_or_tail(post)

    # 1. Multiple-choice case
    if options and len(options) > 0:
        valid_letters = "ABCDEFGHIJ"[: len(options)]
        # Target may be a letter ("A") or the option text itself (MathVista stores option text)
        target_letter: Optional[str] = None
        if len(target_clean) == 1 and target_clean.upper() in valid_letters:
            target_letter = target_clean.upper()
        else:
            for idx, opt in enumerate(options):
                if str(opt).strip().lower() == target_clean.lower():
                    target_letter = valid_letters[idx]
                    break
        pred_letter = extract_choice_letter(post, valid_letters=valid_letters)
        if target_letter is not None and pred_letter is not None:
            return {
                "acc": 1.0 if pred_letter == target_letter else 0.0,
                "has_closed_think": has_think,
                "extracted": pred_letter,
            }
        # Also allow exact option-text match inside \boxed{}
        if target_letter is not None:
            opt_text = str(options[valid_letters.index(target_letter)]).strip()
            if extracted.lower() == opt_text.lower():
                return {"acc": 1.0, "has_closed_think": has_think, "extracted": extracted}

    # 2. Numeric / symbolic / string match via Vero's math_verify verifier
    boxed = _extract_boxed_contents(post)
    if boxed and boxed[-1].strip():
        score = float(
            _vero_acc_reward(
                predict_str=post,
                ground_truth=target_clean,
                use_boxed=True,
                extra_info={"reward_type": "numeric"},
            )
        )
        if score >= 1.0 - 1e-6:
            return {"acc": 1.0, "has_closed_think": has_think, "extracted": extracted}
        score_str = float(
            _vero_acc_reward(
                predict_str=post,
                ground_truth=target_clean,
                use_boxed=True,
                extra_info={"reward_type": "string_match"},
            )
        )
        if score_str >= 1.0 - 1e-6:
            return {"acc": 1.0, "has_closed_think": has_think, "extracted": extracted}

    # Fallback without strict boxed requirement (for models that omit \boxed{} on OOD benchmarks)
    fallback_pred = extracted if len(extracted) <= 120 else post.splitlines()[-1].strip()
    score_fb = float(
        _vero_acc_reward(
            predict_str=f"\\boxed{{{fallback_pred}}}",
            ground_truth=target_clean,
            use_boxed=True,
            extra_info={"reward_type": "numeric"},
        )
    )
    if score_fb >= 1.0 - 1e-6:
        return {"acc": 1.0, "has_closed_think": has_think, "extracted": fallback_pred}
    score_fb_str = float(
        _vero_acc_reward(
            predict_str=f"\\boxed{{{fallback_pred}}}",
            ground_truth=target_clean,
            use_boxed=True,
            extra_info={"reward_type": "string_match"},
        )
    )
    return {"acc": 1.0 if score_fb_str >= 1.0 - 1e-6 else 0.0, "has_closed_think": has_think, "extracted": fallback_pred}


def build_chat_messages(image: Image.Image, user_text: str, system_prompt: Optional[str] = None) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    msgs.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image},
                {"type": "text", "text": user_text},
            ],
        }
    )
    return msgs
