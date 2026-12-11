"""Deterministic rule/verifier graders for inline RL OOD validation benchmarks.

Supports:
- `eval_zoombench_mcq`: ZoomBench multiple-choice (option letter extraction).
- `eval_zoombench_blank`: ZoomBench open-ended/blank (boxed + fallback math_verify/string).
- `eval_mathvision`: MathVision-testmini (MC option letter/text + numeric/string math_verify).
- `eval_mm_ifeval_p`: MM-IFEval-500-lite P-Level answer coverage rule check.
- `eval_mm_ifeval_c`: MM-IFEval-500-lite C-Level programmatic `rule_based` constraint check
  (using the official MM-IFEval `function_and_compare` checkers).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

import nltk

from .math_verify_reward_type_boxed import (
    _extract_boxed_contents,
    acc_reward as _vero_acc_reward,
)

for _env_key in ("NLTK_DATA_PATH", "NLTK_DATA"):
    _nltk_dir = os.environ.get(_env_key)
    if _nltk_dir and _nltk_dir not in nltk.data.path:
        nltk.data.path.append(_nltk_dir)

EVAL_REWARD_TYPES = frozenset(
    {
        "eval_zoombench_mcq",
        "eval_zoombench_blank",
        "eval_mathvision",
        "eval_mm_ifeval_p",
        "eval_mm_ifeval_c",
    }
)

EVAL_BOXED_REWARD_TYPES = frozenset(
    {
        "eval_zoombench_mcq",
        "eval_zoombench_blank",
        "eval_mathvision",
    }
)


# ---------------------------------------------------------------------------
# STEM / MC helpers (aligned with eval/lmms_tasks/common.py)
# ---------------------------------------------------------------------------


def _extract_boxed_or_tail(post_think: str) -> str:
    boxed = _extract_boxed_contents(post_think)
    if boxed and boxed[-1].strip():
        return boxed[-1].strip()
    return post_think.strip()


def extract_choice_letter(post_think: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Extract a multiple-choice option letter from post-</think> response."""
    candidate = _extract_boxed_or_tail(post_think)
    c_strip = candidate.strip().strip("().*: ")
    if len(c_strip) == 1 and c_strip.upper() in valid_letters:
        return c_strip.upper()
    m = re.match(r"^\(?([A-J])\)?(?:[\.\:\)\s]|$)", candidate.strip())
    if m and m.group(1).upper() in valid_letters:
        return m.group(1).upper()
    matches = list(
        re.finditer(
            r"(?:final\s+answer|correct\s+(?:answer|choice|option)|answer|option|choice)"
            r"\s*(?:is|:|=)\s*\**\(?([A-J])\)?\**(?:\b|$)",
            post_think,
            re.IGNORECASE,
        )
    )
    if matches:
        letter = matches[-1].group(1).upper()
        if letter in valid_letters:
            return letter
    for line in reversed(post_think.splitlines()):
        s = line.strip().strip("*.:() ")
        if len(s) == 1 and s.upper() in valid_letters:
            return s.upper()
    return None


def grade_stem_post_think(post: str, target: str, options: list[str] | None = None) -> float:
    """Deterministic rule + math_verify grading on post-</think> text."""
    post = str(post or "").strip()
    if not post:
        return 0.0

    target_clean = str(target or "").strip()
    extracted = _extract_boxed_or_tail(post)

    # 1. Multiple-choice case
    if options and len(options) > 0:
        valid_letters = "ABCDEFGHIJ"[: len(options)]
        target_letter: str | None = None
        if len(target_clean) == 1 and target_clean.upper() in valid_letters:
            target_letter = target_clean.upper()
        else:
            for idx, opt in enumerate(options):
                if str(opt).strip().lower() == target_clean.lower():
                    target_letter = valid_letters[idx]
                    break
        pred_letter = extract_choice_letter(post, valid_letters=valid_letters)
        if target_letter is not None and pred_letter is not None:
            return 1.0 if pred_letter == target_letter else 0.0
        if target_letter is not None:
            opt_text = str(options[valid_letters.index(target_letter)]).strip()
            if extracted.lower() == opt_text.lower():
                return 1.0

    # 2. Numeric / symbolic / string match inside \boxed{}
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
            return 1.0
        score_str = float(
            _vero_acc_reward(
                predict_str=post,
                ground_truth=target_clean,
                use_boxed=True,
                extra_info={"reward_type": "string_match"},
            )
        )
        if score_str >= 1.0 - 1e-6:
            return 1.0

    # 3. Fallback without strict \boxed{} wrapper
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
        return 1.0
    score_fb_str = float(
        _vero_acc_reward(
            predict_str=f"\\boxed{{{fallback_pred}}}",
            ground_truth=target_clean,
            use_boxed=True,
            extra_info={"reward_type": "string_match"},
        )
    )
    return 1.0 if score_fb_str >= 1.0 - 1e-6 else 0.0


# ---------------------------------------------------------------------------
# MM-IFEval rule_based constraint checkers (official function_and_compare.py)
# ---------------------------------------------------------------------------


def _clean_lines(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _split_paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", _clean_lines(text)) if p.strip()]


def check_whether_response_paragraph_number_in_range(response: str, lower_bound: int, upper_bound: int) -> bool:
    return lower_bound <= len(_split_paragraphs(response)) <= upper_bound


def check_whether_response_sentence_number_in_range(response: str, lower_bound: int, upper_bound: int) -> bool:
    return lower_bound <= len(nltk.sent_tokenize(_clean_lines(response))) <= upper_bound


def check_whether_each_paragraph_sentence_number_in_range(response: str, lower_bound: int, upper_bound: int) -> bool:
    for paragraph in _split_paragraphs(response):
        count = len(nltk.sent_tokenize(paragraph))
        if count < lower_bound or count > upper_bound:
            return False
    return True


def check_whether_each_paragraph_sentence_number_in_range_list(response: str, ranges: list[list[int]]) -> bool:
    paragraphs = _split_paragraphs(response)
    if len(paragraphs) != len(ranges):
        return False
    for paragraph, (lower_bound, upper_bound) in zip(paragraphs, ranges):
        if not (lower_bound <= len(nltk.sent_tokenize(paragraph)) <= upper_bound):
            return False
    return True


def check_whether_response_word_count_in_range(response: str, lower_bound: int, upper_bound: int) -> bool:
    response_clean = re.sub(r"[^\w\s.-]", "", response)
    return lower_bound <= len(response_clean.split()) <= upper_bound


def check_whether_each_paragraph_word_count_in_range(response: str, lower_bound: int, upper_bound: int) -> bool:
    for paragraph in _split_paragraphs(response):
        paragraph_clean = re.sub(r"[^\w\s.-]", "", paragraph)
        if not (lower_bound <= len(paragraph_clean.split()) <= upper_bound):
            return False
    return True


def check_whether_whole_response_not_contain_certain_substrings(response: str, substrings: list[str]) -> bool:
    return all(substring not in response for substring in substrings)


def check_whether_whole_response_not_contain_certain_substring(response: str, substring: str) -> bool:
    return substring not in response


def check_whether_each_sentence_begin_with_certain_substring(response: str, substring: str) -> bool:
    sentences = nltk.sent_tokenize(_clean_lines(response))
    return all(sentence.startswith(substring) for sentence in sentences)


def check_whether_each_paragraph_begin_with_certain_substring(response: str, substring: str) -> bool:
    return all(paragraph.startswith(substring) for paragraph in _split_paragraphs(response))


def check_whether_each_paragraph_end_with_certain_substring(response: str, substring: str) -> bool:
    return all(paragraph.endswith(substring) for paragraph in _split_paragraphs(response))


def check_whether_each_sentence_end_with_certain_substring(response: str, substring: str) -> bool:
    sentences = nltk.sent_tokenize(_clean_lines(response))
    return all(sentence.endswith(substring) for sentence in sentences)


def check_whether_whole_response_begin_with_certain_substring(response: str, substring: str) -> bool:
    return response.strip().startswith(substring)


def check_whether_whole_response_end_with_certain_substring(response: str, substring: str) -> bool:
    return response.strip().endswith(substring)


def check_whether_each_keyword_in_list_metioned_in_range(
    response: str, keywords: list[str], lower_bound_times: int, upper_bound_times: int
) -> bool:
    response_lower = _clean_lines(response).lower()
    for keyword in keywords:
        matches = re.findall(r"\b" + re.escape(keyword.lower()) + r"\b", response_lower)
        if len(matches) < lower_bound_times or len(matches) > upper_bound_times:
            return False
    return True


def check_whether_total_keyword_in_list_metioned_in_range(
    response: str, keywords: list[str], lower_bound_times: int, upper_bound_times: int
) -> bool:
    response_lower = _clean_lines(response).lower()
    count = 0
    for keyword in keywords:
        count += len(re.findall(r"\b" + re.escape(keyword.lower()) + r"\b", response_lower))
    return lower_bound_times <= count <= upper_bound_times


def check_percentage_number_precision_in_response(response: str, precision: int) -> bool:
    for num_str in re.findall(r"(\d+\.\d+|\d+)\s*%", response):
        if "." not in num_str:
            return False
        if len(num_str.split(".")[1]) != precision:
            return False
    return True


def check_number_precision_in_response(response: str, precision: int) -> bool:
    number_pattern = r"""
        (?<!\w)
        [+-]?
        (?:
            \d{1,3}(?:,\d{3})*(?:\.\d+)?
            | \d+\.\d+
            | \.\d+
            | \d+
        )
        (?:[eE][+-]?\d+)?
        %?
        (?!\w)
    """
    for match in re.finditer(number_pattern, response, flags=re.VERBOSE):
        clean_num = match.group().replace(",", "").rstrip("%")
        mantissa = re.split(r"[eE]", clean_num)[0] if "e" in clean_num.lower() else clean_num
        if "." in mantissa:
            if len(mantissa.split(".")[-1]) != precision:
                return False
        elif precision != 0:
            return False
    return True


def check_whether_has_no_arabic_number_in_response(response: str) -> bool:
    number_pattern = r"""
        (?<![.\w])
        (?:
            \d{1,3}(?:,\d{3})+(?:\.\d+)?%?    |
            \d+\.\d+%?                        |
            \d+%?                             |
            \d+(?:\.\d+)?(?:[eE][+-]?\d+)
        )
        (?![.\w])
    """
    return len(re.findall(number_pattern, response, flags=re.IGNORECASE | re.VERBOSE)) == 0


_MM_IFEVAL_FUNCS: dict[str, Callable[..., bool]] = {
    "check_whether_response_paragraph_number_in_range": check_whether_response_paragraph_number_in_range,
    "check_whether_response_sentence_number_in_range": check_whether_response_sentence_number_in_range,
    "check_whether_each_paragraph_sentence_number_in_range": check_whether_each_paragraph_sentence_number_in_range,
    "check_whether_each_paragraph_sentence_number_in_range_list": check_whether_each_paragraph_sentence_number_in_range_list,
    "check_whether_response_word_count_in_range": check_whether_response_word_count_in_range,
    "check_whether_each_paragraph_word_count_in_range": check_whether_each_paragraph_word_count_in_range,
    "check_whether_whole_response_not_contain_certain_substrings": check_whether_whole_response_not_contain_certain_substrings,
    "check_whether_whole_response_not_contain_certain_substring": check_whether_whole_response_not_contain_certain_substring,
    "check_whether_each_sentence_begin_with_certain_substring": check_whether_each_sentence_begin_with_certain_substring,
    "check_whether_each_paragraph_begin_with_certain_substring": check_whether_each_paragraph_begin_with_certain_substring,
    "check_whether_each_paragraph_end_with_certain_substring": check_whether_each_paragraph_end_with_certain_substring,
    "check_whether_each_sentence_end_with_certain_substring": check_whether_each_sentence_end_with_certain_substring,
    "check_whether_whole_response_begin_with_certain_substring": check_whether_whole_response_begin_with_certain_substring,
    "check_whether_whole_response_end_with_certain_substring": check_whether_whole_response_end_with_certain_substring,
    "check_whether_each_keyword_in_list_metioned_in_range": check_whether_each_keyword_in_list_metioned_in_range,
    "check_whether_total_keyword_in_list_metioned_in_range": check_whether_total_keyword_in_list_metioned_in_range,
    "check_percentage_number_precision_in_response": check_percentage_number_precision_in_response,
    "check_number_precision_in_response": check_number_precision_in_response,
    "check_whether_has_no_arabic_number_in_response": check_whether_has_no_arabic_number_in_response,
}


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def grade_mm_ifeval_p(post_think: str, answer_raw: Any) -> float:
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


def grade_mm_ifeval_c(post_think: str, constraints_raw: Any) -> float:
    if not post_think:
        return 0.0
    try:
        constraints = json.loads(constraints_raw) if isinstance(constraints_raw, str) else constraints_raw
    except Exception:
        return 0.0
    if not isinstance(constraints, list):
        return 0.0
    scores: list[float] = []
    for cons in constraints:
        if not isinstance(cons, dict):
            continue
        judge = cons.get("judge") or {}
        if judge.get("method") != "rule_based":
            continue
        ok = True
        for func_dict in judge.get("verify_funcs") or []:
            fn = _MM_IFEVAL_FUNCS.get(func_dict.get("func", ""))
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
    return sum(scores) / len(scores) if scores else 0.0


def grade_eval_benchmark(reward_type: str, post_think: str, ground_truth: str, extra_info: dict[str, Any]) -> float:
    """Dispatch inline OOD eval benchmark grading on post-</think> answer text."""
    if reward_type == "eval_zoombench_mcq":
        pred_letter = extract_choice_letter(post_think, valid_letters="ABCDEFGH")
        return 1.0 if pred_letter == str(ground_truth).strip().upper() else 0.0

    if reward_type == "eval_zoombench_blank":
        return grade_stem_post_think(post_think, str(ground_truth).strip(), options=None)

    if reward_type == "eval_mathvision":
        options = None
        target = str(ground_truth).strip()
        raw_ans = extra_info.get("answer")
        if isinstance(raw_ans, str) and raw_ans.startswith("{"):
            try:
                payload = json.loads(raw_ans)
                if isinstance(payload, dict):
                    opts = payload.get("options")
                    if isinstance(opts, list) and len(opts) > 0:
                        options = [str(o) for o in opts]
                    if payload.get("target") is not None:
                        target = str(payload["target"]).strip()
            except Exception:
                pass
        return grade_stem_post_think(post_think, target, options=options)

    if reward_type == "eval_mm_ifeval_p":
        raw_ans = extra_info.get("answer", ground_truth)
        if isinstance(raw_ans, str) and raw_ans.startswith("{"):
            try:
                payload = json.loads(raw_ans)
                if isinstance(payload, dict) and "answer" in payload:
                    raw_ans = payload["answer"]
            except Exception:
                pass
        return grade_mm_ifeval_p(post_think, raw_ans)

    if reward_type == "eval_mm_ifeval_c":
        raw_cons = extra_info.get("answer", ground_truth)
        if isinstance(raw_cons, str) and raw_cons.startswith("{"):
            try:
                payload = json.loads(raw_cons)
                if isinstance(payload, dict) and "constraints" in payload:
                    raw_cons = payload["constraints"]
            except Exception:
                pass
        return grade_mm_ifeval_c(post_think, raw_cons)

    raise ValueError(f"Unsupported eval reward_type: {reward_type}")
