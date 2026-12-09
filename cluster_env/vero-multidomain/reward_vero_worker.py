"""Spawned CPU worker for Vero-template multi-domain reward grading."""

import os
import threading


def initialize_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"


def score_payload(payload):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Vero reward must run on the process main thread")
    from reward_vero import compute_score

    result = compute_score(**payload)
    score = float(result["score"])
    if not (0.0 <= score <= 1.0):
        raise RuntimeError(f"Out-of-range Vero reward score: {score}")
    result.update(
        reward_backend="vero_spawn_process",
        reward_worker_pid=os.getpid(),
        reward_grading_ok=1,
    )
    return result
