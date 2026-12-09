"""Async verl reward adapter wrapping Vero-template multi-domain scoring."""

import asyncio
import atexit
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from reward_vero_worker import initialize_worker, score_payload

_pool = None
_gate = None


def _get_pool():
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
        )
    return _pool


def shutdown_pool():
    global _pool
    pool, _pool = _pool, None
    if pool is not None:
        for process in list((getattr(pool, "_processes", None) or {}).values()):
            if process.is_alive():
                process.terminate()
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(shutdown_pool)


async def run_payload(payload, timeout_seconds=None):
    global _gate
    if _gate is None:
        _gate = asyncio.Lock()
    timeout_seconds = timeout_seconds or float(os.getenv("VERO_REWARD_TIMEOUT_SECONDS", "30"))
    async with _gate:
        future = asyncio.get_running_loop().run_in_executor(_get_pool(), score_payload, payload)
        try:
            return await asyncio.wait_for(future, timeout=timeout_seconds)
        except Exception:
            shutdown_pool()
            return {
                "score": 0.0,
                "accuracy": 0.0,
                "format": 0.0,
                "reward_backend": "vero_spawn_process",
                "reward_grading_ok": 0,
            }


async def compute_score_async(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return await run_payload(
        {
            "data_source": data_source,
            "solution_str": solution_str,
            "ground_truth": ground_truth,
            "extra_info": extra_info,
            **kwargs,
        }
    )
