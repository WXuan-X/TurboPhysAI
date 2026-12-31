# SPDX-License-Identifier: BSD-3-Clause
"""Reapply the rank CPU set to helper threads created during model loading."""

import json
import os
from pathlib import Path

from turbo_physai.runtime import parse_cpu_set


def apply_thread_affinity(pid="self", environ=None):
    env = os.environ if environ is None else environ
    raw = env.get("TURBO_PHYSAI_RANK_AFFINITY")
    if not raw or not hasattr(os, "sched_getaffinity") or not Path(f"/proc/{pid}/task").is_dir():
        return
    spec = json.loads(raw).get(env.get("LOCAL_RANK", "0"))
    if spec is None:
        return
    allowed = parse_cpu_set(spec)
    for thread in Path(f"/proc/{pid}/task").iterdir():
        tid = int(thread.name)
        try:
            current = os.sched_getaffinity(tid)
            target = current & allowed
            if target and target != current:
                os.sched_setaffinity(tid, target)
        except ProcessLookupError:
            continue  # A short-lived helper already exited.
