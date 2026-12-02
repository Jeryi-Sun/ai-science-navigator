"""Write per-process progress to runs/logs/heartbeats/<pid>.stage.

Each line contains epoch, stage, subfield, completed/total topics and detail,
separated by vertical bars. Workers report retrieval, extraction, clustering,
ranking and export stages independently of HTTP requests.
"""
from __future__ import annotations

import os
import time

_HEARTBEAT_DIR_ENV = "AIPROBLEM_HEARTBEAT_DIR"


def _stage_path() -> str | None:
    d = os.environ.get(_HEARTBEAT_DIR_ENV) or "runs/logs/heartbeats"
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return os.path.join(d, f"{os.getpid()}.stage")


def write_stage(
    stage: str,
    subfield: str = "",
    topic_done: int = 0,
    topic_total: int = 0,
    detail: str = "",
) -> None:
    """Write a stage heartbeat. All fields optional except stage."""
    path = _stage_path()
    if not path:
        return
    try:
        line = (
            f"{int(time.time())}|{stage}|{subfield[:80]}|"
            f"{topic_done}/{topic_total}|{detail[:120]}\n"
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass
