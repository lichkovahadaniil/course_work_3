"""Structured, append-only experiment history in the project folder."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "experiment_history.jsonl"


def record_event(kind, status, *, path=None, details=None, run_id=None):
    """Append a single UTF-8 JSON record and return its run identifier."""
    run_id = run_id or uuid4().hex
    if path is not None:
        relative = Path(path).resolve()
        path = relative.relative_to(ROOT) if relative.is_relative_to(ROOT) else relative
        if path.parts and path.parts[0]=='.tmp':
            # Diagnostic tests must not become research experiments.
            return run_id
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "kind": kind,
        "status": status,
        "path": path.as_posix() if path is not None else None,
        "details": details or {},
    }
    line = (json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(HISTORY_PATH, os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    try:
        if os.write(fd, line) != len(line):
            raise OSError("Incomplete write to experiment_history.jsonl")
    finally:
        os.close(fd)
    return run_id


@contextmanager
def track_run(kind, path, parameters):
    run_id = record_event(kind, "started", path=path, details=parameters)
    result = {}
    try:
        yield result
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record_event(kind, status, path=path, run_id=run_id,
                     details={"error": f"{type(error).__name__}: {error}"})
        raise
    else:
        record_event(kind, "completed", path=path, run_id=run_id, details=result)


def read_events():
    if not HISTORY_PATH.exists():
        return []
    with HISTORY_PATH.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


if __name__ == "__main__":
    for event in read_events():
        print(json.dumps(event, ensure_ascii=False))
