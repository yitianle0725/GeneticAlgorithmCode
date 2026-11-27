from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import sys


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def identity(config):
    return hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run_directory(root, task):
    return root / "runs" / task["algorithm"] / task["instance"] / f"seed_{task['seed']:04d}" / task["id"][:20]


def is_complete(directory, task_id):
    try:
        status = json.loads((directory / "run_status.json").read_text(encoding="utf-8"))
        return (status["status"] == "completed" and status["id"] == task_id and all(
            (directory / name).is_file() for name in ("config.json", "metrics.json", "history.csv",
                                                     "round_diagnostics.csv", "final_solutions.csv", "run.log")
        ))
    except (OSError, ValueError, KeyError, TypeError):
        return False


@contextmanager
def writer_lock(path: Path):
    # Operating-system lock is released if a worker is interrupted or killed.
    with path.open("a+b") as file:
        if sys.platform == "win32":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)
