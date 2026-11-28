from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from .logging_setup import file_logger
from .result_store import atomic_json, is_complete, run_directory, writer_lock
from .runner import run_task


def run_batch(root: Path, batch, tasks, workers, cec_archive, debug):
    batch_dir = root / "batches" / batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "tasks": tasks}
    manifest_path = batch_dir / "manifest.json"
    with writer_lock(batch_dir / ".writer.lock"):
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("同名批次已登记不同任务，请使用新的 --batch")
        else:
            atomic_json(manifest_path, manifest)
        with file_logger("batch", batch_dir / "batch.log", debug) as logger:
            pending = [task for task in tasks if not is_complete(run_directory(root, task), task["id"])]
            reused = len(tasks) - len(pending)
            counts = Counter(reused=reused)
            failures = []
            logger.info("batch start tasks=%d reused=%d pending=%d workers=%d", len(tasks), reused, len(pending), workers)
            print(f"任务 {len(tasks)} | 复用 {reused} | 待运行 {len(pending)}", flush=True)

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_task, root, task, cec_archive, debug): task for task in pending}
                for index, future in enumerate(as_completed(futures), start=reused + 1):
                    task = futures[future]
                    try:
                        status, directory, error, runtime = future.result()
                    except Exception as exc:
                        logger.exception("worker failed id=%s", task["id"])
                        status, directory, error, runtime = "failed", run_directory(root, task), str(exc), None
                    counts[status] += 1
                    label = {"completed": "完成", "failed": "失败", "reused": "复用"}[status]
                    elapsed = f"[{runtime:.2f}s]" if runtime is not None else ""
                    message = (f"[{index}/{len(tasks)}]{elapsed}[{label}] "
                               f"{task['algorithm']} {task['instance']} seed={task['seed']}")
                    if status == "failed":
                        failures.append({"id": task["id"], "path": str(directory), "error": error})
                        message += f" | {error} | {directory / 'run.log'}"
                        logger.error("%s", message)
                    else:
                        logger.info("%s", message)
                    print(message, flush=True)
            atomic_json(batch_dir / "failures.json", failures)
            summary = (f"完成={counts['completed']} 复用={counts['reused']} 失败={counts['failed']} | {batch_dir}")
            logger.info("%s", summary)
            print(summary, flush=True)
    return 1 if failures else 0
