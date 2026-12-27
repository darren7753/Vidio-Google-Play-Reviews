"""Daily labeling: run the notebook on a Kaggle GPU, wait, and save its labels and summaries.

    uv run python -m scripts.label_on_kaggle

Needs a Kaggle login: KAGGLE_API_TOKEN on GitHub, or `kaggle auth login` locally.
Reviews that don't get labeled (a failed run, or more than the limit) stay
pending and are picked up the next day.
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd

from vidio_reviews import label, store, stories, summaries

NOTEBOOK = Path(__file__).resolve().parent.parent / "labeling" / "sahabat_ai_labeling.ipynb"
KERNEL = "mathewdarrenkusuma/vidio-sahabat-ai-daily"
KAGGLE = ["uvx", "--with", "six", "kaggle@2.2.5"]  # six is missing from its own requirements
TEXTS = {stories: "sahabat_stories.csv", summaries: "sahabat_summaries.csv"}
MAX_GPU_SECONDS = 2700
MAX_WAIT_SECONDS = 5 * 3600  # mostly for Kaggle's queue, which can take hours; the work itself takes minutes
MAX_FAILED_CHECKS = 20  # in a row, so about 10 minutes without an answer from Kaggle


def kaggle(*args: str) -> str:
    done = subprocess.run([*KAGGLE, *args], capture_output=True, text=True)
    output = done.stdout + done.stderr
    if done.returncode:
        raise RuntimeError(f"kaggle {args[0]} {args[1]} failed:\n{output[-2000:]}")
    return output


def prepare(folder: Path, limit: int) -> None:
    source = NOTEBOOK.read_text(encoding="utf-8")
    if source.count("LIMIT = None") != 1:
        raise RuntimeError("the notebook no longer has a `LIMIT = None` line")
    (folder / NOTEBOOK.name).write_text(source.replace("LIMIT = None", f"LIMIT = {limit}"), encoding="utf-8")
    metadata = {
        "id": KERNEL,
        "title": "Vidio Sahabat AI daily",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata))


def wait() -> None:
    """Wait until the run is done. One failed status check isn't a failed run."""
    start = time.time()
    failed, seen = 0, None
    while time.time() - start < MAX_WAIT_SECONDS:
        time.sleep(30)
        try:
            status = kaggle("kernels", "status", KERNEL).upper()
        except RuntimeError as error:
            failed += 1
            if failed >= MAX_FAILED_CHECKS:
                raise
            print(f"Kaggle didn't answer, trying again: {str(error).strip().splitlines()[-1]}", flush=True)
            continue
        failed = 0
        state = next((s for s in ("QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL") if s in status), "UNKNOWN")
        if state != seen:
            print(f"Kaggle after {(time.time() - start) / 60:.0f} min: {state.lower()}", flush=True)
            seen = state
        if state == "COMPLETE":
            return
        if state in ("ERROR", "CANCEL"):
            raise RuntimeError(f"the Kaggle run failed: https://www.kaggle.com/code/{KERNEL}")
    raise TimeoutError(f"Kaggle did not finish in {MAX_WAIT_SECONDS / 3600:.0f} hours, last seen: {seen}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=300, help="most reviews to label in one run")
    limit = parser.parse_args().limit

    todo = label.pending(store.load_reviews(), store.load_labels())
    print(f"{len(todo)} reviews to label, up to {limit} today", flush=True)
    if todo.empty:
        return

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        prepare(folder, limit)
        pushed = kaggle("kernels", "push", "-p", name, "-t", str(MAX_GPU_SECONDS), "--accelerator", "NvidiaTeslaT4")
        if "successfully pushed" not in pushed:
            raise RuntimeError(pushed[-2000:])
        print(pushed.strip().splitlines()[-1], flush=True)
        wait()
        kaggle("kernels", "output", KERNEL, "-p", name, "-o", "--file-pattern", "^sahabat_")
        new = pd.read_csv(folder / "sahabat_labels.csv")
        texts = {module: folder / name for module, name in TEXTS.items()}
        texts = {module: pd.read_csv(path) for module, path in texts.items() if path.exists()}

    if not set(new["review_id"]) & set(todo["review_id"]):
        raise RuntimeError("Kaggle returned an old result, not today's labels")
    print(label.save(new))
    for module, rows in texts.items():
        print(module.save(rows), module.__name__)
    if summaries not in texts:
        print(f"::warning::No new summaries came back, see https://www.kaggle.com/code/{KERNEL}")


if __name__ == "__main__":
    main()
