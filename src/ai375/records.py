"""Store finished experiment items and resume an interrupted run."""

from collections.abc import Callable, Iterable
import fcntl
import json
import logging
from pathlib import Path

from .config import save_json, stable_hash


LOGGER = logging.getLogger(__name__)


def read_completed(path: Path, key: str) -> dict | None:
    """Return a matching finished result if its contents are intact."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            return None
        result = record.get("result")
        if (
            record.get("status") == "complete"
            and record.get("key") == key
            and isinstance(result, dict)
            and record.get("result_sha256") == stable_hash(result)
        ):
            return result
    except (FileNotFoundError, ValueError):
        return None
    return None


def resume_items(
    output_dir: Path,
    settings: dict,
    items: Iterable[dict],
    compute: Callable[[dict], dict],
) -> dict[str, dict]:
    """Run missing items, preserving results for matching inputs and settings."""
    items = list(items)
    identifiers = [item["id"] for item in items]
    if any(not isinstance(item_id, str) or not item_id for item_id in identifiers):
        raise ValueError("Every work item needs a nonempty string ID.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate work item IDs.")

    run_key = stable_hash(settings)
    directory = output_dir / run_key
    directory.mkdir(parents=True, exist_ok=True)
    output = {}

    # Serialize writers that share this run directory on Mac or Linux.
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for item in items:
            key = stable_hash({"run": run_key, "item": item})
            path = directory / f"{key}.json"
            result = read_completed(path, key)

            if result is None:
                LOGGER.info("Computing item %s", item["id"])
                result = compute(item)
                if not isinstance(result, dict):
                    raise TypeError("Experiment results must be dictionaries.")
                save_json(path, {
                    "status": "complete",
                    "key": key,
                    "result": result,
                    "result_sha256": stable_hash(result),
                })
            else:
                LOGGER.info("Reusing item %s", item["id"])

            output[item["id"]] = result
    return output
