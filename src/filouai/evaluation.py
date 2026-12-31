"""Shared scoring and task-loading utilities for reproducible evaluation."""
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


VALID_METRICS = {"exact_match", "contains", "token_f1"}


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(text.strip().split())


def token_f1(prediction, reference):
    predicted = normalize(prediction).split()
    expected = normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision = common / len(predicted)
    recall = common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction, references, metric):
    normalized_prediction = normalize(prediction)
    candidates = [normalize(item) for item in references]
    if metric == "exact_match":
        return float(normalized_prediction in candidates)
    if metric == "contains":
        return float(any(item and item in normalized_prediction for item in candidates))
    if metric == "token_f1":
        return max(token_f1(normalized_prediction, item) for item in candidates)
    raise ValueError(f"Unsupported metric: {metric}")


def load_tasks(path):
    tasks = []
    seen_ids = set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(task, dict):
            raise TypeError(f"{path}:{line_number}: each task must be a JSON object")
        required = {"id", "category", "prompt"}
        missing = required - task.keys()
        if missing:
            raise ValueError(f"{path}:{line_number}: missing fields {sorted(missing)}")
        if not all(
            isinstance(task[key], str) and task[key].strip()
            for key in ("id", "category", "prompt")
        ):
            raise ValueError(f"{path}:{line_number}: id, category and prompt must be non-empty strings")
        task_id = task["id"].strip()
        if task_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate task id {task_id!r}")
        seen_ids.add(task_id)
        references = task.get("answers", [task.get("reference", "")])
        if isinstance(references, str):
            references = [references]
        if not isinstance(references, list):
            raise TypeError(f"{path}:{line_number}: answers must be a string or list of strings")
        references = [str(value) for value in references if str(value)]
        metric = task.get("metric", "exact_match")
        if not references:
            raise ValueError(f"{path}:{line_number}: at least one reference answer is required")
        if not isinstance(metric, str) or metric not in VALID_METRICS:
            raise ValueError(f"{path}:{line_number}: unsupported metric {metric!r}")
        tasks.append({
            "id": task_id,
            "category": str(task["category"]),
            "prompt": str(task["prompt"]),
            "references": references,
            "metric": metric,
        })
    if not tasks:
        raise ValueError(f"No evaluation tasks found in {path}")
    return tasks
