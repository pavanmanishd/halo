"""Short general-capability retention check across five areas, scored deterministically with no judge model."""

from __future__ import annotations

import json
import re
import string
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "general_check.jsonl"


def load_items(path: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _normalize(text: str) -> str:
    text = text.lower().strip()
    return text.translate(str.maketrans("", "", string.punctuation)).strip()


def score_answer(item: dict, answer: str) -> bool:
    kind = item["kind"]
    if kind == "exact":
        return _normalize(answer) in {_normalize(candidate) for candidate in item["answers"]}
    if kind == "contains":
        normalized = _normalize(answer)
        return any(_normalize(candidate) in normalized for candidate in item["answers"])
    if kind == "words":
        return len(answer.split()) == item["count"]
    if kind == "regex":
        return re.search(item["pattern"], answer) is not None
    raise ValueError(f"unknown check kind {kind!r}")


def _mean(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def run(responder, entries: list[dict] | None = None, *, max_new_tokens: int = 200) -> dict:
    """Score one greedy answer per prompt against the same file for base and tuned models."""
    items = load_items() if entries is None else entries
    prompts = [[{"role": "user", "content": item["prompt"]}] for item in items]
    answers = responder.answer_prompts(prompts, max_new_tokens=max_new_tokens)
    if len(answers) != len(items):
        raise RuntimeError(f"responder returned {len(answers)} answers for {len(items)} general-check prompts")
    results = [
        {
            "id": item["id"],
            "area": item["area"],
            "kind": item["kind"],
            "correct": score_answer(item, answer.strip()),
            "answer": answer.strip()[:200],
        }
        for item, answer in zip(items, answers, strict=True)
    ]
    areas = sorted({item["area"] for item in items})
    kinds = sorted({item["kind"] for item in items})
    return {
        "score": _mean([row["correct"] for row in results]),
        "passed": sum(row["correct"] for row in results),
        "count": len(results),
        "by_area": {
            area: _mean([row["correct"] for row in results if row["area"] == area])
            for area in areas
        },
        "by_kind": {
            kind: _mean([row["correct"] for row in results if row["kind"] == kind])
            for kind in kinds
        },
        "results": results,
    }
