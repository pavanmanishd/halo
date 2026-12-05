"""Short general-ability check: instruction following, knowledge, math, code and tool use, per area.

Scored by normalisation, word count and regex, so no judge model and no API is involved. The areas are reported
separately because a decompiler fine-tune tends to cost formatting first and knowledge last.
"""

from __future__ import annotations

import json
import re
import string
from pathlib import Path

DATA = Path(__file__).with_name("data") / "general_check.jsonl"


def load_items(path: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def run(backend, entries: list[dict], max_new_tokens: int = 200) -> dict:
    """One greedy answer per item; the base and tuned model answer the same file."""
    conversations = [[{"role": "user", "content": item["prompt"]}] for item in entries]
    answers = backend.complete(conversations, max_new_tokens=max_new_tokens, temperature=0.0)
    results = [
        {
            "id": item["id"],
            "kind": item["kind"],
            "area": item["area"],
            "correct": score_answer(item, answer),
            "answer": answer[:200],
        }
        for item, answer in zip(entries, answers, strict=True)
    ]
    return {
        "score": _mean([result["correct"] for result in results]),
        "count": len(results),
        "by_area": {
            area: _mean(
                [result["correct"] for result, item in zip(results, entries, strict=True) if item["area"] == area]
            )
            for area in sorted({item["area"] for item in entries})
        },
        "by_kind": {
            kind: _mean(
                [result["correct"] for result, item in zip(results, entries, strict=True) if item["kind"] == kind]
            )
            for kind in sorted({item["kind"] for item in entries})
        },
        "results": results,
    }


def _mean(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0
