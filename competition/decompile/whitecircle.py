"""Optional White Circle policy penalty for the decompiler's offline-GRPO rows.

Off by default. Scoring runs through Halo's own ``score-offline-grpo`` (the shipped White Circle client), so this
module only renders the reward config, merges the verdicts with the compiler reward and checks the key.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

POLICIES_PATH = Path(__file__).with_name("configs") / "whitecircle-policies.json"
DEFAULT_WEIGHT = 0.5
DEFAULT_REGION = "us"
TERM_NAME = "policy"


def render_reward_config(environment_id: str, policies: list[str] | None, region: str = DEFAULT_REGION) -> dict:
    term = {
        "source": "whitecircle",
        "name": TERM_NAME,
        "weight": 1.0,
        "environment_id": environment_id,
        "region": region,
        "view": "final",
    }
    if policies:
        term["policies"] = policies
    return {"rewards": [term]}


def _yaml(term: dict) -> str:
    lines = [
        "rewards:",
        f"  - source: {term['source']}",
        f"    name: {term['name']}",
        f"    weight: {term['weight']}",
        f"    environment_id: {json.dumps(term['environment_id'])}",
        f"    region: {term['region']}",
        f"    view: {term['view']}",
    ]
    if term.get("policies"):
        lines.append("    policies: [" + ", ".join(term["policies"]) + "]")
    return "\n".join(lines) + "\n"


def merge_penalty(rows: list[dict], scored: list[dict], weight: float, spare_at: float | None = None) -> list[dict]:
    """``reward *= 1 - weight * (1 - whitecircle_score)`` for every completion the API scored.

    A reward at or above ``spare_at`` is left alone: the compiler already proved that answer reproduces the
    original bytecode, so a policy flag on it is a false positive.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"whitecircle weight must be in [0, 1], got {weight}")
    by_prompt = {}
    for row in scored:
        scores = {}
        for completion, reward in zip(row["completions"], row["rewards"], strict=True):
            scores[completion[-1]["content"]] = reward
        by_prompt[row["prompt"][-1]["content"]] = scores
    for row in rows:
        scores = by_prompt.get(row["prompt"][-1]["content"], {})
        for index, (completion, reward) in enumerate(zip(row["completions"], row["rewards"], strict=True)):
            policy_score = scores.get(completion[-1]["content"]) if scores else None
            if policy_score is not None and (spare_at is None or reward < spare_at):
                row["rewards"][index] = max(0.0, reward * (1.0 - weight * (1.0 - policy_score)))
    return rows


def apply(
    rows: list[dict], weight: float = DEFAULT_WEIGHT, scores_out: Path | None = None, spare_at: float | None = None
) -> tuple[list[dict], dict]:
    key = os.environ.get("WHITECIRCLE_API_KEY")
    environment_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID")
    if not key:
        raise RuntimeError("WHITECIRCLE_API_KEY is not set; export it to score the rows against the policies")
    if not environment_id:
        raise RuntimeError("WHITECIRCLE_ENVIRONMENT_ID is not set")
    policies = [name.strip() for name in os.environ.get("WHITECIRCLE_POLICIES", "").split(",") if name.strip()] or None
    term = render_reward_config(environment_id, policies, os.environ.get("WHITECIRCLE_REGION", DEFAULT_REGION))[
        "rewards"
    ][0]
    with tempfile.TemporaryDirectory(prefix="decompile-whitecircle-") as directory:
        config = Path(directory) / "whitecircle.yaml"
        source = Path(directory) / "rows.jsonl"
        output = Path(directory) / "scored.jsonl"
        config.write_text(_yaml(term))
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))
        command = ["halo", "run", "score-offline-grpo", str(config), "--input", str(source), "--output", str(output)]
        try:
            completed = subprocess.run(command, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError("the 'halo' CLI is not on PATH; run this inside the Halo image") from None
        if completed.returncode != 0:
            raise RuntimeError(f"White Circle scoring failed: {completed.stderr[-2000:]}")
        scored = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
        if scores_out is not None:
            shutil.copyfile(output, scores_out)
    merged = merge_penalty(rows, scored, weight, spare_at)
    whitecircle_scores = [reward for row in scored for reward in row["rewards"]]
    stats = {
        "scored_completions": len(whitecircle_scores),
        "unscored_completions": sum(len(row["completions"]) for row in rows) - len(whitecircle_scores),
        "penalised_completions": sum(score < 1.0 for score in whitecircle_scores),
        "policies": policies or ["all"],
    }
    return merged, stats
