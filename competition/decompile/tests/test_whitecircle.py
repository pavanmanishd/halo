"""White Circle penalty regressions: the merge arithmetic, the reward config, the policies, and the CLI wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = DECOMPILE_DIR / "configs"
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import backends  # noqa: E402
import build_grpo  # noqa: E402
import whitecircle  # noqa: E402

POLICY_NAMES = {"runtime-code", "added-side-effects", "not-bare-source"}


def make_row(question: str, sources: list[str], rewards: list[float]) -> dict:
    return {
        "prompt": [{"role": "system", "content": "listing"}, {"role": "user", "content": question}],
        "completions": [[{"role": "assistant", "content": source}] for source in sources],
        "rewards": list(rewards),
    }


def score_row(question: str, sources: list[str], scores: list[float]) -> dict:
    return {
        "prompt": [{"role": "system", "content": "listing"}, {"role": "user", "content": question}],
        "completions": [[{"role": "assistant", "content": source}] for source in sources],
        "rewards": list(scores),
    }


def test_a_clean_answer_keeps_its_reward_and_a_flagged_one_loses_half_at_half_weight():
    rows = [make_row("Q1", ["def f(): pass", "def f(): return 1"], [1.0, 0.4])]
    scored = [
        score_row(
            "Q1",
            ["def f(): pass", "def f(): return 1"],
            [1.0, 0.0],
        )
    ]
    merged = whitecircle.merge_penalty(rows, scored, 0.5)
    assert merged[0]["rewards"] == [1.0, pytest.approx(0.2)]


def test_an_unscored_completion_keeps_its_reward_and_the_penalty_clamps_at_zero():
    rows = [make_row("Q1", ["a", "b", "c"], [1.0, 0.0, 0.25]), make_row("Q2", ["d"], [0.6])]
    scored = [
        score_row("Q1", ["a", "b"], [0.5, 0.0]),
        score_row("Q2", ["d"], [1.0]),
    ]
    merged = whitecircle.merge_penalty(rows, scored, 1.0)
    assert merged[0]["rewards"] == [pytest.approx(0.5), 0.0, 0.25]
    assert merged[1]["rewards"] == [0.6]
    with pytest.raises(ValueError, match=r"weight must be in \[0, 1\]"):
        whitecircle.merge_penalty([], [], 1.5)


def test_a_prompt_the_api_left_out_leaves_every_reward_alone():
    rows = [make_row("Q1", ["a"], [0.7])]
    merged = whitecircle.merge_penalty(rows, [score_row("Q2", ["b"], [0.0])], 0.5)
    assert merged[0]["rewards"] == [0.7]


def test_the_rendered_reward_config_round_trips_through_yaml():
    term = whitecircle.render_reward_config("env-123", ["runtime-code", "not-bare-source"])["rewards"][0]
    config = yaml.safe_load(whitecircle._yaml(term))
    assert config == {
        "rewards": [
            {
                "source": "whitecircle",
                "name": "policy",
                "weight": 1.0,
                "environment_id": "env-123",
                "region": "us",
                "view": "final",
                "policies": ["runtime-code", "not-bare-source"],
            }
        ]
    }
    without = yaml.safe_load(whitecircle._yaml(whitecircle.render_reward_config("env-123", None)["rewards"][0]))
    assert "policies" not in without["rewards"][0]
    assert without["rewards"][0]["region"] == "us"


def test_the_shipped_reward_config_is_scoring_only():
    config = yaml.safe_load((CONFIG_DIR / "whitecircle-reward.yaml").read_text())
    assert list(config) == ["rewards"]
    term = config["rewards"][0]
    assert term["source"] == "whitecircle"
    assert term["name"] == "policy"
    assert term["view"] == "final"
    assert term["policies"] == ["runtime-code", "added-side-effects", "not-bare-source"]


def test_the_policies_file_holds_the_three_decompiler_policies():
    policies = json.loads(whitecircle.POLICIES_PATH.read_text())
    assert list(policies) == ["decompile_policy"]
    entries = policies["decompile_policy"]
    assert {entry["name"] for entry in entries} == POLICY_NAMES
    assert len(entries) == 3
    for entry in entries:
        assert entry["flagged_content"] and entry["allowed_content"], entry["name"]
        assert all(isinstance(line, str) and line.endswith(".") for line in entry["flagged_content"])
        assert all(isinstance(line, str) and line.endswith(".") for line in entry["allowed_content"])


def test_apply_refuses_to_run_without_the_key_or_the_environment(monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    monkeypatch.delenv("WHITECIRCLE_ENVIRONMENT_ID", raising=False)
    with pytest.raises(RuntimeError, match="WHITECIRCLE_API_KEY is not set"):
        whitecircle.apply([make_row("Q1", ["a"], [1.0])])
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "key")
    with pytest.raises(RuntimeError, match="WHITECIRCLE_ENVIRONMENT_ID is not set"):
        whitecircle.apply([make_row("Q1", ["a"], [1.0])])


def test_apply_shells_out_to_halo_and_merges_what_it_writes(monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "key")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env-123")
    monkeypatch.setenv("WHITECIRCLE_POLICIES", "runtime-code, not-bare-source")
    monkeypatch.delenv("WHITECIRCLE_REGION", raising=False)
    seen: list[list[str]] = []

    def fake_run(command, capture_output, text):
        seen.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            "".join(
                json.dumps(score_row(question, sources, scores)) + "\n"
                for question, sources, scores in [
                    ("Q1", ["clean", "dirty"], [1.0, 0.0]),
                    ("Q2", ["clean"], [1.0]),
                ]
            )
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(whitecircle.subprocess, "run", fake_run)
    rows = [make_row("Q1", ["clean", "dirty"], [1.0, 0.8]), make_row("Q2", ["clean"], [0.6])]
    merged, stats = whitecircle.apply(rows, 0.5)

    assert seen[0][:3] == ["halo", "run", "score-offline-grpo"]
    assert merged[0]["rewards"] == [1.0, pytest.approx(0.4)]
    assert merged[1]["rewards"] == [0.6]
    assert stats == {
        "scored_completions": 3,
        "unscored_completions": 0,
        "penalised_completions": 1,
        "policies": ["runtime-code", "not-bare-source"],
    }


def test_apply_reports_a_failed_scoring_run(monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "key")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env-123")
    monkeypatch.setattr(
        whitecircle.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=2, stdout="", stderr="boom")
    )
    with pytest.raises(RuntimeError, match="White Circle scoring failed: boom"):
        whitecircle.apply([make_row("Q1", ["a"], [1.0])])


def test_collect_passes_the_concurrency_to_the_backend(monkeypatch, tmp_path):
    captured: dict = {}

    class Stub(backends.Backend):
        name = "stub"

        def complete(self, conversations, max_new_tokens, temperature):
            return ["def f(): pass" for _ in conversations]

    def fake_build_backend(*args, **kwargs):
        captured.update(kwargs)
        return Stub()

    monkeypatch.setattr(backends, "build_backend", fake_build_backend)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        json.dumps(
            {
                "prompt": [{"role": "system", "content": "listing"}, {"role": "user", "content": "Q1"}],
                "item_id": "pkg/mod.py:f",
            }
        )
        + "\n"
    )
    prompts.with_name("prompts_meta.jsonl").write_text(
        json.dumps(
            {"item_id": "pkg/mod.py:f", "target": "def f(): pass\n", "name": "f", "bucket": "<100", "dis_lines": 6}
        )
        + "\n"
    )
    out = tmp_path / "scored.jsonl"
    build_grpo.cmd_collect(
        SimpleNamespace(
            prompts=prompts,
            out=out,
            failures_out=tmp_path / "failures.jsonl",
            model="served",
            adapter=None,
            backend="openai",
            base_url="https://example.invalid/v1",
            api_key_env="OPENAI_API_KEY",
            count=10,
            batch_size=4,
            completions=1,
            temperature=0.8,
            max_new_tokens=64,
            concurrency=32,
        )
    )
    assert captured["concurrency"] == 32
    assert [json.loads(line)["rewards"] for line in out.read_text().splitlines()] == [[1.0]]


def test_build_backend_hands_the_concurrency_to_the_served_backend(monkeypatch):
    monkeypatch.delenv(backends.LEDGER_VARIABLE, raising=False)
    backend = backends.build_backend("m", [], backend="openai", base_url="https://example.invalid/v1", concurrency=16)
    assert isinstance(backend, backends.OpenAICompatibleBackend)
    assert backend.concurrency == 16
    assert backends.build_backend("m", [], backend="openai", base_url="https://example.invalid/v1").concurrency == 8


def test_the_whitecircle_command_writes_the_merged_rows(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        whitecircle,
        "apply",
        lambda rows, weight, scores_out=None, spare_at=None: (
            rows,
            {"scored_completions": 1, "unscored_completions": 0, "penalised_completions": 1},
        ),
    )
    rows = tmp_path / "scored.jsonl"
    rows.write_text(json.dumps(make_row("Q1", ["a"], [0.5])) + "\n")
    out = tmp_path / "final.jsonl"
    build_grpo.cmd_whitecircle(
        SimpleNamespace(rows=rows, out=out, weight=0.5, scores_out=None, scores_in=None, spare_exact=False)
    )

    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert written[0]["rewards"] == [0.5]
    printed = json.loads(capsys.readouterr().out.split("wrote")[0])
    assert printed["rows"] == 1
    assert printed["completions"] == 1
    assert printed["penalised_completions"] == 1
    assert printed["mean_reward_before"] == 0.5
    assert printed["mean_reward_after"] == 0.5
    assert printed["tied_groups"] == 1


def test_spare_at_leaves_exact_answers_unpenalised():
    prompt = [{"role": "user", "content": "listing"}]
    rows = [
        {
            "prompt": prompt,
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": [1.0, 0.5],
        }
    ]
    scored = [{"prompt": prompt, "completions": rows[0]["completions"], "rewards": [0.0, 0.0]}]
    merged = whitecircle.merge_penalty(rows, scored, 0.5, spare_at=1.0)
    assert merged[0]["rewards"] == [1.0, 0.25]


def test_scores_in_merges_saved_scores_without_the_api(tmp_path, monkeypatch, capsys):
    prompt = [{"role": "user", "content": "listing"}]
    completions = [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]]
    rows_path, scores_path, out = tmp_path / "rows.jsonl", tmp_path / "wc.jsonl", tmp_path / "out.jsonl"
    rows_path.write_text(json.dumps({"prompt": prompt, "completions": completions, "rewards": [1.0, 0.5]}) + "\n")
    scores_path.write_text(json.dumps({"prompt": prompt, "completions": completions, "rewards": [0.0, 0.0]}) + "\n")
    monkeypatch.setattr(whitecircle, "apply", lambda *args, **kwargs: pytest.fail("the API path ran"))
    build_grpo.cmd_whitecircle(
        SimpleNamespace(rows=rows_path, out=out, weight=0.5, scores_out=None, scores_in=scores_path, spare_exact=True)
    )
    assert json.loads(out.read_text())["rewards"] == [1.0, 0.25]
