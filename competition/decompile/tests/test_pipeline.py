"""Pipeline regressions: the SFT cap, the offline-GRPO reward, and the eval agent loop."""

from __future__ import annotations

import json
import sys
import textwrap
from collections import UserDict
from pathlib import Path
from types import SimpleNamespace

import pytest

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import backends  # noqa: E402
import build_grpo  # noqa: E402
import build_replay  # noqa: E402
import build_sft  # noqa: E402
import eval as decompile_eval  # noqa: E402
import general_check  # noqa: E402
import items  # noqa: E402
import prompt  # noqa: E402

MODULE = textwrap.dedent(
    """
    def accumulate(values, floor):
        total = 0
        for value in values:
            if value < floor:
                total += floor
            else:
                total += value
        return total


    def guarded(denominator):
        try:
            return 12 / denominator
        except ZeroDivisionError:
            return 0
    """
)


def sample_items(module: str = MODULE, split: str = "train") -> list[items.Item]:
    found, _dropped = items.extract_module(
        module, package="demo", licence="MIT", module_path="demo.py", split=split, min_dis_lines=6
    )
    return found


def test_an_sft_row_carries_the_listing_and_the_verified_target():
    entry = sample_items()[0]
    rows, dropped = build_sft.build_rows([entry], build_sft.CharEstimator(), 4096)
    assert not dropped
    conversation = rows[0]["prompt"]
    assert [message["role"] for message in conversation] == ["system", "user", "assistant"]
    assert entry.listing in conversation[1]["content"]
    assert conversation[2]["content"] == entry.target + "\n"


def test_rows_over_the_window_are_dropped_and_counted_per_bucket():
    entries = sample_items()
    rows, dropped = build_sft.build_rows(entries, build_sft.CharEstimator(), 120)
    assert not rows
    assert {entry["bucket"] for entry in dropped} == {entry.bucket for entry in entries}
    report = build_sft.summarise(rows, dropped, 120, build_sft.CharEstimator())
    assert report["rows"] == 0
    assert report["dropped_share"] == 1.0
    assert sum(bucket["dropped"] for bucket in report["buckets"].values()) == len(entries)


def test_a_row_counts_within_a_sane_range_of_characters_over_four():
    entry = sample_items()[0]
    conversation = [*prompt.render_prompt(entry.listing), {"role": "assistant", "content": entry.target + "\n"}]
    characters = sum(len(message["content"]) for message in conversation)
    estimate = build_sft.CharEstimator().count(conversation)
    assert 0.6 * characters / 4 < estimate < 1.6 * characters / 4
    build_sft.check_counter([{"prompt": conversation, "tokens": estimate, "bucket": entry.bucket}])
    with pytest.raises(ValueError, match="counting messages or encoding fields"):
        build_sft.check_counter([{"prompt": conversation, "tokens": 2, "bucket": entry.bucket}])
    build_sft.check_counter([{"prompt": [{"role": "user", "content": "hi"}], "tokens": 1, "bucket": "<100"}])


def test_replay_rows_take_about_a_tenth_of_the_train_set(tmp_path):
    entries = sample_items(MODULE + "\n\n" + MODULE.replace("accumulate", "total_up").replace("guarded", "divide"))
    rows, _dropped = build_sft.build_rows(entries, build_sft.CharEstimator(), 4096)
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        "".join(
            json.dumps(
                {"prompt": [{"role": "user", "content": f"Q{index}"}, {"role": "assistant", "content": f"A{index}\n"}]}
            )
            + "\n"
            for index in range(40)
        )
    )
    merged, report = build_sft.merge_replay(rows, replay, 0.1, build_sft.CharEstimator(), 4096)
    assert report["rows"] == max(1, round(len(rows) * 0.1 / 0.9))
    assert 0.05 <= report["fraction"] <= 0.20
    assert len(merged) == len(rows) + report["rows"]
    assert merged == build_sft.merge_replay(rows, replay, 0.1, build_sft.CharEstimator(), 4096)[0]
    missing, empty = build_sft.merge_replay(rows, tmp_path / "absent.jsonl", 0.1, build_sft.CharEstimator(), 4096)
    assert missing == rows
    assert empty["rows"] == 0


def test_replay_prompts_cycle_deterministically(tmp_path):
    args = SimpleNamespace(prompts=build_replay.DEFAULT_PROMPTS, out=tmp_path / "cycle.jsonl", count=45)
    build_replay.cmd_prompts(args)
    rows = [json.loads(line) for line in (tmp_path / "cycle.jsonl").read_text().splitlines()]
    assert len(rows) == 45
    assert rows[0] == rows[len(build_replay.read_rows(build_replay.DEFAULT_PROMPTS))]
    assert {row["area"] for row in rows} == {"code", "instruction", "knowledge", "math", "tool"}
    build_replay.cmd_prompts(args)
    assert [json.loads(line) for line in (tmp_path / "cycle.jsonl").read_text().splitlines()] == rows


def test_replay_collection_drops_empty_answers(tmp_path, monkeypatch):
    class Stub(backends.Backend):
        name = "stub"

        def complete(self, conversations, max_new_tokens, temperature):
            return ["an answer" if index % 2 == 0 else "   " for index, _ in enumerate(conversations)]

    monkeypatch.setattr(backends, "build_backend", lambda *args, **kwargs: Stub())
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"prompt": f"Q{index}", "area": "math"}) + "\n" for index in range(6)))
    out = tmp_path / "replay.jsonl"
    build_replay.cmd_collect(
        SimpleNamespace(
            prompts=prompts,
            out=out,
            model="stub",
            adapter=None,
            backend="auto",
            base_url=None,
            api_key_env="OPENAI_API_KEY",
            batch_size=1,
            temperature=0.7,
            max_new_tokens=32,
        )
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0]["prompt"][-1] == {"role": "assistant", "content": "an answer\n"}
    assert rows[0]["area"] == "math"


def test_the_prompt_contract_and_code_extraction():
    conversation = prompt.render_prompt("code: f\n   0 RESUME 0")
    assert conversation[0]["role"] == "system"
    assert "bytecode decompiler" in conversation[0]["content"]
    fenced = "Here you go.\n```python\ndef f():\n    return 1\n```\nthanks"
    assert prompt.extract_code(fenced) == "def f():\n    return 1"
    assert prompt.extract_code("Sure. def f():\n    return 1") == "def f():\n    return 1"
    assert prompt.extract_code("```\ndef f():\n    pass\n```") == "def f():\n    pass"
    assert "does not compile" in prompt.feedback_message("instr 3: expected LOAD_CONST 1, got LOAD_CONST 2")


def test_the_grpo_reward_is_exact_then_half_the_opcode_agreement_then_zero():
    entry = sample_items()[0]
    assert build_grpo.score(entry.target, entry.target, "accumulate")["reward"] == 1.0
    partial = build_grpo.score(
        "def accumulate(values, floor):\n    return values + floor\n", entry.target, "accumulate"
    )
    assert 0.0 < partial["reward"] < 0.5
    assert partial["kind"] != "exact"
    broken = build_grpo.score("def accumulate(values, floor)\n    return 0\n", entry.target, "accumulate")
    assert broken == {"reward": 0.0, "kind": "syntax", "feedback": broken["feedback"], "similarity": 0.0}
    assert broken["feedback"].startswith("SyntaxError line 1")


def test_the_grpo_row_shape_is_what_offline_grpo_reads():
    entry = sample_items()[0]
    rows = [{"prompt": prompt.render_prompt(entry.listing), "item_id": entry.item_id}]
    assert rows[0]["prompt"][0]["role"] == "system"
    assert set(rows[0]) == {"prompt", "item_id"}


def namespace(**kwargs) -> SimpleNamespace:
    defaults = {
        "turns": 1,
        "max_new_tokens": 200,
        "temperature": 0.0,
        "general_check": False,
        "budget_minutes": 120.0,
    }
    return SimpleNamespace(**{**defaults, **kwargs})


def test_the_agent_loop_reports_turn_one_and_verified_at_k_separately():
    entries = sample_items()
    gold = backends.build_backend("dummy:gold", backends.examples_from_items(entries))
    run = decompile_eval.run_once(gold, entries, 0, namespace())
    assert run["metrics"][decompile_eval.FIRST_TURN] == 1.0
    assert run["metrics"][decompile_eval.ALL_TURNS] == 1.0
    assert run["metrics"]["turns_used"] == 1.0

    repair = backends.build_backend("dummy:repair", backends.examples_from_items(entries))
    run = decompile_eval.run_once(repair, entries, 0, namespace(turns=3))
    assert run["metrics"][decompile_eval.FIRST_TURN] == 0.0
    assert run["metrics"][decompile_eval.ALL_TURNS] == 1.0
    assert run["metrics"]["turns_used"] == 2.0

    broken = backends.build_backend("dummy:broken", backends.examples_from_items(entries))
    run = decompile_eval.run_once(broken, entries, 0, namespace(turns=2))
    assert run["metrics"][decompile_eval.ALL_TURNS] == 0.0
    assert all(
        row["failure"].startswith(("instructions", "consts", "freevars", "flags", "cellvars", "args"))
        for row in run["rows"]
    )


def test_the_run_reports_its_elapsed_time_against_the_two_hour_budget(capsys):
    entries = sample_items()
    gold = backends.build_backend("dummy:gold", backends.examples_from_items(entries))
    run = decompile_eval.run_once(gold, entries, 0, namespace())
    assert run["seconds"] >= 0.0
    assert run["over_budget"] is False
    printed = capsys.readouterr().out
    assert "turn 1: " in printed and "solved" in printed
    assert decompile_eval.over_budget(7201, 120.0) is True
    assert decompile_eval.over_budget(7100, 120.0) is False
    tight = namespace(budget_minutes=0.0)
    assert decompile_eval.run_once(gold, entries, 0, tight)["over_budget"] is True


def test_a_failed_turn_appends_exactly_one_assistant_and_one_feedback_message():
    entry = sample_items()[0]
    backend = _RecordingBackend(entry)
    decompile_eval.run_once(backend, [entry], 0, namespace(turns=2))
    first, second = backend.conversations
    assert [message["role"] for message in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == backend.answers[0]
    assert second[3]["content"].startswith("Your function does not compile to the same bytecode: ")
    assert second[3]["content"].endswith("Fix that one difference and reply with the corrected function only.")
    assert len(first) == 2


class _RecordingBackend(backends.Backend):
    name = "recording"

    def __init__(self, entry) -> None:
        self.entry = entry
        self.answers = ["def unrelated():\n    pass\n", "def broken(\n"]
        self.conversations: list[list[dict]] = []
        self.calls = 0

    def complete(self, conversations, max_new_tokens, temperature):
        self.conversations.extend([list(conversation) for conversation in conversations])
        output = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return [output for _ in conversations]


def test_sampling_spreads_over_the_length_buckets():
    entries = [
        items.Item(
            item_id=f"pkg/mod.py:f{index}",
            package="pkg",
            licence="MIT",
            module_path="mod.py",
            qualname=f"f{index}",
            name=f"f{index}",
            listing="",
            target="",
            dis_lines=dis_lines,
            source_lines=1,
            bucket=items.bucket(dis_lines),
            bytecode_hash=f"{index:064x}",
            split="eval",
        )
        for index, dis_lines in enumerate([10, 10, 10, 150, 150, 500])
    ]
    chosen = items.sample(entries, 6, stratify=True)
    assert {entry.bucket for entry in chosen} == set(items.BUCKETS)
    assert chosen == items.sample(entries, 6, stratify=True)


def test_the_served_endpoint_is_the_primary_eval_path(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    assert not backends.served()
    assert backends.default_base_url() == backends.LOCAL_BASE_URL
    assert decompile_eval.backend_choice("auto", "mistralai/Ministral-3-8B-Instruct-2512-BF16") == "transformers"
    monkeypatch.setenv("VLLM_SERVER_URL", "http://10.0.0.4:8000/v1")
    assert backends.served()
    assert backends.default_base_url() == "http://10.0.0.4:8000/v1"
    assert decompile_eval.backend_choice("auto", "mistralai/Ministral-3-8B-Instruct-2512-BF16") == "openai"
    assert decompile_eval.backend_choice("auto", "dummy:gold") == "dummy"
    assert decompile_eval.backend_choice("transformers", "any") == "transformers"


def test_openai_backend_uses_adapter_name_and_passes_seed(monkeypatch):
    base = backends.build_backend("base-model", [], backend="openai", base_url="http://localhost:8000/v1")
    tuned = backends.build_backend(
        "base-model",
        [],
        adapter="decompile-lora",
        backend="openai",
        base_url="http://localhost:8000/v1",
        concurrency=32,
    )
    assert base.model == "base-model"
    assert tuned.model == "decompile-lora"
    assert tuned.concurrency == 32

    seen = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def _fake_urlopen(request, timeout=600):
        seen.append(json.loads(request.data.decode()))
        return _FakeResp()

    monkeypatch.setattr(backends.urllib.request, "urlopen", _fake_urlopen)
    tuned.set_seed(7)
    assert tuned.complete([[{"role": "user", "content": "hi"}]], max_new_tokens=16, temperature=0.2) == ["ok"]
    assert seen[0]["model"] == "decompile-lora"
    assert seen[0]["seed"] == 7


def test_evaluate_can_skip_duplicate_general_check_on_second_split():
    entries = sample_items()
    gold = backends.build_backend("dummy:gold", backends.examples_from_items(entries))
    first = decompile_eval.evaluate(gold, entries, [0], namespace(general_check=True), "eval", run_general_check=True)
    second = decompile_eval.evaluate(
        gold, entries, [0], namespace(general_check=True), "fresh", run_general_check=False
    )
    assert "general_check" in first
    assert "general_check" not in second


def test_the_general_check_runs_through_a_backend():
    entries = general_check.load_items()
    report = general_check.run(backends.build_backend("dummy:gold", []), entries)
    assert report["count"] == len(entries)
    assert 0.0 <= report["score"] <= 1.0
    assert set(report["by_kind"]) <= {"exact", "contains", "words", "regex"}
    assert set(report["by_area"]) == {"code", "instruction", "knowledge", "math", "tool"}


def test_every_general_check_area_has_items_and_graded_gold_answers():
    entries = general_check.load_items()
    areas = {entry["area"] for entry in entries}
    assert areas == {"code", "instruction", "knowledge", "math", "tool"}
    assert all(entry["area"] in areas for entry in entries)
    for entry in entries:
        if entry["kind"] == "words":
            answer = " ".join(["word"] * entry["count"])
        elif entry["kind"] == "regex":
            continue
        else:
            answer = entry["answers"][0]
        assert general_check.score_answer(entry, answer), entry["id"]


def test_the_general_check_grades_every_kind():
    graded = {item["id"]: item for item in general_check.load_items()}
    assert general_check.score_answer(graded["capital"], "Canberra!") is True
    assert general_check.score_answer(graded["capital"], "Sydney") is False
    assert general_check.score_answer(graded["turing"], "It was Alan Turing") is True
    words = {item["id"]: item for item in general_check.load_items() if item["kind"] == "words"}
    assert general_check.score_answer(words["one-word"], "south") is True
    assert general_check.score_answer(words["one-word"], "the south") is False
    regex = {item["id"]: item for item in general_check.load_items() if item["kind"] == "regex"}
    assert general_check.score_answer(regex["year"], "1975") is True
    assert general_check.score_answer(regex["year"], "2075") is False
    with pytest.raises(ValueError, match="unknown check kind"):
        general_check.score_answer({"kind": "nonsense"}, "x")


def test_the_hub_tokenizer_counts_token_ids_not_the_fields_of_an_encoding():
    class Tokenizer:
        def apply_chat_template(self, conversation, tokenize, add_generation_prompt, return_dict):
            ids = [index for message in conversation for index in range(len(message["content"].split()))]
            return UserDict({"input_ids": ids, "attention_mask": [1] * len(ids)})

    counter = object.__new__(build_sft.HubTokenizer)
    counter.tokenizer = Tokenizer()
    conversation = [{"role": "user", "content": "one two three"}, {"role": "assistant", "content": "four five"}]
    assert counter.count(conversation) == 5
