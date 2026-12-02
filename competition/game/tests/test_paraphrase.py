"""The optional hosted-model paraphrase pass, its request shape and its prompt override."""

import json

import pytest
from game.dataset import load_paraphrases, sft_row
from game.generate import generate_items
from game.paraphrase import build_request, main, parse_lines, provider_config
from game.prompts import render_user, rule_lists, style_for

ITEM = generate_items("train", 3, 1, 0, verbose=False)[0]


def test_request_has_the_provider_endpoint_and_every_line():
    config = build_request("nebius", "some/model", ["first rule", "second rule"])
    assert config["url"].startswith("https://api.tokenfactory.nebius.com/")
    assert config["body"]["model"] == "some/model"
    content = config["body"]["messages"][0]["content"]
    assert "1. first rule" in content
    assert "2. second rule" in content
    assert "JSON array" in content


def test_parse_accepts_an_exact_array_and_rejects_a_short_one():
    assert parse_lines('["a rule", "- b rule"]', 2) == ["a rule", "b rule"]
    with pytest.raises(ValueError):
        parse_lines('["only one"]', 2)
    with pytest.raises(ValueError):
        parse_lines("not json", 1)


def test_missing_key_is_refused(monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        provider_config("nebius")


def test_dry_run_never_needs_a_key(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(json.dumps(ITEM.to_json()) + "\n")
    code = main(["--items", str(items_path), "--out", "unused", "--model", "m", "--dry-run"])
    assert code == 0
    assert "api.tokenfactory.nebius.com" in capsys.readouterr().out


def test_prompt_override_replaces_the_rule_body():
    style = style_for(ITEM)
    override = ["custom rule one", "custom rule two"]
    text = render_user(ITEM, style, {"A": override, "B": rule_lists(ITEM)["B"][1:]})
    a_section = text.split("BUILD B RULES")[0]
    assert "custom rule one" in a_section
    assert "- Movement:" not in a_section
    assert rule_lists(ITEM)["B"][1] in text


def test_dataset_uses_the_loaded_paraphrase(tmp_path):
    path = tmp_path / "paraphrases.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"item_id": ITEM.item_id, "build": "A", "lines": ["custom a"]}),
                json.dumps({"item_id": ITEM.item_id, "build": "B", "lines": ["custom b"]}),
            ]
        )
        + "\n"
    )
    paraphrases = load_paraphrases(str(path))
    row = sft_row(ITEM, paraphrases[ITEM.item_id])
    assert "custom a" in row["prompt"][1]["content"]
    assert "custom b" in row["prompt"][1]["content"]
