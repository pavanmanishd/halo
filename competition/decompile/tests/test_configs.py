"""Recipe regressions: every config saves at an epoch and keeps the completions marker legal."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = DECOMPILE_DIR / "configs"
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

SFT = CONFIG_DIR / "sft-ministral3-8b-decompile-lora.yaml"
GRPO = CONFIG_DIR / "offline-grpo-ministral3-8b-decompile.yaml"


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_no_recipe_saves_on_steps():
    for path in (SFT, GRPO):
        config = load(path)
        assert config["save_strategy"] == "epoch", path.name
        assert "save_steps" not in config, path.name


def test_the_sft_recipe_fits_the_window_the_builder_caps_to():
    config = load(SFT)
    assert config["max_length"] == 4096
    assert config["packing"] is True
    assert config["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert config["use_liger_kernel"] is False
    assert config["dataset"] == ["competition/decompile/data/sft/train.jsonl"]
    assert config["lora_r"] == 64


def test_the_completions_marker_is_only_set_with_completions_only():
    config = load(SFT)
    marker = config.get("assistant_message_template")
    assert (marker is None) == (not config.get("train_on_completions_only", False))
    if marker is not None:
        assert marker == "[/INST]"


def test_the_grpo_recipe_takes_the_chunked_scorer_and_a_full_group():
    config = load(GRPO)
    assert config["use_chunked_grpo_logprobs"] is True
    assert config["drop_degenerate_groups"] is True
    assert config["max_prompt_length"] + config["max_completion_length"] <= 4096
    assert config["dataset"] == ["competition/decompile/data/grpo/scored.jsonl"]
    assert config["use_peft"] is True


def test_the_writeup_is_a_static_space_carrying_the_manifest_numbers():
    space_readme = DECOMPILE_DIR / "writeup" / "README.md"
    page = (DECOMPILE_DIR / "writeup" / "index.html").read_text()
    card = space_readme.read_text()

    assert card.startswith("---\n")
    assert "sdk: static" in card
    assert "baseUrl" not in page  # a static page, not a Gradio or Streamlit app
    assert "pybytecode-v3-1.5b" in page
    manifest = yaml.safe_load((DECOMPILE_DIR.parent / "submission.yaml").read_text())
    for point in manifest["result"]["points"]:
        if point["label"].startswith("general check"):
            continue
        assert f"<td>{point['baseline']:.1f}</td>" in page, point["label"]
        assert f"<td>{point['value']:.1f}</td>" in page, point["label"]
    assert page.count("<td>84.33</td>") == 1
