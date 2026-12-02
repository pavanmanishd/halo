"""The static replay page: frames per build and embedded data."""

import json
import re

import pytest
from game.generate import generate_items
from game.viewer import build_frames, render_html

ITEMS = generate_items("eval", 7000, 6, 2, verbose=False)


def test_frames_show_one_decisive_step():
    item = next(item for item in ITEMS if item.witness is not None)
    steps = build_frames(item)
    assert len(steps) == len(item.witness) + 1
    assert steps[0]["A"]["status"] == steps[0]["B"]["status"] == "running"
    assert {steps[-1]["A"]["status"], steps[-1]["B"]["status"]} == {"won", "lost"} or (
        steps[-1]["A"]["status"] == "won" and steps[-1]["B"]["status"] == "running"
    )
    assert steps[-1]["action"] == item.witness[-1]


def test_html_embeds_the_frames_and_the_answer():
    item = next(item for item in ITEMS if item.witness is not None)
    html = render_html(item)
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert match
    data = json.loads(match.group(1))
    assert data["answer"] == item.answer()
    assert data["limit"] == item.limit
    assert len(data["steps"]) == len(item.witness) + 1
    assert "http://" not in html and "https://" not in html
    assert "Build A" in html and "Build B" in html


def test_viewer_refuses_a_none_item():
    item = next(item for item in ITEMS if item.witness is None)
    with pytest.raises(ValueError):
        build_frames(item)
