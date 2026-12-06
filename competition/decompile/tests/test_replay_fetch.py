"""Replay-pool regressions: the Stack Exchange fetch, its filters, the credit summary and the cycle."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import build_replay  # noqa: E402
import fetch_data  # noqa: E402
import general_check  # noqa: E402

BODY = (
    "I read a CSV of daily readings into a DataFrame and count the rows per day. The first day always comes out "
    "one short, and only after I sort the index. Why does sorting change the count?"
)


def _entry(
    title: str,
    body: str = BODY,
    *,
    score: int = 12,
    url: str = "https://stackoverflow.com/q/1",
    licence: str = "CC BY-SA 4.0",
    answer: str | None = "Because the index lost its own first label.",
) -> dict:
    question = {
        "title": title,
        "body_markdown": body,
        "source_url": url,
        "tags": ["python"],
        "score": score,
        "content_license": licence,
    }
    entry: dict = {"question": question}
    if answer is not None:
        entry["accepted_answer"] = {"body_markdown": answer, "score": 9, "content_license": licence}
    return entry


class FakeStackExchange:
    """One recorded call per scrape, answering from ``pages[(site, tag, page)] = (results, has_more, error)``."""

    def __init__(self, pages: dict[tuple[str, str | None, int], tuple[list[dict], bool, object]]) -> None:
        self.pages = pages
        self.calls: list[dict] = []

    def scrape(self, alexandria: dict) -> SimpleNamespace:
        self.calls.append(alexandria)
        options = alexandria["options"]
        tag = (options.get("tagged") or [None])[0]
        results, has_more, error = self.pages[(options["site"], tag, options["page"])]
        data = {"results": results, "has_more": has_more}
        return SimpleNamespace(alexandria=[SimpleNamespace(error=error, data=data)])


class RateLimitError(Exception):
    """Named as the Firecrawl error ``paced_scrape`` retries on."""


class Flaky:
    def __init__(self, pages: dict[tuple[str, str | None, int], tuple[list[dict], bool, object]]) -> None:
        self.inner = FakeStackExchange(pages)
        self.attempts = 0

    def scrape(self, alexandria: dict) -> SimpleNamespace:
        self.attempts += 1
        if self.attempts == 1:
            raise RateLimitError("10 calls a minute on the Free plan")
        return self.inner.scrape(alexandria)


def _args(
    tmp_path: Path,
    sites: list[str],
    *,
    per_site: int = 10,
    max_pages: int = 3,
    out: Path | None = None,
    force: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        sites=sites,
        per_site=per_site,
        max_pages=max_pages,
        out=out or tmp_path / "pool.jsonl",
        force=force,
        key_file=None,
        interval=0,
    )


def _page(results: list[dict], has_more: bool = False, error: object = None) -> tuple[list[dict], bool, object]:
    return results, has_more, error


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_fetch_walks_pages_and_keeps_the_question_with_its_provenance(tmp_path):
    pages = {
        ("math", "t", 1): _page(
            [_entry("Why is the sum one short?", url="https://math.stackexchange.com/q/1")], has_more=True
        ),
        ("math", "t", 2): _page([_entry("How do I count rows per day?", url="https://math.stackexchange.com/q/2")]),
        ("cooking", "t", 1): _page(
            [_entry("Why does my bread collapse?", url="https://cooking.stackexchange.com/q/3")]
        ),
    }
    client = FakeStackExchange(pages)

    report = build_replay.fetch_command(_args(tmp_path, ["math:t", "cooking:t"]), client=client)

    rows = _rows(tmp_path / "pool.jsonl")
    assert [row["site"] for row in rows] == ["math", "math", "cooking"]
    assert rows[0] == {
        "prompt": f"Why is the sum one short?\n\n{BODY}",
        "area": "math",
        "source": "firecrawl:stackexchange-com/questions/accepted_answers",
        "site": "math",
        "source_url": "https://math.stackexchange.com/q/1",
        "license": "CC BY-SA 4.0",
        "score": 12,
    }
    assert report == {
        "prompts": 3,
        "calls": 3,
        "credits": 15,
        "kept_by_site": {"cooking": 1, "math": 2},
        "kept_by_area": {"knowledge": 1, "math": 2},
        "dropped": {},
        "out": str(tmp_path / "pool.jsonl"),
    }
    first = client.calls[0]
    assert first["provider"] == "stackexchange-com"
    assert first["capability"] == "questions/accepted_answers"
    assert first["options"] == {
        "site": "math",
        "tagged": ["t"],
        "pagesize": 30,
        "page": 1,
        "include_body": True,
        "sort": "votes",
    }
    assert [call["options"]["page"] for call in client.calls[:2]] == [1, 2]


def test_a_tagged_unit_asks_for_that_tag_and_lands_in_code(tmp_path):
    pages = {("stackoverflow", "python", 1): _page([_entry("Why does the count come out one short?")])}
    client = FakeStackExchange(pages)

    report = build_replay.fetch_command(_args(tmp_path, ["stackoverflow:python"]), client=client)

    assert client.calls[0]["options"]["site"] == "stackoverflow"
    assert client.calls[0]["options"]["tagged"] == ["python"]
    assert report["kept_by_area"] == {"code": 1}


def test_each_unusable_question_is_dropped_with_its_reason(tmp_path):
    entries = [
        _entry("Short one", body="Too short."),
        _entry("Long one", body="word " * 600),
        _entry(
            "With a picture",
            body="Here is the chart ![plot](https://example.test/p.png) and the columns I feed into it, which is "
            "what puzzles me about the result.",
        ),
        _entry("See this", body="Why does this fail? https://example.test/paste/abc"),
        _entry("Low votes", score=1),
        _entry(
            "What is this image of",
            body="The picture below shows a kernel panic on boot and I cannot read the top line, so what does it say?",
        ),
        _entry("Never answered", answer=None),
        _entry("No body at all", body="   "),
    ]
    client = FakeStackExchange({("unix", "t", 1): _page(entries)})

    report = build_replay.fetch_command(_args(tmp_path, ["unix:t"]), client=client)

    assert report["prompts"] == 0
    assert report["dropped"] == {
        "body_too_long": 1,
        "body_too_short": 1,
        "context_reference": 1,
        "empty_question": 1,
        "image": 1,
        "links_only": 1,
        "low_score": 1,
        "no_accepted_answer": 1,
    }
    assert _rows(tmp_path / "pool.jsonl") == []


def test_two_questions_with_the_same_title_are_kept_once(tmp_path):
    entries = [_entry("Why is the sum One short?"), _entry("why is the sum one short"), _entry("A different fault")]
    client = FakeStackExchange({("math", "t", 1): _page(entries)})

    report = build_replay.fetch_command(_args(tmp_path, ["math:t"]), client=client)

    assert report["kept_by_site"] == {"math": 2}
    assert report["dropped"] == {"duplicate_title": 1}
    assert [row["prompt"].splitlines()[0] for row in _rows(tmp_path / "pool.jsonl")] == [
        "Why is the sum One short?",
        "A different fault",
    ]


def test_a_question_that_repeats_the_general_check_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(
        general_check, "load_items", lambda: [{"prompt": "What is the capital of Australia?", "area": "knowledge"}]
    )
    entries = [
        _entry(
            "Capital city",
            body="What is the capital of Australia? I have a bet with a friend and want to settle it properly now.",
        ),
        _entry("Row counts", body=BODY),
    ]
    client = FakeStackExchange({("travel", "t", 1): _page(entries)})

    report = build_replay.fetch_command(_args(tmp_path, ["travel:t"]), client=client)

    assert report["dropped"] == {"general_check": 1}
    assert [row["prompt"].splitlines()[0] for row in _rows(tmp_path / "pool.jsonl")] == ["Row counts"]


def test_a_rate_limited_call_is_retried_and_billed_once(tmp_path, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(fetch_data.time, "sleep", lambda seconds: slept.append(seconds))
    pages = {("math", "t", 1): _page([_entry("Why is the sum one short?")])}
    client = Flaky(pages)

    report = build_replay.fetch_command(_args(tmp_path, ["math:t"]), client=client)

    assert client.attempts == 2
    assert report["prompts"] == 1
    assert report["calls"] == 1
    assert slept[1] == 3.0


def test_a_failed_call_is_counted_and_the_next_site_still_runs(tmp_path, capsys):
    pages = {
        ("math", "t", 1): _page([], error="credit limit reached"),
        ("cooking", "t", 1): _page([_entry("Why does my bread collapse?")]),
    }
    report = build_replay.fetch_command(_args(tmp_path, ["math:t", "cooking:t"]), client=FakeStackExchange(pages))

    assert [row["site"] for row in _rows(tmp_path / "pool.jsonl")] == ["cooking"]
    assert report["calls"] == 2
    assert report["credits"] == 10
    printed = capsys.readouterr().out
    assert "skip math page 1" in printed and "credit limit reached" in printed


def test_a_client_that_raises_is_recorded_and_the_fetch_continues(tmp_path):
    class HalfBroken(FakeStackExchange):
        def scrape(self, alexandria: dict) -> SimpleNamespace:
            if alexandria["options"]["site"] == "math":
                raise OSError("connection reset by peer")
            return super().scrape(alexandria)

    pages = {("cooking", "t", 1): _page([_entry("Why does my bread collapse?")])}
    report = build_replay.fetch_command(_args(tmp_path, ["math:t", "cooking:t"]), client=HalfBroken(pages))

    assert report["dropped"] == {"call_failed": 1}
    assert report["kept_by_site"] == {"cooking": 1}


def test_the_fetch_stops_at_the_per_site_quota(tmp_path):
    pages = {
        ("math", "t", 1): _page([_entry(f"Question one about number {index}") for index in range(3)], has_more=True),
        ("math", "t", 2): _page([_entry("A page that should never be read")]),
    }
    report = build_replay.fetch_command(_args(tmp_path, ["math:t"], per_site=2), client=FakeStackExchange(pages))

    assert report["prompts"] == 2
    assert report["calls"] == 1


def test_an_existing_pool_is_only_overwritten_with_force(tmp_path, monkeypatch):
    existing = tmp_path / "replay_prompts.jsonl"
    existing.write_text("{}\n")
    monkeypatch.setattr(build_replay, "DEFAULT_PROMPTS", existing)

    assert build_replay.output_path(None, force=False) == tmp_path / "replay_prompts_firecrawl.jsonl"
    assert build_replay.output_path(None, force=True) == existing
    assert build_replay.output_path(tmp_path / "absent.jsonl", force=False) == tmp_path / "absent.jsonl"


def test_the_default_sites_expand_to_one_unit_per_tag_and_cover_every_area():
    units = build_replay.fetch_units(None)
    assert ("stackoverflow", "python") in units
    assert ("math", "probability") in units
    assert all(tag for _, tag in units)
    assert len(units) == sum(len(tags) for _, tags in build_replay.DEFAULT_SITES.values())
    assert build_replay.fetch_units(["stackoverflow:sql", "cooking"]) == [
        ("stackoverflow", "sql"),
        *(("cooking", tag) for tag in build_replay.DEFAULT_SITES["cooking"][1]),
    ]
    with pytest.raises(SystemExit, match="needs one"):
        build_replay.fetch_units(["a-site-we-never-mapped"])
    assert build_replay.area_of("math") == "math"
    assert build_replay.area_of("cooking") == "knowledge"
    assert build_replay.area_of("a-site-we-never-mapped") == "knowledge"
    assert {area for area, _ in build_replay.DEFAULT_SITES.values()} == {
        "code",
        "instruction",
        "knowledge",
        "math",
        "writing",
    }


def test_overlap_catches_a_repeat_and_lets_a_fresh_question_through():
    references = build_replay.check_references(
        [{"prompt": "What is the capital of Australia?"}, {"prompt": "How many days are in February 2024?"}]
    )

    assert build_replay.overlaps(references, "What is the capital of Australia? A bet is on the line here.")
    assert build_replay.overlaps(references, "In February 2024 how many days are there")
    assert not build_replay.overlaps(references, BODY)
    assert not build_replay.overlaps([], BODY)


def test_the_conversion_keeps_a_fenced_block_and_drops_images():
    body = "The loop below never ends. Why?\n\n```python\nfor tag, row in rows.items():\n    print(tag)\n```\n"
    text = build_replay.plain_text(body)
    assert "for tag, row in rows.items():" in text
    assert build_replay.plain_text("see [the docs](https://example.test/docs) now") == "see the docs now"
    without_image = build_replay.plain_text("before ![a plot](https://example.test/p.png) after")
    assert "example.test" not in without_image
    assert without_image.startswith("before") and without_image.endswith("after")


def test_the_cycle_uses_each_prompt_before_repeating_one(tmp_path):
    pool = tmp_path / "pool.jsonl"
    prompts = [f"Question {index} about one specific thing" for index in range(40)]
    pool.write_text("".join(json.dumps({"prompt": text, "area": "knowledge"}) + "\n" for text in prompts))
    out = tmp_path / "cycle.jsonl"

    build_replay.cmd_prompts(SimpleNamespace(prompts=pool, out=out, count=90))

    rows = _rows(out)
    assert len(rows) == 90
    assert len({row["prompt"] for row in rows[:40]}) == 40
    assert [row["prompt"] for row in rows] == [prompts[index % len(prompts)] for index in range(90)]


def test_an_empty_pool_is_refused(tmp_path):
    pool = tmp_path / "empty.jsonl"
    pool.write_text("")
    with pytest.raises(SystemExit):
        build_replay.cmd_prompts(SimpleNamespace(prompts=pool, out=tmp_path / "cycle.jsonl", count=5))
