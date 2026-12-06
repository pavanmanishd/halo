"""Replay rows: general prompts answered by the base model, mixed into the SFT set so the adapter keeps its voice.

The prompts are questions from Stack Exchange, fetched through Firecrawl's Alexandria
``questions/accepted_answers`` tool: real, self-contained questions from nineteen sites, so the pool is broad
instead of one sentence cycled a thousand times. Only the question is kept, never the accepted answer: the
answers are sampled from the base checkpoint and never edited, so a replay row shows the model what it already
does rather than what we wish it did. A decompiler fine-tune on 70M tokens of listings would otherwise teach it
to answer every question with a function definition.

    python competition/decompile/build_replay.py fetch --per-site 150
    python competition/decompile/build_replay.py prompts --count 7000 --out data/replay_prompts_cycle.jsonl
    VLLM_SERVER_URL=http://localhost:8000/v1 python competition/decompile/build_replay.py collect \\
        --prompts data/replay_prompts_cycle.jsonl --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
        --out data/replay.jsonl
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import backends
import fetch_data
import general_check

DATA = Path(__file__).with_name("data")
DEFAULT_PROMPTS = DATA / "replay_prompts.jsonl"
DEFAULT_OUT = DATA / "replay.jsonl"

ALEXANDRIA_PROVIDER = "stackexchange-com"
ALEXANDRIA_CAPABILITY = "questions/accepted_answers"
ALEXANDRIA_SOURCE = f"firecrawl:{ALEXANDRIA_PROVIDER}/{ALEXANDRIA_CAPABILITY}"
ALEXANDRIA_CREDITS_PER_CALL = 5
PAGE_SIZE = 30

MIN_BODY_CHARS = 40
MAX_BODY_CHARS = 2500
MIN_SCORE = 3
CONTEXT_REFERENCES = ("this image", "the link below", "screenshot", "attached")

# site: (area the rows land in, the tags to ask for); the tool refuses a call without a tag.
DEFAULT_SITES: dict[str, tuple[str, tuple[str, ...]]] = {
    "stackoverflow": ("code", ("python", "javascript", "sql", "bash", "regex", "git", "c", "java", "excel")),
    "datascience": ("code", ("machine-learning", "deep-learning", "pandas")),
    "softwareengineering": ("code", ("design-patterns", "architecture", "object-oriented")),
    "superuser": ("code", ("windows", "linux", "networking")),
    "unix": ("code", ("bash", "shell-script", "files")),
    "codereview": ("code", ("python", "c", "performance")),
    "math": (
        "math",
        ("calculus", "probability", "linear-algebra", "algebra-precalculus", "combinatorics", "geometry"),
    ),
    "physics": ("knowledge", ("newtonian-mechanics", "thermodynamics", "electromagnetism")),
    "biology": ("knowledge", ("evolution", "human-biology", "genetics")),
    "chemistry": ("knowledge", ("organic-chemistry", "physical-chemistry", "acid-base")),
    "history": ("knowledge", ("world-war-two", "ancient-history", "middle-ages")),
    "cooking": ("knowledge", ("baking", "food-safety", "substitutions")),
    "travel": ("knowledge", ("visas", "air-travel", "trains")),
    "money": ("knowledge", ("taxes", "investing", "credit-card")),
    "law": ("knowledge", ("contract-law", "copyright", "united-states")),
    "puzzling": ("knowledge", ("logical-deduction", "riddle", "mathematics")),
    "english": ("instruction", ("grammar", "word-choice", "meaning")),
    "ell": ("instruction", ("grammar", "word-usage", "meaning")),
    "writing": ("writing", ("fiction", "technical-writing", "style")),
}

AREA_FALLBACK = "knowledge"

_FENCE = re.compile(r"```.*?```", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_INLINE_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BARE_URL = re.compile(r"https?://\S+")
_WORD = re.compile(r"[a-z0-9]+")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def cmd_prompts(args: argparse.Namespace) -> None:
    """Cycle the pool in a fixed order: a count changes how many rows there are, never which prompts.

    The cycle is a modulo of the pool, so every prompt is used once before any prompt is used twice, whichever
    pool file is passed.
    """
    pool = read_rows(args.prompts)
    if not pool:
        raise SystemExit(f"no prompts in {args.prompts}")
    chosen = [pool[index % len(pool)] for index in range(args.count)]
    write_rows(args.out, chosen)
    print(json.dumps({"prompts": len(chosen), "pool": len(pool)}, indent=2))
    print(f"wrote {args.out}")


def cmd_collect(args: argparse.Namespace) -> None:
    entries = read_rows(args.prompts)
    backend = backends.build_backend(
        args.model,
        [],
        adapter=args.adapter,
        backend=args.backend,
        base_url=args.base_url or backends.default_base_url(),
        api_key_env=args.api_key_env,
        batch_size=args.batch_size,
    )
    conversations = [[{"role": "user", "content": entry["prompt"]}] for entry in entries]
    answers = backend.complete(conversations, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    rows = []
    for entry, conversation, answer in zip(entries, conversations, answers, strict=True):
        if not answer.strip():
            continue
        rows.append(
            {
                "prompt": [*conversation, {"role": "assistant", "content": answer.strip() + "\n"}],
                "area": entry.get("area"),
            }
        )
    write_rows(args.out, rows)
    print(json.dumps({"rows": len(rows), "prompts": len(entries), "model": backend.name}, indent=2))
    print(f"wrote {args.out}")


def plain_text(markdown: str) -> str:
    """Markdown to readable text: a link keeps its anchor, an image goes, a fenced block is left byte for byte."""
    parts: list[str] = []
    last = 0
    for match in _FENCE.finditer(markdown):
        parts.append(_INLINE_LINK.sub(r"\1", _IMAGE.sub(" ", markdown[last : match.start()])))
        parts.append(match.group(0))
        last = match.end()
    parts.append(_INLINE_LINK.sub(r"\1", _IMAGE.sub(" ", markdown[last:])))
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def normalize(text: str) -> str:
    """Lowercase, punctuation dropped, whitespace collapsed: the form titles and overlaps compare in."""
    return " ".join(re.sub(r"[^a-z0-9\s]+", " ", text.lower()).split())


def tokens(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(normalize(text)))


def check_references(items: list[dict]) -> list[tuple[str, frozenset[str]]]:
    """The general check's prompts, normalised once each, so every candidate is compared against a short list."""
    return [(normalize(item["prompt"]), tokens(item["prompt"])) for item in items]


def overlaps(references: list[tuple[str, frozenset[str]]], text: str) -> bool:
    """True when the text repeats a general-check prompt: one holds the other, or the tokens agree over 80%."""
    mine = normalize(text)
    words = tokens(mine)
    for reference, theirs in references:
        if mine and reference and (reference in mine or mine in reference):
            return True
        if words and theirs and len(words & theirs) / len(words | theirs) > 0.8:
            return True
    return False


def links_only(body: str) -> bool:
    """A body that is a link and a sentence fragment asks a question only the linked page can answer."""
    if not (_INLINE_LINK.search(body) or _BARE_URL.search(body)):
        return False
    remainder = normalize(_BARE_URL.sub(" ", _INLINE_LINK.sub(r"\1", _IMAGE.sub(" ", body))))
    return len(remainder.split()) < 10


def prompt_of(entry: dict) -> str:
    """The prompt: the title, then the body as text, with any code block intact."""
    question = entry.get("question") or {}
    title = (question.get("title") or "").strip()
    body = plain_text(question.get("body_markdown") or "")
    return f"{title}\n\n{body}".strip()


def licence_of(entry: dict) -> str:
    """The licence the question is redistributed under; Stack Exchange publishes questions as CC BY-SA."""
    question = entry.get("question") or {}
    answer = entry.get("accepted_answer") or {}
    return question.get("content_license") or answer.get("content_license") or "CC BY-SA"


def title_key(entry: dict) -> str:
    return normalize((entry.get("question") or {}).get("title") or "")


def drop_reason(entry: dict, titles: set[str], references: list[tuple[str, frozenset[str]]]) -> str | None:
    """Why this question cannot be a replay prompt, or None when it can."""
    question = entry.get("question") or {}
    if not entry.get("accepted_answer"):
        return "no_accepted_answer"
    title = (question.get("title") or "").strip()
    body = question.get("body_markdown") or ""
    if not title or not body.strip():
        return "empty_question"
    text = plain_text(body)
    if len(text) < MIN_BODY_CHARS:
        return "body_too_short"
    if len(text) > MAX_BODY_CHARS:
        return "body_too_long"
    if _IMAGE.search(body):
        return "image"
    if links_only(body):
        return "links_only"
    if int(question.get("score") or 0) < MIN_SCORE:
        return "low_score"
    if any(marker in f"{title}\n{text}".lower() for marker in CONTEXT_REFERENCES):
        return "context_reference"
    if title_key(entry) in titles:
        return "duplicate_title"
    if overlaps(references, f"{title}\n{text}"):
        return "general_check"
    return None


def build_row(entry: dict, site: str, area: str) -> dict:
    """One pool row: the question as the prompt, with the provenance a licence needs it to carry."""
    question = entry["question"]
    return {
        "prompt": prompt_of(entry),
        "area": area,
        "source": ALEXANDRIA_SOURCE,
        "site": site,
        "source_url": question.get("source_url") or "",
        "license": licence_of(entry),
        "score": int(question.get("score") or 0),
    }


def fetch_units(names: list[str] | None) -> list[tuple[str, str | None]]:
    """The (site, tag) pairs to ask for: a bare site expands to its default tags, ``site:tag`` asks for one tag."""
    units: list[tuple[str, str | None]] = []
    for name in names or list(DEFAULT_SITES):
        site, _, tag = name.partition(":")
        defaults = DEFAULT_SITES.get(site, (AREA_FALLBACK, ()))[1]
        if tag:
            units.append((site, tag))
        elif defaults:
            units.extend((site, default) for default in defaults)
        else:
            raise SystemExit(f"{site} has no default tags and the tool needs one: ask for {site}:<tag>")
    return units


def area_of(site: str) -> str:
    return DEFAULT_SITES.get(site, (AREA_FALLBACK, ()))[0]


def output_path(out: Path | None, force: bool) -> Path:
    """The pool the rows land in: an existing file is only overwritten with --force, else a sibling is written."""
    path = out or DEFAULT_PROMPTS
    if path.exists() and not force:
        return path.with_name(f"{path.stem}_firecrawl{path.suffix}")
    return path


def fetch_command(args: argparse.Namespace, client: object | None = None) -> dict:
    """Fill the prompt pool from Stack Exchange, keeping the question and never the accepted answer."""
    client = client if client is not None else fetch_data.firecrawl_client(args.key_file)
    references = check_references(general_check.load_items())
    interval = getattr(args, "interval", 0.0)
    rows: list[dict] = []
    titles: set[str] = set()
    by_site: dict[str, int] = {}
    by_area: dict[str, int] = {}
    dropped: dict[str, int] = {}
    calls = 0

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for site, tag in fetch_units(args.sites):
        area = area_of(site)
        kept_here = 0
        page = 1
        while page <= args.max_pages and kept_here < args.per_site:
            options = {"site": site, "pagesize": PAGE_SIZE, "page": page, "include_body": True, "sort": "votes"}
            if tag:
                options["tagged"] = [tag]
            alexandria = {"provider": ALEXANDRIA_PROVIDER, "capability": ALEXANDRIA_CAPABILITY, "options": options}
            try:
                result = fetch_data.paced_scrape(client, alexandria, interval)
            except Exception as error:
                print(f"skip {site} page {page}: {error}")
                drop("call_failed")
                break
            calls += 1
            hits = getattr(result, "alexandria", None) or []
            if not hits:
                break
            tool = hits[0]
            if getattr(tool, "error", None) is not None:
                print(f"skip {site} page {page}: {tool.error}")
                break
            data = getattr(tool, "data", None) or {}
            for entry in data.get("results") or []:
                if kept_here >= args.per_site:
                    break
                reason = drop_reason(entry, titles, references)
                if reason is not None:
                    drop(reason)
                    continue
                rows.append(build_row(entry, site, area))
                titles.add(title_key(entry))
                by_site[site] = by_site.get(site, 0) + 1
                by_area[area] = by_area.get(area, 0) + 1
                kept_here += 1
            if not data.get("has_more"):
                break
            page += 1

    out = output_path(args.out, args.force)
    write_rows(out, rows)
    report = {
        "prompts": len(rows),
        "calls": calls,
        "credits": calls * ALEXANDRIA_CREDITS_PER_CALL,
        "kept_by_site": dict(sorted(by_site.items())),
        "kept_by_area": dict(sorted(by_area.items())),
        "dropped": dict(sorted(dropped.items())),
        "out": str(out),
    }
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="build the prompt pool from Stack Exchange through Firecrawl")
    fetch.add_argument("--sites", nargs="+", help="sites to ask, or site:tag pairs; defaults to a broad mix")
    fetch.add_argument("--per-site", type=int, default=60, help="prompts wanted per site, or per site:tag")
    fetch.add_argument("--max-pages", type=int, default=5, help="pages to walk per site and tag; 30 questions a page")
    fetch.add_argument("--out", type=Path, help="defaults to data/replay_prompts.jsonl, which needs --force")
    fetch.add_argument("--force", action="store_true", help="overwrite an existing pool file")
    fetch.add_argument("--key-file", type=Path, help="Firecrawl key file; defaults to $FIRECRAWL_API_KEY")
    fetch.add_argument(
        "--interval", type=float, default=6.5, help="seconds between calls; the Free plan allows 10 a minute"
    )
    fetch.set_defaults(func=fetch_command)

    prompts = sub.add_parser("prompts", help="write the prompt list to sample from")
    prompts.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    prompts.add_argument("--out", type=Path, default=DATA / "replay_prompts_cycle.jsonl")
    prompts.add_argument("--count", type=int, default=7000)
    prompts.set_defaults(func=cmd_prompts)

    collect = sub.add_parser("collect", help="have the base model answer them, and keep every answer")
    collect.add_argument("--prompts", type=Path, default=DATA / "replay_prompts_cycle.jsonl")
    collect.add_argument("--out", type=Path, default=DEFAULT_OUT)
    collect.add_argument("--model", required=True)
    collect.add_argument("--adapter")
    collect.add_argument("--backend", choices=("auto", "dummy", "transformers", "openai"), default="auto")
    collect.add_argument("--base-url", help="defaults to $VLLM_SERVER_URL, then http://localhost:8000/v1")
    collect.add_argument("--api-key-env", default="OPENAI_API_KEY")
    collect.add_argument("--batch-size", type=int, default=4)
    collect.add_argument("--temperature", type=float, default=0.7)
    collect.add_argument("--max-new-tokens", type=int, default=512)
    collect.set_defaults(func=cmd_collect)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
