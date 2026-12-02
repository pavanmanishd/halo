"""Rewrite a generated item's rule bullets with a hosted chat model, for an optional audited SFT variant.

The caller supplies the key through the environment; this module never stores or prints one and never sends a
request unless the operator runs it.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from game.generate import read_items
from game.prompts import rule_lists

PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}

INSTRUCTION = """Rewrite the wording of this game-rule list. It is shown to a model that must find a move sequence \
that wins under exactly one of two builds, so every fact must survive unchanged.

Keep these exactly as they are: every tile character and its meaning, every key/door/switch/bridge symbol and what \
it controls, every direction, count, timing ("on enter" versus "after leaving"), and the win condition. Do not add, \
remove, merge or reinterpret any rule. Do not mention builds other than this one.

Return a JSON array of strings and nothing else, one entry per input line, in the same order. Each entry is one rule \
line without a leading dash. Lines:
"""


def provider_config(provider: str) -> tuple[str, str]:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    url, key_name = PROVIDERS[provider]
    key = os.environ.get(key_name)
    if not key:
        raise SystemExit(f"{key_name} is not set; export it in your shell before running this script")
    return url, key


def build_request(provider: str, model: str, lines: list[str]) -> dict:
    body = INSTRUCTION + "\n".join(f"{index + 1}. {line}" for index, line in enumerate(lines))
    headers = {"Content-Type": "application/json"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/whitecircle/halo"
        headers["X-Title"] = "Halo game regression data"
    return {
        "url": PROVIDERS[provider][0],
        "headers": headers,
        "body": {
            "model": model,
            "messages": [{"role": "user", "content": body}],
            "temperature": 0.7,
            "max_tokens": 1024,
        },
    }


def parse_lines(text: str, expected: int) -> list[str]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON array in the reply: {text[:200]!r}")
    lines = json.loads(text[start : end + 1])
    if not isinstance(lines, list) or len(lines) != expected:
        raise ValueError(f"expected {expected} lines, got {type(lines).__name__} of length {len(lines)}")
    cleaned = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            raise ValueError(f"empty or non-string line {line!r}")
        cleaned.append(line.strip().lstrip("-").strip())
    return cleaned


def request_lines(provider: str, model: str, lines: list[str], timeout: float = 60.0) -> list[str]:
    config = build_request(provider, model, lines)
    request = urllib.request.Request(
        config["url"],
        data=json.dumps(config["body"]).encode("utf-8"),
        headers={**config["headers"], "Authorization": f"Bearer {os.environ[PROVIDERS[provider][1]]}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{provider} returned HTTP {error.code}: {error.read()[:500]!r}") from error
    return parse_lines(payload["choices"][0]["message"]["content"], len(lines))


def paraphrase_items(items, provider: str, model: str, limit: int | None, dry_run: bool) -> list[dict]:
    rows = []
    for index, item in enumerate(items):
        if limit is not None and index >= limit:
            break
        rules = rule_lists(item)
        for build in ("A", "B"):
            body = [line.removeprefix("- ") for line in rules[build][1:]]
            if dry_run:
                sys.stdout.write(json.dumps(build_request(provider, model, body), indent=2) + "\n")
                return rows
            lines = request_lines(provider, model, body)
            rows.append({"item_id": item.item_id, "build": build, "lines": lines})
            time.sleep(0.1)
        if (index + 1) % 10 == 0:
            sys.stderr.write(f"  paraphrased {index + 1} items\n")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Paraphrase rule lists with Nebius Token Factory or OpenRouter.")
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nebius")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="print the first request and send nothing")
    args = parser.parse_args(argv)
    if not args.dry_run:
        provider_config(args.provider)
    items = read_items(args.items)
    rows = paraphrase_items(items, args.provider, args.model, args.limit, args.dry_run)
    if args.dry_run:
        return 0
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"rows": len(rows), "items": len({row["item_id"] for row in rows})}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
