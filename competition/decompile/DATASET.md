# Dataset card: `pybytecode-decompile`

Python 3.12 functions as (normalised bytecode listing → source) pairs, mined from permissively licensed PyPI
sdists. One row is one function: a system prompt, a user turn holding the disassembly normalised to instruction
indices, and the function's canonical source as the answer. Every pair is machine-verified: the target source
recompiles with the corpus's own interpreter to a code object identical to the original's, so no row can carry a
wrong label and no model wrote any of them.

| | |
|---|---|
| Hub repo | [`pavanmanishd/pybytecode-decompile`](https://huggingface.co/datasets/pavanmanishd/pybytecode-decompile) |
| Rows | 37,182 training rows: 33,464 verified pairs (every 100–400 and >400-line item that fits 8,192 tokens, plus 20,000 short ones) and 3,718 replay rows; 3,061 held-out rows; items: 87,020 train, 3,087 held-out, 1,114 fresh |
| Format | JSONL, `prompt` holds Halo's conversation list (`system`, `user`, `assistant`) |
| Language | Python 3.12 (source and listing), English (system prompt) |
| Built by | `competition/decompile/fetch_data.py` → `make_items.py` → `build_sft.py` (`build_replay.py` for replay rows) |
| Labels written by | `ast.unparse` and CPython's compiler, checked by `verifier.py`. No model, no distillation |
| Licence of the rows | the union of the sources' permissive licences, one recorded per row (`MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`) |
| Snapshot | every sdist uploaded on or before 2026-09-01 |

## Files

| File | What |
|---|---|
| `items/items_train.jsonl`, `items/items_eval.jsonl`, `items/items_fresh.jsonl` | the items behind the rows: package, licence, module path, qualname, listing, target, disassembly and source line counts, length bucket, bytecode hash |
| `sft/train.jsonl`, `sft/eval.jsonl`, `sft/manifest.json` | the training conversations as trained (8,192-token cap), the held-out split, and the build manifest |
| `replay/replay_se.jsonl`, `replay/replay_prompts_firecrawl.jsonl` | Stack Exchange questions answered by the base checkpoint (mixed in at 10%), and the question pool with its provenance |
| `manifest.json` | counts, drop reasons per reason, length-bucket split, token percentiles, the replay share |
| `items/packages.jsonl` | the frozen corpus list: package, version, licence, sdist URL, sha256 |

## What a row looks like

The listing is deterministic: byte offsets are replaced by instruction indices, jump targets are instruction
indices, set constants are sorted by their rendered form, and line numbers and column positions never appear.
Nested code objects (a generator expression, a nested `def`) follow their parent as indented `code:` blocks.

```text
code: Cls.scaled
qualname: Cls.scaled
args: 2 positional, 0 posonly, 0 kwonly
flags: (none)
vars: self, factor
cellvars: (none)
freevars: (none)
names: (none)
consts: 0: None
   0 RESUME 0
   1 LOAD_FAST self
   2 LOAD_ATTR value
   3 LOAD_FAST factor
   4 BINARY_OP *
   5 RETURN_VALUE
```

and the answer is the verified source:

```python
def scaled(self, factor):
    return self.value * factor
```

## Sources

`packages.jsonl` is the source list: 1,500 PyPI projects, each with the licence found in its own metadata (a PEP
639 expression, the `license` field or the OSI classifier), the version pinned, and the sdist's sha256. Split
counts in the pinned list: 725 MIT, 464 Apache-2.0, 276 BSD-3-Clause, 35 BSD-2-Clause. Nothing here redistributes
an sdist; the rows are derived (listing, source) pairs with the package, module path and licence attached.

`python competition/decompile/fetch_data.py download --pins competition/decompile/data/packages.jsonl` fetches
exactly that list (hashes checked), and `make_items.py` rebuilds the items byte-identically from it.

**Crediting every source.** `packages.jsonl` is the ledger and ships with the dataset: one row per source holding
the project name, the pinned version, the canonical licence id, the evidence the id came from (a PEP 639
`license_expression`, the `license` field or the exact OSI classifier string), the sdist URL and its sha256. Every
item row repeats its `package` and `licence`, so any row in the shipped JSONL traces to one project and one
licence without consulting anything else. The stdlib portion is credited to CPython under `PSF-2.0`. No source is
vendored, no sdist is redistributed, and no row was written by a model.

The held-out split is by package: 5% of packages by a hash of the name, so no module of a held-out package
reaches a training row. The fresh split is packages whose *first* PyPI release is after the snapshot date, so
their code did not exist when the corpus was frozen. Candidate names for it come from GitHub as well as PyPI's
feeds: `fetch_data.py discover` calls Firecrawl's Alexandria `repositories/search_repos` tool, one query per
permissive licence, 100 repositories a page, and keeps each repository's name and any `pypi.org/project/<name>`
homepage. Every name is then verified against PyPI's own JSON API — a first release after the snapshot, a
permissive licence from that API, an sdist uploaded after it — and each row says whether Firecrawl or a feed
surfaced it. Discovery costs 5 Firecrawl credits a call, at most 50 for the five licences at the default cap.

## The replay pool

About 10% of the training rows are replay rows: a general question answered by the base checkpoint, unedited, so
the adapter keeps its general voice. The questions are real Stack Exchange questions rather than our own
one-liners, so no prompt has to be repeated across the thousands of replay rows.

`build_replay.py fetch` asks Firecrawl's Alexandria `questions/accepted_answers` tool for the highest-voted
questions that carry an accepted answer, 30 a page (the tool's cap), once per site and tag, since the tool
refuses a call without one: 66 tags across 19 sites mapped to the five areas `general_check.py` reports: code,
knowledge, math, instruction, writing. Only the question is kept, as a title plus the body converted to text with
its code blocks intact; the accepted answer is discarded, because the base model writes the answer during
`collect`. The committed pool holds 3,848 questions from 194 calls (970 credits); 3,718 answered rows made the training mix.

Filters, each counted in the summary the fetch prints: body 40–2,500 characters; no images, and no question that
is only a link; question score at least 3; no question that points at a picture, a screenshot, an attachment or
"the link below", since a row is text and nothing else; one question per title after normalisation; and nothing
that repeats a prompt in `data/general_check.jsonl` (substring, or more than 80% token Jaccard), so the pool can
never teach the check.

Every row carries its provenance: `site`, `source_url`, `score` and `license`. Stack Exchange content is licensed
CC BY-SA (4.0 on most sites, 3.0 on some), so each row keeps the licence reported for the question and the URL
that attributes it, which is what the licence asks for. The pool is fetched once, committed, and the committed
file is the one the pipeline reads.

One call costs 5 credits, and without a Stack Exchange app key only pages 1–25 of a site are reachable; the Free
plan allows 10 calls a minute, so the fetch waits 6.5 seconds between calls and retries a rate-limited one. The
default asks for 60 prompts per site and tag, 30 a page, and the printed summary reports the calls and credits spent.

## Characteristics that matter to a reviewer

- **No overlap by construction.** Items are deduplicated on a hash of the normalised code object across the whole
  corpus, and the split is per package. `make_items.py` reports `package_overlap_eval` and `package_overlap_fresh`
  and both must be 0.
- **Dropped, not repaired.** 9% of stdlib functions with 12+ instructions cannot be reproduced by any top-level
  function: closures, methods using zero-arg `super()`, name-mangled private attributes, and multi-line statements
  where CPython emits debugger `NOP`s. Those items are removed, with the reason counted in the manifest.
- **Length is the axis.** Every item is tagged `<100`, `100-400` or `>400` disassembly lines; the eval reports each
  bucket, because a prior model on this task scored 84% overall and 0% above 400.
- **Contamination.** The corpus is frozen in time. Anything first released after 2026-09-01 is outside it by
  construction; that includes the fresh eval set and anything a judge writes today.
- **Replay.** About 10% of training rows are general prompts answered by the base model, unedited, so the adapter
  keeps its general voice. `manifest.json` records how many and at what share.

## Publishing

The rows, the items, the replay pool and this card are in
[`pavanmanishd/pybytecode-decompile`](https://huggingface.co/datasets/pavanmanishd/pybytecode-decompile), the adapter in
[`pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora`](https://huggingface.co/pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora).
Both were made for the White Circle Halo competition and trained with [Halo](https://github.com/whitecircle/halo).

## Known limits

- Python 3.12 only: the verifier compares against the interpreter that runs it, and 3.13 renamed and reshuffled
  opcodes.
- Line numbers are not part of the target, so the rows never teach where a line starts; a bytecode-exact answer can
  still be badly formatted.
- Comments, blank lines and import layout are absent from `ast.unparse`'s output by definition.
- Functions whose original spanned multiple lines differently from `ast.unparse`'s single-line form are dropped
  rather than taught.
