# Bytecode → Python source, checked by the compiler

A post-training task with an exact, mechanical verifier. The input is the normalised `dis` listing of one
Python 3.12 function; the output is source that must **compile back to the same code object**. Nothing is
executed: the checker calls `compile()` and compares the two code objects field by field, so a plausible-looking
function scores zero and a correct one is provably identical.

The pitch is length. A prior model on this task (`BlazingCustoms/pybytecode-v3-1.5b`, Aug 2026) reported 84%
overall and **0% above 400 disassembly lines**, on Python 3.12 only. Every number here is reported per length
bucket, and the eval always samples the `>400` bucket, so the claim is about the part of the space that is still
open rather than the part that is already solved.

The same checker ships with the model, so anyone can run it on their own `.pyc` files and get either a proof or
a one-line reason.

## Files

| Path | What it owns |
|---|---|
| `verifier.py` | `compile()` under a size and wall-clock limit, target lookup, recursive code-object comparison, the one-line diff, bytecode hash, opcode similarity |
| `listing.py` | The input format: deterministic normalisation of a code object (offsets → instruction indices, sets sorted, no line numbers) |
| `items.py` | Extraction: source tree → verified (listing, target) pairs, length buckets, package split, bytecode dedupe |
| `make_items.py` | CLI for the corpus; writes `data/items/items_{train,eval,fresh}.jsonl` and a manifest |
| `fetch_data.py` | Pins ~1,500 MIT/BSD/Apache PyPI packages to a snapshot date, downloads and unpacks their sdists, and pins a *fresh* set first released after the snapshot |
| `data/packages.jsonl` | The frozen corpus list: package, version, licence, sdist URL and sha256, all uploaded on or before 2026-09-01 |
| `prompt.py` | System prompt, the listing turn, code extraction, the repair turn |
| `build_sft.py` | SFT rows in Halo's conversation format, capped at `max_length` 4096, with the cost of the cap per bucket |
| `build_grpo.py` | Offline-GRPO rows: sample answers, score them with the compiler, one group per prompt |
| `eval.py` | One-command eval: the agent loop (`--turns K`), turn-1 vs verified@K, per bucket, held-out vs fresh |
| `backends.py` | Dummy (gold/empty/broken/repair), HuggingFace Transformers, OpenAI-compatible |
| `general_check.py`, `data/general_check.jsonl` | 24-item instruction/math/knowledge regression check |
| `configs/*.yaml` | Halo SFT and offline-GRPO recipes for Ministral 3 8B, LoRA, one GPU |
| `tests/` | CPU tests: verifier, normalisation, corpus split and dedupe, reward, agent loop, configs |

## The verifier

```python
result = verifier.verify(candidate_source, original_code_object)
# Result(ok=True,  kind='exact',      feedback='')
# Result(ok=False, kind='instructions', feedback='instr 37: expected LOAD_FAST x, got LOAD_GLOBAL x')
```

Compared, recursively through nested code objects (comprehensions and nested functions):

| Field | Why |
|---|---|
| `(opcode, resolved argument)` stream | jumps resolve to an instruction index, constants to their value, names/locals/free vars to the name |
| `co_consts` | order included, so an unreferenced constant (a docstring) still has to match |
| `co_names`, `co_varnames`, `co_cellvars`, `co_freevars` | the compiler's own tables |
| exception table | `try`/`except`/`finally` structure, entry by entry |
| semantic flags | generator, coroutine, async generator, `*args`, `**kwargs` |

Ignored: line numbers, column positions, `co_qualname`, `CO_NESTED` and the other flags a recompile cannot
reproduce. The candidate is never imported or executed: `compile()` runs under a `SIGALRM` deadline (10 s) and a
256 KiB source cap.

The feedback is one line, chosen so a model can act on it: the first differing instruction, or
`exception table entry 2: expected [instr 12-18 -> 24 depth 0], got […]`, or `const 0: expected 'Doc.', got None`,
or `freevar 0: expected __class__, got none`. It is byte-identical across runs and across `PYTHONHASHSEED`
values (`tests/test_verifier.py`).

## Data

`fetch_data.py pin` freezes the list: the 1,500 most downloaded PyPI projects whose licence is MIT, BSD-2,
BSD-3 or Apache-2.0 under PEP 639 expressions, `license` metadata or the OSI classifier, at the newest release
uploaded on or before `--before`, with the sdist URL and sha256. `download` fetches and unpacks exactly that
list; `data/packages.jsonl` (1,500 rows, 692 KB) is the committed result, snapshot 2026-09-01.

`make_items.py` walks every `.py` file of every package and keeps a pair only when the canonical target —
`ast.unparse` of the function with decorators dropped — recompiles to the original code object. On the full
Python 3.12 standard library (685 modules) that keeps 9,898 pairs, 91% of the functions with 12+ instructions. The rest are dropped with a reason rather than repaired:

| Dropped | Why no source can match |
|---|---|
| `freevars` | the function closes over an enclosing scope |
| `instructions` | CPython emits `NOP`s for statements that span lines, and a name-mangled `self.__x` only mangles inside a class |
| `consts` | a docstring-only difference, or a constant the unparsed source folds differently |
| `short` / `long` | under 12 or over 1,500 instructions |
| `module_deep` / `module_too_large` | the module's AST or source is past what one process can walk |

Methods that use zero-arg `super()` are dropped too: the compiler gives them a `__class__` cell that a top-level
function cannot reproduce. Items are deduped on a hash of the normalised code object, split by package (5% of
packages held out), and tagged `<100`, `100-400` or `>400` disassembly lines.

```bash
python competition/decompile/fetch_data.py download --pins competition/decompile/data/packages.jsonl \
    --out competition/decompile/data/sdists
python competition/decompile/make_items.py --manifest competition/decompile/data/sdists/manifest-train.jsonl
python competition/decompile/make_items.py --src /usr/lib/python3.12 --package stdlib --licence PSF-2.0 \
    --split train --out competition/decompile/data/items
```

`fetch_data.py fresh --since 2026-09-01` pins packages whose *first* PyPI release is after the corpus snapshot:
their code did not exist when the corpus was frozen, so no overlap is possible. `make_items.py --split fresh`
turns them into the fresh eval split. The judges' items can be made the same way from any tree, which is also the
documented way to check the model on your own code.

## Recipes

`configs/sft-ministral3-8b-decompile-lora.yaml` — Ministral 3 8B (`ft-mistral`), LoRA r64 on the language
tower's projections, `max_length` 4096, completion-only loss with the family's `[/INST]` marker, one epoch,
`save_strategy: epoch`.

A pilot fits in half an hour: `build_sft.py --out data/sft_pilot --max-rows 8000` takes a stratified 8,000-row
subset, and the recipe's `dataset` line is the only thing to repoint.

`configs/offline-grpo-ministral3-8b-decompile.yaml` — offline GRPO on the sampled-and-scored rows: reward 1 when
the answer compiles to the original bytecode, `0.5 × opcode-sequence agreement` otherwise, 0 when it does not
compile at all. `quantile_norm` advantages, `dapo` loss, the chunked scorer this tower needs.

```bash
# 1. sample answers to a verified SFT model, score them, and keep the failures for another round
python competition/decompile/build_grpo.py prompts --out data/grpo/prompts.jsonl --count 4000
python competition/decompile/build_grpo.py collect --prompts data/grpo/prompts.jsonl \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter checkpoints/decompile-ministral3-8b-lora \
    --completions 8 --out data/grpo/scored.jsonl --failures-out data/grpo/round2_prompts.jsonl
```

## The eval, in one command

```bash
python competition/decompile/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --adapter checkpoints/decompile-ministral3-8b-lora --splits eval fresh --turns 3 --seeds 3 \
    --count 100 --general-check --output eval.json
```

`--count 100` per split, stratified across the three length buckets. `--turns 3` runs the agent loop: the model
answers, the verifier returns one line, the model tries again, up to three times. The report separates
`exact_at_1` (turn 1, no help) from `verified_at_k` (any turn), per bucket, and per split — `eval` is held out by
package, `fresh` is packages first released after the corpus snapshot. `--compare-base` runs the same items
through the base model.

Checking the model on your own code:

```bash
python competition/decompile/make_items.py --src path/to/your/tree --package mine --licence MIT \
    --split eval --out /tmp/mine
python competition/decompile/eval.py --items /tmp/mine --splits eval --turns 1
```

An OpenAI-compatible endpoint (a served vLLM, or a hosted model) works with
`--backend openai --base-url ... --model ... --api-key-env OPENAI_API_KEY`; that path is implemented but was
never called from here.

## Results

Filled in as the runs land. `exact@1` is turn 1 without feedback; `verified@K` allows the repair turns.

| Model | Split | Items | exact@1 | verified@K | `<100` | `100-400` | `>400` |
|---|---|---|---|---|---|---|---|
| Ministral-3-8B-Instruct (base) | eval | 100 | | | | | |
| + SFT LoRA | eval | 100 | | | | | |
| + SFT LoRA + offline GRPO | eval | 100 | | | | | |
| Ministral-3-8B-Instruct (base) | fresh | 100 | | | | | |
| + SFT LoRA | fresh | 100 | | | | | |
| + SFT LoRA + offline GRPO | fresh | 100 | | | | | |
| pybytecode-v3-1.5b (prior model, reported) | eval | — | 84.33 | — | — | — | 0 |

The last row is self-reported by that model's author and is not measured on our items; it is the reason this
entry reports per bucket.

## Verification

CPU only, no GPU was used here.

```bash
python -m pytest competition/decompile/tests
```

What the tests pin down: an exact match on real stdlib functions; a one-opcode change (`BINARY_OP +` → `-`), a
reordered constant pool, an unreferenced constant and a changed exception table each reported with both sides; a
nested code object named in the message; typed failures for syntax errors, a missing function and an oversized
source; a listing and a feedback line identical across two processes with different hash seeds; extraction that
keeps a property and its setter as two items and drops a closure and a mangled method for the right reasons; a
package split with no overlap; dedupe keeping one row per bytecode; SFT rows that fit 4096 tokens with the
dropped rows counted per bucket; the GRPO reward at 1 / 0.5 × similarity / 0; the eval loop reporting turn 1 and
verified@K separately with one assistant and one feedback message per failed turn; both recipes saving at an
epoch with a legal completions marker.

Measured here (Python 3.12.13, Apple CPU): the full standard library, 685 modules → 9,898 verified pairs in ten
seconds (`freevars` 676, `instructions` 240, `consts` and `syntax` 25); a two-package sdist sample
(charset-normalizer, idna) → 236 pairs, 3 of them in the `>400` bucket; five brand-new packages from the fresh
scan → 480 items, 24 of them in `>400`.

Not verified here: the HuggingFace and OpenAI backends against a real model, both Halo recipes on GPU, and the
full 1,500-package download — those are the queue jobs the orchestrator runs.

## Limitations

- Python 3.12 only. The verifier compares against the interpreter that runs it, so a corpus built and a model
  scored on the same version is the whole contract; 3.13 changes several opcodes.
- The instruction stream ignores line numbers, so the model is never taught where a source line starts. That is
  what makes the check cheap, and it is also why a bytecode-exact answer can still read badly.
- Multi-line expressions change the bytecode (`NOP`s), so the canonical target is always `ast.unparse`'s
  single-line form. Functions whose original used line-spanning statements and mangled names are dropped, not
  learned.
- `ast.unparse` cannot reproduce comments, blank lines or import layout. Bytecode-exact is a strict subset of
  "readable".
- The fresh split depends on PyPI's feed at the snapshot date; a package that is deleted takes its items with it.

The corpus is third-party source under MIT, BSD and Apache-2.0 licences, one licence recorded per row and named
in every package's own metadata; nothing here redistributes the sdists themselves, only derived (listing,
source) pairs with the package, path and licence attached.
