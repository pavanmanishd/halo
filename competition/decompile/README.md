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
| `eval.py` | One-command eval: the agent loop (`--turns K`), turn-1 vs verified@K, per bucket, held-out vs fresh, `--verify-backend {local,baseten}` |
| `backends.py` | Dummy (gold/empty/broken/repair), HuggingFace Transformers, OpenAI-compatible (with token/reasoning usage tracking and `Retry-After` backoff) |
| `baseten_sandbox.py` | Ephemeral Baseten microVM verifier (`BasetenSandboxVerifier`): boots CPython 3.12 `baseten/py-app:latest`, ships `verifier.py`, batches verification over `/process`, guarantees `DELETE` |
| `artifacts/` | Compact verified JSON summaries of Baseten Model API frontier baselines and live Baseten microVM parity runs |
| `build_replay.py`, `data/replay_prompts.jsonl` | 38 general prompts, answered by the base model and mixed into SFT at about 10%; `fetch` rebuilds the pool from Stack Exchange through Firecrawl |
| `general_check.py`, `data/general_check.jsonl` | 30-item regression check, reported by area: instruction following, knowledge, math, code, tool use |
| `DATASET.md` | the dataset card: shape, sources, licence accounting, known limits |
| `writeup/` | the static Space that serves the writeup: `README.md` card plus `index.html`, numbers copied from the table below |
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
| `co_argcount`, `co_posonlyargcount`, `co_kwonlyargcount` | positional, positional-only (`/`) and keyword-only (`*`) parameter counts |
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
list; `data/packages.jsonl` (1,500 rows, 705 KB) is the committed result, snapshot 2026-09-01.

`make_items.py` walks every `.py` file of every package and keeps a pair only when the canonical target —
`ast.unparse` of the function with decorators dropped — recompiles to the original code object. On the full
Python 3.12 standard library (685 modules) that keeps 9,898 pairs, 91% of the functions with 12+ instructions. The
rest are dropped with a reason rather than repaired:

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

PyPI's own feeds are thin on new projects, so `fetch_data.py discover --since 2026-09-01` widens the pool first: it
asks GitHub, through Firecrawl's Alexandria `repositories/search_repos` tool, for young Python repositories, one
query per permissive licence (`language:python created:>2026-09-01 license:mit stars:>10`), 100 results a page and
1,000 per query. Repository names and any `pypi.org/project/<name>` homepage become PEP 503 candidate names, forks
and archived repositories dropped, and every row keeps the repo, stars, creation date, licence and query as
provenance. A call costs 5 credits, so one page of all five queries is 25; the summary prints the call and credit
count. `fresh --candidates data/fresh-candidates.jsonl` tests those names before the feeds, verifies each against
PyPI's JSON API like any other name, and records `discovered_by` as `firecrawl` or `pypi-feed`.

## Recipes

`configs/sft-ministral3-8b-decompile-lora.yaml` — Ministral 3 8B (`ft-mistral`), LoRA r64 on the language
tower's projections, `max_length` 4096, completion-only loss with the family's `[/INST]` marker, one epoch,
`save_strategy: epoch`. About 10% of the rows are replay rows — general prompts answered by the base checkpoint —
so the adapter keeps its general voice instead of answering every question with a function definition.

```bash
python competition/decompile/build_replay.py prompts --count 7000 --out data/replay_cycle.jsonl
VLLM_SERVER_URL=http://localhost:8000/v1 python competition/decompile/build_replay.py collect \
    --prompts data/replay_cycle.jsonl --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out data/replay.jsonl
```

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

A served model is the primary path: with `VLLM_SERVER_URL` in the environment the eval talks to that
OpenAI-compatible endpoint and never loads weights itself; without it, HuggingFace `generate` is the fallback.
The launch line for a served pair:

```bash
# serve the base release and the LoRA adapter together, then point the eval at it
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 --max-model-len 32768 \
    --gpu-memory-utilization 0.9 --enable-lora --max-lora-rank 64 \
    --lora-modules pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora=/tmp/adapter
export VLLM_SERVER_URL=http://localhost:8000/v1
python competition/decompile/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --adapter pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora \
    --items competition/decompile/data/items --splits eval fresh --count 100 \
    --seeds 3 --turns 1 --concurrency 32 --temperature 0.0 --max-new-tokens 2048 \
    --general-check --compare-base
```

Those two lines can be one script: the eval reads the endpoint from the environment just as happily after the
command itself started `vllm serve` in the background and waited for `/v1/models`.

The route is printed before anything loads, and the report records it. A hosted OpenAI-compatible endpoint works
the same way with `--base-url` and `--api-key-env`.

**Time.** The organisers allow two hours per seed for one served-model run, grading included, and 30 minutes for
everything else. The run is sized to fit: 100 items per split, turn 1 is one generation per item, and each repair
turn only regenerates the items that failed, so three turns cost about one pass plus the repair tail. Every turn
prints its own elapsed time, each run prints `N.N min of 120`, and the summary carries `minutes_per_seed` and
`over_budget`, which trips above `--budget-minutes` (default 120). If a run goes over, cut `--count` or `--turns`
before reporting the number: 1.4 h for 200 items at three turns means about 45 minutes per 100. The
`generate` fallback adds a 3-minute weight load to the same generation and is the slower path, not a different
budget.

**Nothing is installed.** The checker is `compile()`, `dis` and `ast` from the image's Python 3.12, so the eval
downloads no toolchain and pip-installs nothing at start; there is no first-run install step to time. The tokenizer
is the only download and only `build_sft.py` asks for it.

The verifier never runs the candidate, so local judging has no sandbox to configure (`--verify-backend local` is the
default): `compile()` builds a code object and is compared, nothing else. A test pins that down with a module body
that would write a file and one that would sleep thirty seconds — both come back exact with neither side effect.

### Isolated verification with Baseten Sandboxes & Model APIs

Decompiling bytecode still produces arbitrary untrusted LLM-generated Python source, and any future extension that
adds runtime fuzzing — or simply isolates `compile()` / recursive AST and code-object traversal away from the host
eval node and pins CPython 3.12 regardless of the host Python version — belongs inside an isolated microVM. Passing
`--verify-backend baseten` boots an ephemeral `baseten/py-app:latest` microVM (`cpu=2`, `memory=4096 MiB`, Debian 13,
native CPython `3.12.16`, `TTL_IDLE=5m`, `TTL_MAX_AGE=30m`, guaranteed `DELETE` in `__exit__`), asserts CPython 3.12,
ships `listing.py` + `verifier.py`, and verifies batches of `(source, target, name, item_id)` inside the microVM —
including multi-turn compile-and-diff feedback (`--turns 3 --verify-backend baseten`):

```bash
export BASETEN_API_KEY=... # or configure ~/.trussrc [baseten]
python competition/decompile/eval.py \
    --model nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B \
    --backend openai --base-url https://inference.baseten.co/v1 --api-key-env BASETEN_API_KEY \
    --items competition/decompile/data/items --splits eval fresh --count 100 \
    --seeds 1 --turns 1 --concurrency 6 --temperature 0.0 --max-new-tokens 4096 \
    --verify-backend baseten --output nemotron-ultra-550b.json
```

Across **4 live Baseten microVMs** (`660` total real-function verifications: `187` `dummy:gold` end-to-end + `473` live
Baseten Model API outputs across 8 verifier outcome kinds), isolated Debian `CPython 3.12.16` microVM verification
matched local macOS `arm64` `CPython 3.12.13` on **`660 / 660` (`100.0%`)** of `(ok, kind, feedback)` tuples, verified
each 187-item split pair in `~3.9–4.3 s` (plus `3.0–5.8 s` microVM boot), and deleted all 4 sandboxes cleanly (`0`
leaked). Full audit records are saved in `artifacts/baseten_sandbox_verification.json`.

## Results

Measured with the manifest's command against vLLM 0.32.0 (`--max-model-len 32768`) on one RTX 6000 PRO: three seeds
(`0, 1, 2`), greedy, one turn, 2,048 new tokens, 16.0 minutes total for both models. `exact@1` is the first answer
compiling to the original's code object (tightened verifier including `co_argcount`, `co_posonlyargcount`, and
`co_kwonlyargcount`). An offline GRPO round with a White Circle policy penalty was also run and regressed to 56.6%
held-out, so the SFT adapter is the submitted checkpoint.

To contextualise our 8B LoRA against much larger hosted models, we evaluated **3 giant open-weight models on Baseten
Model APIs** (`https://inference.baseten.co/v1`, greedy, `max_new_tokens=4096` — 2× our 8B LoRA's budget — with every
output verified inside a live Baseten CPython `3.12.16` microVM via `--verify-backend baseten`) alongside 4 OpenRouter
reference baselines (`max_new_tokens=2048`). Full metrics, token counts, costs, and real microVM diff feedback samples
are recorded in `artifacts/baseten_frontier_eval.json`.

| Model | Provider / Size | Split | Items | exact@1 | `<100` | `100-400` | `>400` |
|---|---|---|---|---|---|---|---|
| Ministral-3-8B-Instruct (base) | vLLM (8B, 3 seeds) | held-out | 99 | 9.1 | 27.3 | 0.0 | 0.0 |
| **Ministral-3-8B + SFT LoRA (ours)** | **vLLM (8B, 3 seeds)** | **held-out** | **99** | **70.7** | **97.0** | **75.8** | **39.4** |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | Baseten API + Sandbox (120B MoE) | held-out | 99 | 19.2 | 45.5 | 12.1 | 0.0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B | Baseten API + Sandbox (550B MoE) | held-out | 99 | 25.3 | 60.6 | 12.1 | 3.0 |
| GLM-5.4 | Baseten API + Sandbox (Frontier MoE) | held-out | 99 | 50.5 | 84.8 | 45.5 | 21.2 |
| Qwen4-35B-A3B | OpenRouter (35B MoE) | held-out | 99 | 18.2 | 48.5 | 6.1 | 0.0 |
| DeepSeek-V4.1-Flash-1017 | OpenRouter | held-out | 99 | 24.2 | 69.7 | 3.0 | 0.0 |
| Claude Haiku 5.5 | OpenRouter | held-out | 99 | 34.3 | 72.7 | 30.3 | 0.0 |
| GPT-6.2-Sol | OpenRouter (proprietary) | held-out | 99 | 87.9 | 97.0 | 93.9 | 72.7 |
| Ministral-3-8B-Instruct (base) | vLLM (8B, 3 seeds) | fresh | 88 | 5.7 | 15.2 | 0.0 | 0.0 |
| **Ministral-3-8B + SFT LoRA (ours)** | **vLLM (8B, 3 seeds)** | **fresh** | **88** | **65.5** | **93.9** | **68.7** | **18.2** |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | Baseten API + Sandbox (120B MoE) | fresh | 88 | 10.2 | 24.2 | 3.0 | 0.0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B | Baseten API + Sandbox (550B MoE) | fresh | 88 | 13.6 | 30.3 | 6.1 | 0.0 |
| GLM-5.4 | Baseten API + Sandbox (Frontier MoE) | fresh | — | *(paused)* | — | — | — |
| Qwen4-35B-A3B | OpenRouter (35B MoE) | fresh | 88 | 25.0 | 57.6 | 9.1 | 0.0 |
| DeepSeek-V4.1-Flash-1017 | OpenRouter | fresh | 88 | 26.1 | 57.6 | 12.1 | 0.0 |
| Claude Haiku 5.5 | OpenRouter | fresh | 88 | 37.5 | 72.7 | 27.3 | 0.0 |
| GPT-6.2-Sol | OpenRouter (proprietary) | fresh | 88 | 87.5 | 93.9 | 97.0 | 63.6 |
| pybytecode-v3-1.5b (prior model, reported) | self-reported (1.5B) | eval | — | 84.33 | — | — | 0 |

Held-out buckets hold 33 items each (3-seed std 0.0); fresh holds 33, 33 and 22 (3-seed std 0.5). Our 8B SFT LoRA beats
the **550B** `NVIDIA-Nemotron-3-Ultra-550B-A55B` (69× larger, only 1/187 length-truncated at 4,096 tokens) by **+45.4 pp**
on held-out `eval` (**+36.4 pp** on `>400`) and **+51.9 pp** on `fresh`, beats `NVIDIA-Nemotron-3.5-Super-VL-120B` by
**+51.5 pp** / **+55.3 pp**, and beats `GLM-5.4` by **+20.2 pp** on held-out `eval` (GLM-5.4's `fresh` split did not run
because the Baseten org encountered an HTTP 402 billing pause immediately after `eval` completed and deleted its
microVM). The 30-prompt general check goes from 56.7 to 63.3 (`code` 42.9 → 57.1, `tool` 71.4 → 85.7, `instruction`
85.7 → 85.7, `knowledge` 42.9 → 42.9, `math` 0.0 → 0.0). The last row is self-reported by that model's author, not
measured on our items: 84.33 overall and 0 above 400 lines is the reason this entry reports per bucket.

## Verification

CPU only, no GPU was used here.

```bash
python -m pytest competition/decompile/tests
```

What the tests pin down: a candidate is compiled and never executed; an exact match on real stdlib functions; a
one-opcode change (`BINARY_OP +` → `-`), a reordered constant pool, an unreferenced constant and a changed
exception table each reported with both sides; a nested code object named in the message; typed failures for
syntax errors, a missing function and an oversized source; a listing and a feedback line identical across two
processes with different hash seeds; extraction that keeps a property and its setter as two items and drops a
closure and a mangled method for the right reasons; a package split with no overlap; dedupe keeping one row per
bytecode; SFT rows that fit 4096 tokens with the dropped rows counted per bucket; replay rows landing at about a
tenth of the train set; the GRPO reward at 1 / 0.5 × similarity / 0; the served endpoint winning over `generate`
when `VLLM_SERVER_URL` is set; the eval loop reporting turn 1 and verified@K separately with one assistant and one
feedback message per failed turn, its elapsed time per turn and its over-budget flag; the general check reporting all five areas; both recipes saving at an epoch
with a legal completions marker.

Measured here (Python 3.12.13, Apple CPU): the full standard library, 685 modules → 9,898 verified pairs in ten
seconds (`freevars` 676, `instructions` 240, `consts` and `syntax` 25); a two-package sdist sample
(charset-normalizer, idna) → 236 pairs, 3 of them in the `>400` bucket; five brand-new packages drawn from the
fresh scan → 480 items, 24 of them in `>400`.

The fresh split is the expensive part of the scan and it has its own numbers. Against the 2026-09-01 snapshot,
`fresh --count 80 --pool 5000` admitted 72 packages in about 40 minutes: 13 from the 5,000 most-downloaded, 37
from PyPI's new-project feed, and 22 from the updated-projects feed. The updated feed was worth nothing until a
parser fix — its links carry the version (`/project/<name>/<version>/`) and the name was being read off the end —
so a fresh split built before that fix is smaller than it should be.

Not verified here: the HuggingFace and OpenAI backends against a real model, both Halo recipes on GPU, and the
full 1,500-package download — those are the queue jobs the orchestrator runs.

## What a submission ships

| Item | Where | State |
|---|---|---|
| LoRA adapter | HuggingFace Hub, public at submission | recipe and seed in `configs/` |
| Training data | HuggingFace Hub dataset, public at submission | `build_sft.py` output plus `replay.jsonl`, card in `DATASET.md` |
| Dataset card | `DATASET.md`, copied to the Hub repo | every package and licence named, `data/packages.jsonl` is the ledger |
| Eval | `competition/decompile/eval.py`, one command, judged on `VLLM_SERVER_URL` | base and tuned numbers in the results table |
| General check | inside the same command, `--general-check` | five areas, base and tuned |
| Writeup | HuggingFace Space (public, static, no sign-in) | source in `writeup/`, the results table and the per-bucket story |
| Post | X, linking the writeup | — |

The writeup is a static Space, so `writeup/README.md` and `writeup/index.html` are the whole site, published as-is
once the numbers above are filled in. Nothing on that page is generated: it is copied from the results table.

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
