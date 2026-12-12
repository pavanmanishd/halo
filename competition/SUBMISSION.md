# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, firecrawl, openrouter, white-circle, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: ft-decompile

## What changed and why

A LoRA on Ministral-3-8B that turns a CPython 3.12 bytecode listing into the Python source of the function. CPython
is the judge: an answer counts only when it compiles to a code object identical to the original's, so no model
grades another model. The training rows come from 1,397 permissively licensed PyPI sdists, each target verified by
the compiler, plus 10% Stack Exchange questions answered by the base model so the adapter keeps its general voice.
The test sets are packages the adapter never saw and packages first released after the corpus snapshot. The code
is in `competition/decompile/`.

## Result

exact@1 on held-out packages over 3 seeds: 9.1% (`0.0909`) for the base model, 70.7% (`0.7071`, std `0.0000`) with
the adapter; on fresh packages released after 2026-09-01: 5.7% (`0.0568`) -> 65.5% (`0.6553`, std `0.0054`).
Measured with vLLM 0.32.0 (`--max-model-len 32768`, `--enable-lora --max-lora-rank 64`) on one RTX 6000 PRO, greedy
decoding (`temperature 0.0`), one attempt, 2,048 new tokens, 3 seeds (`0, 1, 2`), 99 held-out items (33 per
listing-length bucket) and 88 fresh items (33/33/22), under the tightened verifier (which checks `co_argcount`,
`co_posonlyargcount`, and `co_kwonlyargcount` recursively alongside instructions, constants, names, variables,
exception tables, and semantic flags). Total eval wall time: 16.0 min (1.23–1.46 min/seed). Training seed 42.

- held-out, all: 9.1 -> 70.7 (3 seeds, std 0.0)
- held-out, <100 lines: 27.3 -> 97.0
- held-out, 100-400 lines: 0.0 -> 75.8
- held-out, >400 lines: 0.0 -> 39.4
- fresh (released after 2026-09-01), all: 5.7 -> 65.5 (3 seeds, std 0.5)
- fresh, <100 lines: 15.2 -> 93.9
- fresh, 100-400 lines: 0.0 -> 68.7
- fresh, >400 lines: 0.0 -> 18.2
- general check, 30 prompts: 56.7 -> 63.3 (code 42.9 -> 57.1, tool 71.4 -> 85.7, instruction 85.7 -> 85.7, knowledge 42.9 -> 42.9, math 0.0 -> 0.0)

## How to reproduce

Serve the base model and LoRA adapter with vLLM 0.32.0 (`VLLM_SERVER_URL=http://localhost:8000/v1`):

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 --max-model-len 32768 \
  --gpu-memory-utilization 0.9 --enable-lora --max-lora-rank 64 \
  --lora-modules pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora=/tmp/adapter
```

Then run:

```bash
hf download pavanmanishd/pybytecode-decompile items/items_eval.jsonl items/items_fresh.jsonl --repo-type dataset --local-dir competition/decompile/data && python competition/decompile/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora --items competition/decompile/data/items --splits eval fresh --count 100 --seeds 3 --turns 1 --concurrency 32 --temperature 0.0 --max-new-tokens 2048 --general-check --compare-base
```

One GPU; measured on one RTX 6000 PRO in 16.0 minutes for both models across 3 seeds and the general check (without
`VLLM_SERVER_URL`, `eval.py` falls back to `transformers` generate). Training:
`python scripts/training/sft.py competition/decompile/configs/sft-ministral3-8b-decompile-lora-8k.yaml` (453 steps,
117 minutes on one H200).

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Corpus build, SFT, and development evaluation runs (H200, CPU) |
| Hugging Face Jobs | Official 3-seed tightened-verifier vLLM 0.32.0 evaluation and 30-prompt general check on 1x RTX 6000 PRO |
| Firecrawl Alexandria | GitHub repository search for fresh-split candidates and Stack Exchange replay question pool (~1,300 credits) |
| OpenRouter | Frontier baselines on the same eval items (`deepseek-v4.1-flash`, `claude-haiku-5.5`, `qwen4-35b-a3b`, `gpt-6.2-sol`; $2.98) |
| White Circle | Three policies scoring 2,712 offline-GRPO completions as a reward penalty (reported, not shipped) |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

Nothing beyond Halo, the base model, the PyPI packages listed in `items/packages.jsonl` of the dataset, and Stack
Exchange questions (CC BY-SA, licence and URL on every row).

## Limits

Python 3.12 only. Long functions stay hard: 39.4% of >400-line held-out items and 18.2% of >400-line fresh items are
solved. Targets are `ast.unparse` output, so comments and formatting are not recovered. An offline GRPO round with a
White Circle penalty lowered held-out exact@1 to 56.6% (under the earlier transformers eval), so the SFT adapter is
the submission. The verifier recursively checks argument counts (`co_argcount`, `co_posonlyargcount`,
`co_kwonlyargcount`) in addition to instructions, constants, names, variable names, cell/free variables, exception
tables, and semantic flags.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
