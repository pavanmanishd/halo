# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, firecrawl, openrouter, white-circle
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

exact@1 on held-out packages: 9.1% for the base model, 65.7% with the adapter. Greedy decoding, one attempt, 2,048
new tokens, one H200, training seed 42; 99 held-out items, 33 per listing-length bucket, and 88 fresh items, 33/33/22.

- held-out, all: 9.1 -> 65.7
- held-out, <100 lines: 24.2 -> 97.0
- held-out, 100-400 lines: 3.0 -> 66.7
- held-out, >400 lines: 0.0 -> 33.3
- fresh (released after 2026-09-01), all: 5.7 -> 64.8
- fresh, <100 lines: 12.1 -> 87.9
- fresh, 100-400 lines: 3.0 -> 69.7
- fresh, >400 lines: 0.0 -> 22.7
- general check, 30 prompts: 53.3 -> 60.0

## How to reproduce

```bash
hf download pavanmanishd/pybytecode-decompile --repo-type dataset --include 'items/items_eval.jsonl' 'items/items_fresh.jsonl' --local-dir competition/decompile/data && python competition/decompile/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter pavanmanishd/Ministral-3-8B-pybytecode-decompile-lora --items competition/decompile/data/items --splits eval fresh --count 100 --seeds 3 --turns 1 --batch-size 16 --temperature 0.0 --max-new-tokens 2048 --general-check --compare-base
```

One GPU; measured on an H200, about 35 minutes for both models. Training:
`python scripts/training/sft.py competition/decompile/configs/sft-ministral3-8b-decompile-lora-8k.yaml` (453 steps,
117 minutes on one H200).

## What it builds on

Nothing beyond Halo, the base model, the PyPI packages listed in `items/packages.jsonl` of the dataset, and Stack
Exchange questions (CC BY-SA, licence and URL on every row).

## Limits

Python 3.12 only. Long functions stay hard: a third of the >400-line held-out items are solved. Targets are
`ast.unparse` output, so comments and formatting are not recovered. An offline GRPO round with a White Circle
penalty lowered held-out exact@1 to 56.6%, so the SFT adapter is the submission. Greedy decoding makes the three
eval seeds identical. The exact-match check compares instructions, constants, names, variable names,
flags and the exception table but not the argument counts, so a candidate that moves a parameter between
positional, positional-only and keyword-only under the same name still scores as exact; we have not measured how
many scored items that affects.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
