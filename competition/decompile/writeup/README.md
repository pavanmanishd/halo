---
title: Python bytecode to source, checked by the compiler
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

# Bytecode → Python source, checked by the compiler

A post-training entry on Ministral 3 8B. The task: given the normalised `dis` listing of one Python 3.12
function, write source that compiles back to the same code object.

Nothing is executed. The checker calls `compile()` and compares two code objects field by field, so an answer
is either provably identical or comes back with a one-line reason:

```
instr 37: expected LOAD_FAST x, got LOAD_GLOBAL x
```

That one line is the whole repair signal: the eval feeds it back and asks the model to try again, up to K turns.

## Why length

A prior model on this task, `BlazingCustoms/pybytecode-v3-1.5b`, reported 84.33% overall and **0% above 400
disassembly lines**. The hard end of the distribution is the open part, so every number here is reported per
length bucket and the eval always samples the `>400` bucket.

## Results

Filled in when the runs land. `exact@1` is turn 1 without feedback, `verified@K` allows the repair turns.

| Model | Split | Items | exact@1 | verified@K | `<100` | `100-400` | `>400` |
|---|---|---|---|---|---|---|---|
| Ministral-3-8B-Instruct (base) | eval | 100 | | | | | |
| + SFT LoRA | eval | 100 | | | | | |
| + SFT LoRA + offline GRPO | eval | 100 | | | | | |
| Ministral-3-8B-Instruct (base) | fresh | 100 | | | | | |
| + SFT LoRA | fresh | 100 | | | | | |
| + SFT LoRA + offline GRPO | fresh | 100 | | | | | |
| pybytecode-v3-1.5b (prior model, reported) | eval | — | 84.33 | — | — | — | 0 |

`eval` is held out by package; `fresh` is packages whose first PyPI release is after the corpus snapshot, so
their code did not exist when the corpus was frozen.

## Run it yourself

```bash
VLLM_SERVER_URL=http://localhost:8000/v1 python competition/decompile/eval.py \
    --model <hf-user>/pybytecode-decompile-ministral3-8b-lora --splits eval fresh --turns 3 --count 100
```

The same checker runs on your own code:

```bash
python competition/decompile/make_items.py --src path/to/your/tree --package mine --licence MIT \
    --split eval --out /tmp/mine
python competition/decompile/eval.py --items /tmp/mine --splits eval --turns 1
```

## What ships

- Adapter: <hf-user>/pybytecode-decompile-ministral3-8b-lora
- Training data and dataset card: <hf-user>/pybytecode-decompile-corpus, every source and licence credited
- Code: `competition/decompile/` in the training repo

This page is a static Space: `index.html` beside this file is the whole site. Its numbers are copied from the
results table in `competition/decompile/README.md` when the queue jobs land.
