# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: ft-game

## What changed and why

A LoRA on Qwen3-4B that writes regression tests for game patches. It reads a tile-game map and two builds of the
rules that differ in one mechanic, and answers with the shortest key sequence that wins under exactly one build, or
`none` when no sequence within the move limit separates them. Labels come from an exact breadth-first search over
both builds at once, and every answer is scored by replaying it in the simulator, so no model grades another. The
eval holds out mechanic combinations and a map topology the model never trained on. The code is in
`competition/game/`.

## Result

Score (mean of witness accuracy and `none` accuracy) over 3 seeds of 100 witness + 100 `none` freshly generated
items, greedy decoding: 0.000 for the base model, 0.778 with the adapter.

- score, seed 7000: 0.000 -> 0.775
- score, seed 7001: 0.000 -> 0.750
- score, seed 7002: 0.000 -> 0.810
- witness accuracy, 3 seeds: 0.000 -> 0.600
- `none` accuracy, 3 seeds: 0.000 -> 0.957
- witness accuracy on the spiral topology, never trained: 0.000 -> 0.663
- witness accuracy, blocks changed: 0.000 -> 0.314
- witness accuracy, bridges changed: 0.000 -> 0.314
- general check, 40 prompts (5 areas × 8): 0.975 -> 0.950 (instruction 1.000, knowledge 1.000, code 1.000, math 0.875, tool 1.000 -> 0.875)
- references: always `none` scores 0.500; random search with 128 trials scores 0.600

## How to reproduce

```bash
python competition/game/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter pavanmanishd/Qwen3-4B-game-regression-tester-lora --seeds 3 --general-check
```

One GPU; measured on an H100, about 10 minutes. Training:
`python scripts/training/sft.py competition/game/configs/qwen3-4b-game-sft-lora-1gpu.yaml` (500 steps, 1,003 s on
one H100) on the data from `generate.py` and `dataset.py`, also published as the dataset.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | CPU generation and verification checks, base-model evaluations, and SFT + 3-seed evaluations on 1x H100 |
| Hugging Face Jobs | 40-prompt and shared 30-prompt deterministic general-capability checks on 1x RTX 6000 PRO |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

Nothing beyond Halo and the base model.

## Limits

Witness accuracy is lowest where the changed mechanic needs several interacting objects (blocks and bridges, 0.31).
`none` labels are certified up to each item's move limit, not globally. The simulator is small and fully specified;
a real game needs its rules written down before this applies.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
