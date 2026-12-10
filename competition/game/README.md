# Two-build game regression items

A deterministic tile game, two builds of its rules and an exact label for every item. The model reads one map,
two rule lists that differ in exactly one mechanic, and a move limit. It replies with the shortest key sequence
that wins under exactly one build, or `none` when no sequence within the limit tells the builds apart. A game
tester can replay the reply under both builds, so a correct answer is a regression test for the patch.

```
$ python competition/game/generate.py --split eval --seed 7000 --n-witness 1 --n-none 0 --out /tmp/item.jsonl --quiet
$ python competition/game/eval.py --model dummy:solver --seeds 1 --n-witness 1 --n-none 0
```

## Simulator

The map is a rectangle of terrain (`.`, `#`, `*` ice, `G` goal, `^` spikes) with objects on top of it: `k`/`d`
keys and doors, `s`/`b` switches and bridges, `x` blocks and `p` the player start. One simulator handles every
mechanic; an item's two rule sets share all six mechanics and differ in one:

| mechanic | build A / build B |
|---|---|
| `keys` | opening a door spends the key / keeps it |
| `bridges` | a switch flips on entering its tile / at the end of the move that leaves it |
| `ice` | a slide stops on a switch tile / slides over it |
| `blocks` | only one block is pushed / a whole line moves together |
| `hazards` | spikes lose the run / spikes are painted floor |
| `goals` | any goal wins / every goal must be visited |

Every action is `U`, `D`, `L`, `R` or `W`; a blocked press is a no-op and still counts. Ice slides through the
tiles a move enters until the next tile cannot be entered. A won or lost run is frozen. The full prose contract
is rendered into every prompt by `game/prompts.py`.

## Labels

`game/search.py` runs BFS over the product of the two builds' states with one action applied to both. The first
depth at which exactly one build has won is the shortest witness. A `none` item is certified by exhausting the
product up to its limit; that certificate is bounded by the limit, not global. A `none` item is either
`equivalent` (both builds can win, with the same winning prefixes) or `unreachable` (neither can). About 14% of
the `none` set is unreachable, the rest is the harder equivalent kind.

`game/canonical.py` dedupes under the eight rotations/reflections, independent renamings of the key/door symbols
and of the switch/bridge symbols, and swapping the two build labels. The item id is a hash of that canonical
form, so regenerating the same seed gives the same ids.

Splits hold out both combinations and topologies:

| split | feature sets | topologies |
|---|---|---|
| train | 10 sets over keys, bridges, ice, blocks, hazards, goals | open, corridor, rooms, ice chamber |
| eval | 3 disjoint sets: blocks+hazards, ice+keys+bridges, keys+bridges+hazards | spiral (never trained), open, ice chamber |

## Datasets

Generated into `competition/game/data/` (not committed; publish them on the Hub for the submission):

| file | rows | contents |
|---|---|---|
| `train_items.jsonl` | 8,000 | 4,000 witness + 4,000 none, balanced A/B, 6 mechanics |
| `sft_train.jsonl` | 8,000 | Halo SFT `prompt` conversations; 579 prompt tokens on average, 757 maximum |
| `grpo_train.jsonl` | 2,000 prompts | 8,000 completions, 4 per prompt, rewards `1.0`/`0.85`/`0.0` from the verifier |
| `eval_0..2.jsonl` | 200 each | 100 witness + 100 none for seeds 7000, 7001, 7002 |

The 8,000 training labels were re-verified with `verify_item` after generation: all 8,000 pass a fresh BFS and
replay. The SFT file is 18 MB; the GRPO file is 4.8 MB.

Reproduce them:

```bash
python competition/game/generate.py --split train --seed 20261203 \
  --n-witness 4000 --n-none 4000 --out competition/game/data/train_items.jsonl
python competition/game/dataset.py sft --items competition/game/data/train_items.jsonl \
  --out competition/game/data/sft_train.jsonl
python competition/game/dataset.py grpo --items competition/game/data/train_items.jsonl \
  --max-items 2000 --seed 7 --out competition/game/data/grpo_train.jsonl
for s in 7000 7001 7002; do
  python competition/game/generate.py --split eval --seed "$s" --n-witness 100 --n-none 100 \
    --out "competition/game/data/eval_$((s - 7000)).jsonl"
done
```

## Evaluation

One command, fresh items from the generator, no stored answers needed:

```bash
python competition/game/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 3
python competition/game/eval.py --model checkpoints/game-qwen3-4b-sft-lora/checkpoint-500 --seeds 3
python competition/game/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 3 --seed-base 9100   # fresh sample

A checkpoint directory holding `adapter_config.json` resolves its base model automatically, so the same command
scores the base id and the adapter; `--adapter` takes a detached adapter directory instead.
```

Each seed generates 100 witness and 100 `none` items (`--n-witness`, `--n-none`). An answer is correct on a
witness item when it names a build, stays within the limit and replays to a win under that build and not the
other. It is correct on a `none` item when it is exactly `none`. The score is the mean of witness accuracy and
none accuracy, averaged over seeds; `excess_moves` is the mean over valid witnesses of moves minus the optimal
length; the report also carries valid rate, format-error rate and slices by topology, mechanic and feature set.
`--out` writes the JSON and `--dump` writes one line per item. Greedy decoding is the default; `--temperature`
and `--top-p` switch to sampling.

Baselines on 3 seeds of 100 + 100 items:

| responder | witness acc | none acc | score | excess |
|---|---|---|---|---|
| exact solver (`dummy:solver`) | 1.000 | 1.000 | 1.000 | 0.00 |
| always `none` (`dummy:none`) | 0.000 | 1.000 | 0.500 | - |
| random play (`dummy:random`) | 0.000 | 0.000 | 0.000 | - |
| random search, 128 trials (`dummy:search`) | 0.200 | 1.000 | 0.600 | 0.93 |

The solver has privileged access to the formal rules and is an upper bound, not a baseline to beat. Always
`none` is the real floor at 0.500 because the classes are balanced; random play scores zero, and random search
buys witness hits by answering `none` whenever its trials fail, which is why its none accuracy is perfect.

## Training

One GPU, from the checkout root:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/game/configs/qwen3-4b-game-sft-lora-1gpu.yaml
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/grpo/offline.py competition/game/configs/qwen3-4b-game-offline-grpo-1gpu.yaml
```

The configs point at the generated files. On a machine that only has the checkout, upload `sft_train.jsonl` and
`grpo_train.jsonl` to the Hub first and pass `--dataset=<org>/<name>` (the loader accepts one id) or change
`dataset:` in the config. The SFT run is 8,000 rows over two epochs, about 9.3M prompt tokens, on a 24 GB card or
larger. The GRPO run
takes the verifier-rewarded groups for two epochs. Estimated on an RTX 6000 PRO at $2.75/hour: SFT 1 to 2 hours,
offline GRPO 1 to 2 hours, both evaluations under an hour; budget 3 to 6 GPU-hours ($8 to $17) including a pilot
and reruns.

The GRPO config starts from the base model. To continue after SFT, merge the adapter and point the GRPO config's
`model_name_or_path` at the merged directory:

```bash
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/game-qwen3-4b-sft-lora/checkpoint-500 \
  --output_dir checkpoints/game-qwen3-4b-merged
```

## Replay viewer

```bash
python competition/game/viewer.py --items competition/game/data/eval_0.jsonl --index 0 --out replay.html
```

One item per page: the witness is replayed under both builds with step/play controls, keys held, open doors and
bridge states, the two rule lists and the certified answer. The page is a single file with inline CSS/JS and no
external assets, ready for a HuggingFace Space or a Lovable embed.

## Rule paraphrases

Three prompt wrappers (`tester`, `brief`, `notebook`) vary the instructions, headings and answer contract; a
seeded hash picks one per item so the training set sees all three. The optional hosted pass rewrites the rule
bullets for a further style:

```bash
NEBIUS_API_KEY=... python competition/game/paraphrase.py \
  --items competition/game/data/train_items.jsonl --out competition/game/data/rules_paraphrased.jsonl \
  --provider nebius --model <model-id> --limit 50
python competition/game/dataset.py sft --items competition/game/data/train_items.jsonl \
  --paraphrase competition/game/data/rules_paraphrased.jsonl --out competition/game/data/sft_train_paraphrased.jsonl
```

`--dry-run` prints the first request without a key. The pass only rewrites wording; every returned list is
checked for the right length and each paraphrase has to be audited by hand before training, because no automated
check can prove that a rephrased rule kept its meaning.

## Tests

```bash
pytest competition/game/tests
```

87 tests: transition semantics for every variant, BFS against brute-force enumeration, canonical invariance
under all transforms and renamings, generator invariants (certified labels, balance, held-out sets, dedupe,
determinism), parser and reward tiers, dataset row shapes, eval aggregation with dummy responders and the HTML
replay.

## Files

```
competition/game/
  game/world.py        maps, compiled levels, states, text grids
  game/rules.py        the six mechanics and rule sets
  game/transition.py   one deterministic step
  game/search.py       paired BFS and single-build BFS
  game/canonical.py    D4 + symbol renaming + build-swap key
  game/maps.py         open, maze, rooms, spiral and ice-chamber topologies
  game/layout.py       mechanic cases and decoys on a topology
  game/generate.py     seeded item generation, split sets, dedupe
  game/items.py        stored item schema
  game/prompts.py      map/legend/rules/controller/answer rendering
  game/verifier.py     parser, replay scoring, reward, label verifier
  game/responders.py   dummy, random-play and HuggingFace chat responders
  game/evaluate.py     the eval loop, slices and report
  game/viewer.py       static side-by-side replay
  game/dataset.py      SFT and offline-GRPO writers
  game/paraphrase.py   optional Nebius/OpenRouter rule rewrite
  generate.py, dataset.py, eval.py, viewer.py   entry points
  configs/             Qwen3-4B LoRA SFT and offline GRPO, one GPU
  tests/               pytest suite and tiny hand-built maps
```

## Limits

- `none` is certified only up to the item's limit (3 to 14 moves), which is the task's own contract.
- The rule prose is generated from the same variant table as the simulator. A paraphrase pass still needs the
  manual audit above.
- The offline GRPO completions are solver answers and mutations, not samples from the base model. Regenerating
  them with the policy is the natural next step if the offline run underperforms.
- The baseline table above comes from the exact solver, random play and the dummy responders. The measured base
  and fine-tuned results are in `competition/SUBMISSION.md` and the manifest.
