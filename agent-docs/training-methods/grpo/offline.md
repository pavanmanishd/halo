# Offline GRPO

Offline GRPO trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward. Trainer `OfflineGRPOTrainer`, script `scripts/training/grpo/offline.py`, config `OfflineGRPOConfig` ([field reference](../../reference/configuration-reference.md#offlinegrpoconfig)).

- **Models:** decoder-only, text-only. An encoder-decoder model is refused at construction, and the script refuses an image column.
- **Parallelism:** EP, TP, EP+TP, EP+ETP, pure ETP (`ep_size=1`), CP, EP+CP, PP, PP+EP and PP+ETP.
- **CP:** full fine-tuning only. PEFT and native expert LoRA are rejected under CP, even at `kl_beta: 0`.
- **PP:** full fine-tuning with both `max_prompt_length` and `max_completion_length` set; rows pad to the two caps' sum. `use_chunked_grpo_logprobs`, `compute_metrics` and PEFT are refused ([Trainer support](../../parallelism/pipeline-parallelism.md#trainer-support)).

![Offline GRPO pipeline: per-group advantages at tokenization, then a floored per-token loss with optional k3 KL, normalized by loss_type](../../assets/diagrams/offline_grpo_pipeline.png)

## Dataset

Three conversational columns. A group is one **row**: put every completion of a prompt in one row, since two rows with the same prompt stay two groups.

| Column | Type | Contents |
|---|---|---|
| `prompt` | `list[dict]` | Message list (`{"role", "content"}`) |
| `completions` | `list[list[dict]]` | One message list per completion (typically 4–16) |
| `rewards` | `list[float]` | One reward per completion |

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

- A singleton or exactly-tied group gets advantage 0 under every method, and so does any group whose IQR is 0 under `robust` (one success among seven failures).
- A `completions`/`rewards` length mismatch, an empty tokenized prompt, or a non-finite reward raises, naming the row or group.
- Strict templates (Qwen3.5) work: the script renders `prompt + completion` and strips the prompt.
- A `tools_field` column is passed as `tools=`, and a `reasoning_effort_field` column as `reasoning_effort=`.
- Every split, one passed to `evaluate()` included, must be a map-style `datasets.Dataset`: the sampler cuts rows by group, and anything else raises.
- A run that never evaluates (`eval_strategy: "no"` with `eval_on_start` off) and holds no run-start KL reference leaves the test split unrendered and untokenized, and builds no `generate_eval_examples` dataset: the script passes the trainer no eval split, so a later `evaluate()` must supply one. The training split's rows are the same either way.

`scripts/inference/reward_model/rejection_sample.py` emits this shape with `--output_format offline_grpo`. `scripts/before_training/score_offline_grpo.py` writes the `rewards` of rows that carry only `prompt` and `completions` with any reward terms, a `whitecircle` term included ([Offline GRPO](rewards/whitecircle.md#offline-grpo)).

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.6-35B-A3B
dataset:
  - path/to/gsm8k_<model>_offline_grpo.jsonl
advantage_method: quantile_norm
loss_type: dapo
kl_beta: 0.0
initial_min_log_prob: -0.5
max_prompt_length: 512
max_completion_length: 6144
expert_parallel_size: 8
learning_rate: 5.0e-06
```

Per token the default `policy_gradient_formulation: prob_weighted` trains `-(π·A)`, and `reinforce` trains `-(log π·A)`. `min_log_prob` floors the log-probs of negative-advantage rows only, below 0, ramped linearly from `initial_min_log_prob` when that is set (refused with no floor to ramp toward). `kl_beta` is the k3 KL coefficient (Schulman's KL estimator, [Reference model](#reference-model)). Types and defaults: [OfflineGRPOConfig](../../reference/configuration-reference.md#offlinegrpoconfig).

- The shipped recipes run `learning_rate: 5.0e-06`, the top of the SFT full-FT band; a wider batch helps ([sizing](../sft.md#learning-rate-and-global-batch-size)).
- Both length knobs truncate, and the tokenizer's window is pinned only when both are bounded. A completion cut at its cap gets no EOS, so it is never taught to stop there.

### Advantages

Rewards map to advantages per group at preprocessing, then clip to `[-10, 10]`.

| `advantage_method` | Formula | Best for |
|---|---|---|
| `quantile_norm` (default) | inverse normal CDF of ranks | ordinal or outlier-heavy rewards |
| `z_norm` | `(r - mean) / (std + ε)` | normal reward distributions |
| `minmax` | `2(r - min)/(max - min) - 1` | bounded `[-1, +1]` advantages |
| `quantile_uniform` | uniform from ranks | most outlier-tolerant |
| `robust` | `(r - median) / IQR` | extreme outliers |

- `best_completion_emphasis` takes `0.0` (off), a float above `1.0` (`2.0` = 2× weight) or `"auto"` (`3.0 + 2.0·std/(1.0 + std)`); any other value raises.
- `drop_degenerate_groups: true` raises if it empties the dataset. Near-ties are kept at full scale under the rank methods.

### Loss types

Each row carries the weight `w = 1/group_size`, and the loss divides by one denominator over every row of the optimizer step: all accumulation micro-batches on every data-parallel rank, a shorter last window included. How `per_device_train_batch_size`, `gradient_accumulation_steps` and the data-parallel ranks split the step's rows changes no row's weight. With `T` a row's supervised tokens and the sums over the step's rows:

| `loss_type` | Row weight in the step | Use |
|---|---|---|
| `dapo` (default) | `w·T / Σ w·T`: every token of the step at its row's `w` | the token-level form, TRL's `dapo` without importance ratios |
| `grpo` | `w / Σ w`, over the row's mean token loss | completions of very different lengths, each counting alike |
| `dr_grpo` | `w·T / (Σ w × max_completion_length)` | no length bias from the denominator; a `null` cap raises at init |

- A group counts equally only approximately. The sampler deals a group's rows across steps, and each step divides by the weights of the rows it holds, so a group's share follows how many of its rows share a step. With group sizes 4 to 16, a simulation put the largest groups about 27% above the smallest at 8 rows per step and about 3% at 64.
- `loss_type: bnpo` raises when the config is built, from a YAML, a CLI flag or Python, and names the two forms to choose from: `dapo`, the step-wide token mean, and `grpo`, every completion alike whatever its length.
- A step whose rows hold no supervised token divides its zero `dapo` numerator by 1; a weighted token count below 1 is a real denominator.
- Evaluation keeps per-batch normalization: each evaluation batch divides by its own rows, so `eval_loss` depends on `per_device_eval_batch_size` and is not the estimator the train loss is.

### Training forward

Every training micro-batch of more than one row is flattened into one sequence call where the family's rows isolate: the rows' real tokens concatenated, each row's positions restarting at 0, and the family's segment markers (`seq_idx`, `cu_seq_lens`) keeping its conv, delta-rule and Mamba state per row. The head then scores each row's real completion tokens alone, so neither the prompt nor the completion padding is forwarded or projected. A run at `per_device_train_batch_size: 1` has no padding to skip and keeps its own forward; the flag is decided from that field, so a trailing one-row accumulation micro-batch of a larger batch still takes the packed call. The packed call hands a flash backend the `deterministic` flag `FLASH_ATTENTION_DETERMINISTIC` asks for, as the padded forward's flash kernel reads it: a deterministic run fixes the order of the varlen dq scatter, and a default one scatters the step's loss between identical launches as the base does. FA4's dedicated head_dim-256 backward has no validated deterministic mode and is never asked.

- **Families and backends.** A flash backend (FA2, FA3, FA4 or Inkling 2's relative-flex kernel) reads the rows' boundaries off `position_ids`; a dense backend builds its causal mask from the same `position_ids`, at a mask as wide as the whole flattened micro-batch, and the run warns once. On a GPU where the padded default is SDPA, a run whose micro-batches will pack loads the loader's varlen flash backend instead (FA3 on Hopper), so the packed forward never falls to that dense mask. What must isolate is the family ([Document isolation under packing](../../data/collators.md#document-isolation-under-packing)): a family whose rows cross documents on the resolved backend, or whose live attention sinks the backend's varlen call drops, keeps the forward it already takes — the per-row one where it forwards each row alone anyway ([Row positions](#row-positions)), the padded multi-row one otherwise, with a rank-0 log line naming the reason. Packing is an optimization, not a requirement: at `per_device_train_batch_size: 1` such a family drops the padding too, so scale with `gradient_accumulation_steps`, or take a flash backend where the family has one.
- **Scorer.** The flattened call scores through the vocab-chunked head ([Chunked log-probs](../async-grpo/performance.md#chunked-log-probs)). `use_chunked_grpo_logprobs` therefore describes the per-row paths — evaluation, the run-start reference sweep and a micro-batch at `per_device_train_batch_size: 1` — which still build full logits by default.
- **One-row step.** At `per_device_train_batch_size: 1` the step is bound by the host's launches, a few thousand small kernels per row, so a single CUDA process with no accumulation, `kl_beta: 0` and a forward that draws no random number replays it from CUDA graphs (`halo/trainers/grpo/offline/row_graphs.py`). Each row pads on the right to a multiple of 128 tokens, and by default (`HALO_ROW_STEP_COMPLETION_HEAD=1`) captures per `(padded_length, completion_width)` shape (completion rounded to 256) so only the gathered completion hidden states reach `lm_head` and `selective_log_softmax` with zero host sync; `HALO_ROW_STEP_COMPLETION_HEAD=0` projects the full padded row. One forward and backward per shape the training split holds is captured at the first step, after an eager warm-up of each, and the graphs share one memory pool and accumulate into the same gradients (with `AdamWBF16` zeroing those persistent buffers in step when `HALO_ADAMW_FUSED_ZERO_GRAD=1`). Causal attention keeps every real token's score, and a mask over the completion positions leaves padding out of the loss, so the objective is the eager one. A flash backend takes a static varlen set over the padded row (`cu_seq_lens` `[0, length]`, host-int max lengths), where its attention would otherwise probe the row for packing in every layer — a host read a replay cannot make — and the load requests that backend before the trainer exists: an unpinned run the graphs can replay asks for the loader's flash pick (FA3 on Hopper) instead of the padded default's SDPA, and `HALO_ROW_STEP_FLASH=0` keeps the padded default. `min_log_prob`'s schedule reaches the graphs as a device scalar. A row no captured bucket covers — a loader that lengthens rows past the split's own — runs the eager step and logs it once, so no hidden point crashes or replays another row's graph. A run outside those conditions keeps the eager step with a rank-0 line naming why, and `HALO_ROW_STEP_GRAPHS=0` keeps it everywhere.
- **Packed multi-row step.** Under the same single-CUDA-process, `gradient_accumulation_steps: 1`, `kl_beta: 0`, RNG-free conditions, a packed multi-row run replays from CUDA graphs (`halo/trainers/grpo/offline/packed_graphs.py`, `HALO_PACKED_STEP_GRAPHS=0` keeps the eager packed step). Micro-batch layouts simulated from the split's `MultiGroupSampler` round total packed tokens up to 512 (with room for one trailing padding segment) and pack real completion tokens flat into a 256-rounded completion buffer rather than padding every row to the batch's widest completion. Host batches stage into a two-slot pinned ring synced by DMA events so replay copies asynchronously from CPU with zero D2H host syncs, and capture runs under `packed_mask_without_host_read()` so SDPA and flash models alike capture with no host read. When `use_chunked_grpo_logprobs` is off, `HALO_PACKED_STEP_DIRECT_HEAD=1` (default) scores flat completions via direct `HeadProjector.project` + `selective_log_softmax` up to a 4 GiB logits cap before falling back to `chunked_head_logprobs`. Uncovered row counts or layouts fall through to the eager packed step once logged. Both one-row and packed graphs overwrite single-use untied linear weight gradients directly into their persistent buffers (`HALO_GRAPH_DIRECT_GRAD_WRITE=1`) so backward skips `AccumulateGrad` adds and replay only zeroes the remaining tied/norm gradients.
- **Checkpointing.** `gradient_checkpointing: true` recomputes every decoder layer's activations in the backward, and a micro-batch's peak often allows fewer, so the trainer resolves a plan before the first step (`halo/trainers/grpo/offline/checkpoint_plan.py`) and the one-row graphs capture under it. From the split's worst micro-batch — its `per_device_train_batch_size` longest joined rows, summed where the forward packs them and at the longest one's width where it keeps the padding, each padded to its graph bucket where the one-row step replays one — and one probe forward of up to 2,048 tokens with no layer checkpointed, it prices a token's activations and takes the least recompute whose predicted peak, 25% of headroom included, fits `DENSE_BUDGET_FRACTION` of the device past the run's static set: parameters, their gradients and two fp32 optimizer moments per parameter. A layer left plain keeps its activations rather than recomputing them, and the recompute draws no random number here, so no loss or gradient moves. Every layer checkpointed is the fallback, so a run never plans past what full checkpointing fits. One CUDA process only, with no CP, PP, TP or EPT, no `every_n_layers` in `gradient_checkpointing_kwargs` and no `gradient_checkpointing_plan: auto`; elsewhere a rank-0 line names the reason, and `HALO_OFFLINE_GC_PLAN=0` keeps the configured policy everywhere.
- **Numerics.** The objective is exact and the loss is not bitwise: varlen attention and a family's grouped GEMM accumulate in another order than the padded batch does, and the chunked head keeps its logits in fp32 where the full-logits path rounds them to the compute dtype. Both sit inside the reference benchmarks' loss bands ([Reference benchmarks](../../optimization/reference-benchmarks.md#how-a-point-is-judged)). The packed call repeats a loss across identical launches only where the run asks for determinism, as the padded forward does: `FLASH_ATTENTION_DETERMINISTIC` fixes dq's accumulation order, and without it the varlen backward's atomics scatter it, with the same spread the padded forward shows over launches. At `kl_beta > 0` a full fine-tune's KL reads the sweep's compute-dtype scores beside the packed forward's, a bf16-level offset per token with no bias.

### Row positions

DeepSeek-V4 and the towers that scale queries by position (Mistral 4, Ministral 3 and Devstral Small 2) read a token's row index in attention. DeepSeek-V4's compressors cut KV windows at fixed indices, and the llama-4 query scale steps at a position. A left-padded row would score as another row, so their padded-batch scoring — evaluation and the run-start reference sweep — takes the chunked scorer and forwards each row alone, trimmed to its real tokens. `attention_reads_row_positions` decides it: the family spec's flag, or a nonzero `llama_4_scaling_beta` in the tower's `rope_parameters`. A llama-4 query scale reads each token's `position_ids`, which a packed row restarts per row, so Mistral 4 and Ministral 3 train [packed](#training-forward) like any other family; DeepSeek-V4 cannot, and keeps the per-row forward for training at any batch size. PP's stages forward the collated batch whole, so DeepSeek-V4 under PP is refused above one row per batch.

### Memory: chunked log-probs

The full-logits path materializes `[B, T_completion, vocab]` logits, the memory peak on wide vocabularies with long completions (twice per micro-batch where the reference is scored live). `use_chunked_grpo_logprobs: true` computes the same log-probs from `last_hidden_state` with a vocab-chunked softmax. CP always takes this path, as do the [row-position families](#row-positions), and so does the [packed training forward](#training-forward), which holds no padded activations and no `[rows, tokens, vocab]` plane. Limits: [Chunked log-probs](../async-grpo/performance.md#chunked-log-probs).

### MoE balancing

`moe_balancing: aux_loss` warns and does nothing (a policy-gradient loss adds no router aux term), or raises at construction with `output_router_logits` on and a positive `router_aux_loss_coef`. `bias_update` works on a family whose bias exports ([Callbacks](../callbacks.md#balancingbiascallback)). The recipes set `none`.

### Reference model

At `kl_beta > 0` the loss adds a k3 KL to a reference policy (log-ratio capped at 5 nats).

| Policy | Reference scoring |
|---|---|
| Full fine-tuning | One sweep of the run-start policy over the train and evaluation splits before the first update; no second resident model. Same lifecycle under CP |
| Full fine-tuning with a frozen `ref_model` (outside CP) | That model is swept once and released |
| PEFT (outside CP) | Live at every step with the adapters disabled; no sweep, no sidecar |
| Native expert-only LoRA | Live at every step against a required frozen base `ref_model`, which the script loads from `model_name_or_path` (never the resume checkpoint) with the policy's revision, attention and sinks settings |

A supplied reference is moved to the policy's device and frozen in eval mode. A run without KL rejects an unused `ref_model`.

#### The sweep

- It needs finite, unsharded `datasets.Dataset` splits. A pre-sharded dataset or a supplied `ref_per_token_logps` column is refused by the script before the model loads and by the trainer at construction. With KL off, PEFT or expert LoRA, neither restriction applies and unused reference columns are dropped.
- It finishes before step 1 and does not rerun on resume.
- Global rank 0 writes the scores on shared storage, each node's local rank 0 on node-local storage; every rank memory-maps the merged file. A write, merge or mapping failure on any rank raises on every rank.
- DPO and KTO share this persistence and resume lifecycle ([Checkpoints](../../reference/checkpoints.md#what-gets-saved)).

#### Resume

Every checkpoint carries the raw completion-token scores in `reference_logps.pt`, which a resume restores as the original anchor (the `min_log_prob` clamp is applied live).

- Token digests, row counts, reference settings and scoring precision must match: fp32 on the chunked and CP paths, the compute dtype on the full-logits path. A bf16 or fp16 resume off CP that toggles `use_chunked_grpo_logprobs` is refused with the regeneration steps.
- Non-finite scores or rank-divergent reference values raise.
- From Python, pass the resolved `resume_checkpoint` at trainer construction and the same path to `train()`.

A KL checkpoint without its sidecar cannot resume, since rescoring would anchor to the trained weights. The refusal gives the recovery flags. Either:

- copy `reference_logps.pt` from a complete checkpoint, or
- run one step of the same tokenized splits and configuration from the exact original model and revision into a scratch output, and copy its `checkpoint-1/reference_logps.pt` over (to each node, with node-local storage). Supplied scores and pre-sharded KL datasets are refused here too.

#### Scratch cache

The mapped files live under `_reference_cache/<launch>/` in `output_dir` for the whole run (a resume maps a hard link or copy of the sidecar). Hub uploads, export copies and the fresh-output-dir check skip it.

- Each new cache removes only the other launches' scratch whose `_reference_cache/<launch>.lock` it can take: a finished run's goes, a still-running job's stays. A mount without locks removes nothing.
- Host-local locks (NFS `nolock`, Lustre `localflock`, most FUSE mounts) cannot see a job on another host; give that job its own `output_dir`.

#### Evaluating new rows

`evaluate(new_tokenized_dataset)` reuses the original scores for token-identical rows and keeps new rows' scores for the run. Unseen rows need the exact original frozen policy:

- outside CP, pass the run-start weights as `original_reference_model`, fully frozen and in eval mode;
- under CP, declare evaluation splits before training.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
    examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml --expert_parallel_size=8
```

`halo launch grpo/offline <config> --nproc 8` builds the same line. From Python, load the model through `load_distributed_model` and pass the same `ParallelismConfig` to the trainer.

## Testing a setup

Run `max_steps: 10` with `save_strategy: "no"` on a slice of the data first. A bad `loss_type`, `advantage_method` or `policy_gradient_formulation` fails when the config is parsed.

- CPU: `pytest tests/cpu/grpo -m cpu`.
- GPU, under `tests/gpu/`: `trainers/grpo/test_offline_grpo*.py`, `parallelism/{cp,combined}/test_*cp_grpo_scoring.py` (CP1 vs CP2/CP4), `trainers/lora/test_lora_offline_grpo*.py`; under pipeline parallelism `parallelism/pp/test_pp_offline_grpo*.py` and, for save, exact resume and export, `parallelism/pp/test_pp_trainer_checkpoints.py --trainer offline_grpo` / `offline_grpo_kl`.

## What to watch

Per-sample diagnostics, split by advantage sign, once per log step:

- `{positive,negative}/{logps,pg_objective,kl,ref_logps}_{mean,std,min,max,range}`, plus the pre-clamp `negative/*_unclamped_*`. `kl` and `ref_logps` exist only at `kl_beta > 0`.
- `min_log_prob_restriction`: the live clamp floor.
- Evaluation prefixes every key with `eval_`.

Read `positive/logps_mean` (stable or rising), `negative/logps_mean` (falling) and `positive/pg_objective_mean`.

| Symptom | Cause | Fix |
|---|---|---|
| Loss NaN or exploding | Low-probability tokens on negative-advantage rows | Raise `min_log_prob` toward 0, or lower `max_grad_norm` below its `1.0` default |
| `positive/pg_objective_mean` falls through training | Distribution shift from the offline data | Add `kl_beta: 0.05`, lower the learning rate |
| `Batch-count equalization left 0 full batches` | The split is too small for this world size | Lower `per_device_train_batch_size`, shrink the world |
| OOM | Full-vocab logits over long completions, on a one-row micro-batch, evaluation or the reference sweep | `use_chunked_grpo_logprobs: true`, lower the batch or `max_completion_length`, or raise EP size |

## Related pages

[Online GRPO (RLVR)](online.md) · [Async GRPO with Environments](../async-grpo/README.md) · [Pipeline Parallelism](../../parallelism/pipeline-parallelism.md) · [Trainer Architecture](../../reference/trainer-architecture.md)
