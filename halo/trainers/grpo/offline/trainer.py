# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline GRPO over stored completions and rewards. Full fine-tuning scores raw run-start reference log-probs once and
checkpoints them; CP owns token shards of the same rows, and every micro-batch divides by its share of the optimizer
step's denominator."""

import logging
from collections.abc import Callable
from typing import Any, Union

import datasets
import torch
import torch.nn.functional as F
from peft import PeftConfig
from torch import nn
from torch.utils.data import Dataset, IterableDataset
from transformers import (
    BaseImageProcessor,
    EvalPrediction,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
)
from trl.trainer.utils import disable_dropout_in_model, selective_log_softmax

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.callbacks.variable_scheduler import VariableSchedulerCallback
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds, cp_sum_rows
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.fused_decoder import apply_fused_decoder, fused_decoder_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, loss_token_counts_per_row
from halo.kernels.lowp.full_fp8_linear import fp8_weight_cache_disabled
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    DENSE_BUDGET_FRACTION,
    apply_checkpointing_policy,
    checkpointed_layer_count,
    plan_layers,
)
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe.balancing import iter_balancing_routers
from halo.models.segment_markers import segment_markers_for
from halo.runtime.collectives import all_gather_cat, barrier
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns, uses_evaluation
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.objective.advantages import GROUP_ADVANTAGE_METHODS
from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    PG_FORMULATIONS,
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
    resolve_loss_divisor,
)
from halo.trainers.grpo.offline.checkpoint_plan import (
    OPTIMIZER_STATE_BYTES_PER_PARAMETER,
    PROBE_TOKEN_CAP,
    checkpoint_plan_refusal,
    resolve_offline_policy,
    worst_microbatch_tokens,
)
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from halo.trainers.grpo.offline.group_sampler import GroupedLoaderMixin
from halo.trainers.grpo.offline.offline_rules import (
    forwards_rows_alone,
    reject_encoder_decoder,
    reject_offline_cp_options,
    reject_offline_pp_options,
    reject_unsupported_reference_input,
    require_tokenizer,
    resolve_pp_max_length,
)
from halo.trainers.grpo.offline.packed_graphs import (
    PACKED_DIRECT_HEAD_MAX_BYTES,
    PackedStepGraphs,
    PackedStepInputs,
    packed_buckets,
    packed_step_direct_head_enabled,
    resolve_packed_step_graphs,
    split_micro_batch_layouts,
)
from halo.trainers.grpo.offline.packed_rows import resolve_packed_train_rows
from halo.trainers.grpo.offline.pipeline_loss import OfflineGRPOPipelineMixin
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin
from halo.trainers.grpo.offline.row_graphs import (
    ROW_LENGTH_BUCKET,
    RowStepGraphMixin,
    RowStepGraphs,
    RowStepInputs,
    dataset_row_lengths,
    dataset_row_shapes,
    resolve_row_step_graphs,
    row_step_completion_head_enabled,
)
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


def _record_sign_totals(
    metrics: WorldMetrics,
    sign_metric_keys: dict[str, tuple[str, ...]],
    keys: tuple[str, ...],
    totals: torch.Tensor,
    advantages: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> None:
    counts = totals[0].clamp(min=1)
    positive = advantages.detach() >= 0
    signs = (
        {"positive": positive, "negative": ~positive}
        if rows is None
        else {"positive": rows & positive, "negative": rows & ~positive}
    )
    per_key = totals[1:] / counts
    for sign, sign_mask in signs.items():
        recorded = [index for index, key in enumerate(keys) if sign in sign_metric_keys[key]]
        if recorded:
            values = per_key if len(recorded) == len(keys) else per_key[recorded]
            metrics.moments_many([f"{sign}/{keys[index]}" for index in recorded], values, sign_mask)


class OfflineGRPOTrainer(
    LogprobScoringMixin,
    OfflineGRPOPipelineMixin,
    GroupedLoaderMixin,
    OfflineGRPOReferenceMixin,
    DistributedTrainerMixin,
    RowStepGraphMixin,
    Trainer,
):
    """Full fine-tuning freezes run-start per-token reference scores in each checkpoint; PEFT scores its base with
    adapters disabled; native expert LoRA uses an explicit frozen base model."""

    _tag_names = ["trl", "offline-grpo"]

    # Single-forward objective whose denominators come from batch metadata alone; the KL reference
    # is scored by the shared reference sweep before training.
    PP_REFUSAL = None
    SUPPORTS_CP = True
    POLICY_GRADIENT_LOSS = True
    # Each micro-batch divides by its share of the step's denominator, so the parent's grad-accum division stands.
    LOSS_IS_OWN_MEAN = True

    # Buffered per-sample key → logged sign prefixes (unclamped: negative side only, where it binds).
    _SIGN_METRIC_KEYS = {
        "logps": ("positive", "negative"),
        "pg_objective": ("positive", "negative"),
        "logps_unclamped": ("negative",),
        "kl": ("positive", "negative"),
        "ref_logps": ("positive", "negative"),
        "ref_logps_unclamped": ("negative",),
    }
    _planned_checkpointing: int | None = None

    def __init__(
        self,
        model: PreTrainedModel | nn.Module = None,
        args: OfflineGRPOConfig = None,
        train_dataset: Union[Dataset, IterableDataset, "datasets.Dataset"] | None = None,
        eval_dataset: Union[Dataset, dict[str, Dataset], "datasets.Dataset"] | None = None,
        processing_class: PreTrainedTokenizerBase
        | BaseImageProcessor
        | FeatureExtractionMixin
        | ProcessorMixin
        | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_loss_func: Callable | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: PeftConfig | None = None,
        ref_model: PreTrainedModel | nn.Module | None = None,
        parallelism_config: "ParallelismConfig" = None,
        save_sharded_ep: bool = False,
        **kwargs,
    ):
        resume_context_given = "resume_checkpoint" in kwargs
        self._init_reference_logps(
            resume_checkpoint=kwargs.pop("resume_checkpoint", None), resume_context_given=resume_context_given
        )
        reject_offline_cp_options(
            parallelism_config, ref_model, self._reference_mode(model, parallelism_config, peft_config)
        )
        self._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

        self._configure_objective(args, require_tokenizer(processing_class))
        self._precompute_reference = self.sweeps_run_start_reference(
            model, self.beta, parallelism_config, peft=peft_config is not None
        )
        reject_unsupported_reference_input(
            train_dataset,
            eval_dataset,
            active=self._precompute_reference,
            presharded=kwargs.get("dataset_presharded", False),
        )
        # Read by LogprobScoringMixin: CP always scores through the chunked sweep, PP refuses it.
        self._use_chunked_grpo_logprobs = args.use_chunked_grpo_logprobs or (
            parallelism_config is not None and parallelism_config.is_cp_mode
        )
        # Stored completions carry no sampling distribution to match, so log-probs are plain
        # (the full-logits path's implicit temperature); the chunked kernel divides by this.
        self.temperature = 1.0

        reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics)
        args.max_length = resolve_pp_max_length(args, parallelism_config)
        model = resolve_trainer_model(model, args, parallelism_config=parallelism_config)
        reject_encoder_decoder(model)
        self._use_chunked_grpo_logprobs |= forwards_rows_alone(
            args, parallelism_config, getattr(model, "config", None)
        )
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=args.disable_dropout
        )
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            model=model,
        )
        model = dist_kwargs.pop("model")
        data_collator = (
            OfflineGRPOCPDataCollatorWithPadding(pad_token_id=self.padding_value, cp_size=parallelism_config.cp_size)
            if parallelism_config.is_cp_mode
            else OfflineGRPODataCollatorWithPadding(pad_token_id=self.padding_value)
        )
        keep_all_dataset_columns(
            args,
            "OfflineGRPODataCollatorWithPadding requires remove_unused_columns=False (it reads "
            "prompt/completion/reward columns the Trainer would otherwise strip); forcing it off. "
            "Set it explicitly in your OfflineGRPOConfig.",
        )
        train_dataset, eval_dataset = tokenize_offline_splits(
            train_dataset,
            eval_dataset,
            args,
            processing_class,
            getattr(model, "config", None),
            getattr(model, "generation_config", None),
        )

        self.ref_model = self._kl_reference(model, ref_model, self.beta, self.parallelism_config, peft_config)
        if self.ref_model is not None and args.disable_dropout:
            disable_dropout_in_model(self.ref_model)
        callbacks = self._with_min_log_prob_scheduler(args, model, callbacks)

        super().__init__(
            model,
            args,
            data_collator,
            train_dataset,
            eval_dataset,
            processing_class,
            model_init,
            compute_loss_func,
            compute_metrics,
            callbacks,
            optimizers,
            optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics,
            **dist_kwargs,
        )
        self._finish_offline_init(train_dataset, eval_dataset)

    def _configure_objective(self, args: OfflineGRPOConfig, tokenizer) -> None:
        """The loss-type and PG dispatches branch on these strings, so they are refused here rather than at the first
        microbatch."""
        self.padding_value = tokenizer.pad_token_id
        self.max_completion_length = args.max_completion_length
        self.min_log_prob = args.min_log_prob
        self.loss_type = args.loss_type
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type: {self.loss_type!r}. Supported types: {list(LOSS_TYPES)}")
        if args.advantage_method not in GROUP_ADVANTAGE_METHODS:
            raise ValueError(
                f"Unknown advantage_method: {args.advantage_method!r}. Supported: {list(GROUP_ADVANTAGE_METHODS)}"
            )
        if args.policy_gradient_formulation not in PG_FORMULATIONS:
            raise ValueError(
                f"Unknown policy_gradient_formulation: {args.policy_gradient_formulation!r}. "
                f"Supported: {list(PG_FORMULATIONS)}"
            )
        if self.loss_type == "dr_grpo" and not is_bounded_length(self.max_completion_length):
            raise ValueError(
                f"loss_type='dr_grpo' normalizes by max_completion_length, so it must be set to a "
                f"positive value (got {self.max_completion_length!r}); it is the loss constant, not a "
                f"generation budget. A zero or negative constant divides the loss by zero or flips its sign."
            )
        self.beta = args.kl_beta
        if is_global_main_process():
            logger.info(f"Using loss type: {self.loss_type}")
            logger.info(f"Using PG formulation: {args.policy_gradient_formulation}")

    @staticmethod
    def _with_min_log_prob_scheduler(args: OfflineGRPOConfig, model, callbacks):
        """Adds the ``min_log_prob`` ramp when ``initial_min_log_prob`` schedules one, which seeds the floor on
        ``model``."""
        if args.initial_min_log_prob is not None and args.min_log_prob is not None:
            model.min_log_prob = args.initial_min_log_prob
            if is_global_main_process():
                logger.info(f"Initialized model.min_log_prob = {args.initial_min_log_prob} for scheduling")

            min_log_prob_scheduler = VariableSchedulerCallback(
                attribute_name="min_log_prob", initial_value=args.initial_min_log_prob, final_value=args.min_log_prob
            )

            if callbacks is None:
                callbacks = []
            callbacks.append(min_log_prob_scheduler)
            if is_global_main_process():
                logger.info(f"Added min_log_prob scheduler: {args.initial_min_log_prob} → {args.min_log_prob}")
        elif args.initial_min_log_prob is None and args.min_log_prob is not None:
            if is_global_main_process():
                logger.info(f"Using constant min_log_prob = {args.min_log_prob} (no scheduling)")
        elif is_global_main_process():
            logger.info("No min_log_prob clipping enabled")
        return callbacks

    def _finish_offline_init(self, train_dataset, eval_dataset) -> None:
        """Post-``Trainer`` setup, ending in the run-start reference sweep."""
        self.model.add_model_tags(self._tag_names)
        if self.ref_model is not None:
            place_and_freeze(self.ref_model, self.model)
            if not self._precompute_reference:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        self._cache_group_ids(train_dataset, eval_dataset)
        self._configure_distributed_modes()
        if (
            fused_decoder_enabled()
            and torch.cuda.is_available()
            and not self.parallelism_config.is_tp_mode
            and not self.parallelism_config.is_pp_mode
            and not self.parallelism_config.is_cp_mode
        ):
            apply_fused_decoder(self.accelerator.unwrap_model(self.model))
        self._configure_packed_train_rows()
        self._configure_row_step_graphs(train_dataset)
        self._configure_packed_step_graphs(train_dataset)
        self._reject_unreproducible_chunked_head()
        self._verify_full_logits_fit(self._loss_logits_width())
        if self._packs_microbatches:
            self._warm_packed_train_rows()
        self._plan_offline_checkpointing(train_dataset)
        if self._precompute_reference:
            self.train_dataset = self._precompute_reference_logps(self.train_dataset, "training")
            if self.eval_dataset is not None:
                self.eval_dataset = self._precompute_reference_logps(self.eval_dataset, "evaluation")
            if self.ref_model is not None:
                self.ref_model.to("cpu")
                self.ref_model = None

    def _loss_logits_width(self) -> LogitsWidth | None:
        """One logit past the completion is kept for the next-token shift. ``None`` under PP, where the last stage's
        plane is the pipeline's; with max_completion_length unset; and when nothing builds one: a packed train forward
        with no evaluation and no run-start reference sweep."""
        if self._pp_runner is not None or not is_bounded_length(self.max_completion_length):
            return None
        if self._packs_microbatches and not self._precompute_reference and not uses_evaluation(self.args):
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _configure_packed_train_rows(self) -> None:
        """Flatten every multi-row training micro-batch into one packed varlen call, after refusing the families and
        backends whose rows it cannot keep apart."""
        if not resolve_packed_train_rows(
            self.args, self.parallelism_config, self.accelerator.unwrap_model(self.model)
        ):
            return
        self._packs_microbatches = True
        if is_global_main_process():
            logger.info(
                f"Packed training micro-batches: each rank's {self.args.per_device_train_batch_size}-row batch "
                f"reaches the backbone as one varlen call."
            )

    def _configure_row_step_graphs(self, train_dataset) -> None:
        """Replay each one-row training step from a CUDA graph captured at the first step, when the step can be."""
        if self.args.per_device_train_batch_size != 1:
            return
        refusal = resolve_row_step_graphs(self.args, self.model, self.beta, self._packs_microbatches)
        if refusal is None and not isinstance(train_dataset, datasets.Dataset):
            refusal = "the training split is not a map-style datasets.Dataset"
        if refusal is not None:
            if is_global_main_process():
                logger.info(f"Keeping the eager one-row training step: {refusal}")
            return
        unwrapped = self.accelerator.unwrap_model(self.model)
        row_shapes = None
        if row_step_completion_head_enabled():
            try:
                self._resolve_output_embedding(unwrapped)
            except ValueError:
                row_shapes = None
            else:
                if hidden_state_backbone(unwrapped) is not None:
                    row_shapes = dataset_row_shapes(train_dataset)
        self._captured_step_graphs = RowStepGraphs(
            dataset_row_lengths(train_dataset),
            self.padding_value,
            self._live_min_log_prob is not None,
            flash=is_flash_attn_implementation(effective_attn_implementation(unwrapped.config)),
            row_shapes=row_shapes,
        )
        self._captured_step = self._row_step

    def _configure_packed_step_graphs(self, train_dataset) -> None:
        """Replay each packed multi-row training step from a CUDA graph captured at the first step, when possible."""
        if not self._packs_microbatches:
            return
        refusal = resolve_packed_step_graphs(self.args, self.model, self.beta, self._packs_microbatches)
        if refusal is None and not isinstance(train_dataset, datasets.Dataset):
            refusal = "the training split is not a map-style datasets.Dataset"
        if refusal is not None:
            if is_global_main_process():
                logger.info(f"Keeping the eager packed training step: {refusal}")
            return
        model = self.accelerator.unwrap_model(self.model)
        layouts = split_micro_batch_layouts(
            self.args, self._cached_train_group_ids, train_dataset, self.args.per_device_train_batch_size
        )
        if not layouts:
            if is_global_main_process():
                logger.info(
                    "Keeping the eager packed training step: the training split holds no full training micro-batch"
                )
            return
        self._captured_step_graphs = PackedStepGraphs(
            packed_buckets(layouts),
            self.padding_value,
            self.args.per_device_train_batch_size,
            self._live_min_log_prob is not None,
            segment_index=segment_markers_for(model.config).seq_idx,
            loss_type=self.loss_type,
        )
        self._captured_step = self._packed_step

    def _plan_offline_checkpointing(self, train_dataset) -> None:
        """Leave only the decoder layers the device cannot afford plain, from the split's worst micro-batch: the
        one-row graphs capture at the first step under the policy chosen here, so it is decided before that capture
        rather than from a step's reading."""
        refusal = checkpoint_plan_refusal(
            self.args,
            self.model,
            self.parallelism_config,
            world_size=get_global_world_size(),
            cuda_available=torch.cuda.is_available(),
        )
        if refusal is None and any(
            isinstance(callback, GradientCheckpointingPlanCallback) for callback in self.callback_handler.callbacks
        ):
            refusal = "gradient_checkpointing_plan: auto reads a step of its own, which a plan of none leaves empty"
        if refusal is None and not isinstance(train_dataset, datasets.Dataset):
            refusal = "the training split is not a map-style datasets.Dataset, so it holds no row lengths"
        row_lengths = dataset_row_lengths(train_dataset) if refusal is None else []
        if refusal is None and not row_lengths:
            refusal = "the training split holds no row to price"
        if refusal is not None:
            if is_global_main_process():
                logger.info(f"Keeping the configured checkpointing: {refusal}")
            return
        layers = plan_layers(self.model)
        batch_size = self.args.per_device_train_batch_size
        worst_tokens = worst_microbatch_tokens(
            row_lengths,
            batch_size,
            ROW_LENGTH_BUCKET if self._row_step_graphs is not None else None,
            padded=not self._packs_microbatches,
        )
        if isinstance(self._captured_step_graphs, PackedStepGraphs):
            worst_tokens = max(worst_tokens, max(bucket.tokens for bucket in self._captured_step_graphs.buckets))
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        static_bytes = torch.cuda.memory_allocated() + sum(
            parameter.numel() * (parameter.element_size() + OPTIMIZER_STATE_BYTES_PER_PARAMETER)
            for parameter in trainable
        )
        bytes_per_token = self._plan_activation_bytes_per_token(layers, worst_tokens, batch_size)
        if bytes_per_token is None:
            if is_global_main_process():
                logger.info(
                    "Keeping every checkpointed layer: the probe's uncheckpointed micro-batch does not fit this device"
                )
            return
        # The device holds what sits outside the allocator too (the CUDA context, NCCL and DeepEP buffers).
        free, total = torch.cuda.mem_get_info()
        budget_bytes = int(total * DENSE_BUDGET_FRACTION) - ((total - free) - torch.cuda.memory_reserved())
        every_n, predicted = resolve_offline_policy(
            len(layers), worst_tokens, bytes_per_token, static_bytes, budget_bytes
        )
        # Trainer.train enables checkpointing on every layer at its start, so the policy lands at the first step.
        self._planned_checkpointing = every_n
        if is_global_main_process():
            gib = 2**30
            checkpointed = checkpointed_layer_count(len(layers), every_n)
            logger.info(
                f"Offline checkpointing plan: worst micro-batch {worst_tokens} tokens at {bytes_per_token} B/token of "
                f"activations, static {static_bytes / gib:.2f} GiB against a {budget_bytes / gib:.2f} GiB budget, "
                f"predicted peak {predicted / gib:.2f} GiB: gradient_checkpointing every_n_layers={every_n} "
                f"(0 = off), {checkpointed} of {len(layers)} layers checkpointed from the first step."
            )

    def _plan_activation_bytes_per_token(self, layers, worst_tokens: int, batch_size: int) -> int | None:
        """Bytes one token's activations hold with no layer checkpointed, from one forward of ``worst_tokens`` tokens
        shaped like a training micro-batch. The backward keeps every one of them, so the allocator's delta after the
        forward is the set a plain layer saves. The graph is dropped without a backward. ``None`` when that forward does
        not fit, since the run must not outgrow the fully checkpointed one it replaces."""
        model = self.model
        device = self.accelerator.device
        rows = batch_size
        width = max(-(-min(worst_tokens, PROBE_TOKEN_CAP) // rows), 2)
        input_ids = torch.full((rows, width), self.padding_value, dtype=torch.long, device=device)
        configured = [layer.gradient_checkpointing for layer in layers]
        apply_checkpointing_policy(model, CHECKPOINTING_OFF)
        was_training = model.training
        model.train()
        held = None
        logps = None
        try:
            with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, device), fp8_weight_cache_disabled(model):
                before = torch.cuda.memory_allocated()
                logps = self._get_per_token_logps(model, input_ids, torch.ones_like(input_ids), width - 1)
                held = torch.cuda.memory_allocated() - before
        except torch.cuda.OutOfMemoryError:
            held = None
        finally:
            del logps
            model.train(was_training)
            model.zero_grad(set_to_none=True)
            for layer, checkpointed in zip(layers, configured, strict=True):
                layer.gradient_checkpointing = checkpointed
            if held is None:
                torch.cuda.empty_cache()
        return None if held is None else -(-held // (rows * width))

    def _completion_only_row_logps(self, model, inputs: RowStepInputs) -> torch.Tensor:
        """Score only ``inputs.completion_indices`` through the output embedding and ``selective_log_softmax``,
        leaving prompt and right-pad tokens out of the vocabulary projection with zero host sync."""
        unwrapped = self.accelerator.unwrap_model(model)
        backbone = hidden_state_backbone(unwrapped)
        hidden = backbone(
            input_ids=inputs.input_ids,
            attention_mask=None,
            use_cache=False,
            **inputs.varlen_kwargs,
        ).last_hidden_state
        comp_hidden = hidden[0].index_select(0, inputs.completion_indices).unsqueeze(0)
        head = self._head_projector(unwrapped)
        logits = head.project(*head.head_inputs(comp_hidden))
        return selective_log_softmax(logits, inputs.completion_targets)

    def _row_step(self, model, inputs: RowStepInputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The graphed step's forward and backward over a right-padded row: causal attention keeps every real token's
        score, and the mask leaves the prompt and padding out of the loss."""
        with (
            self.compute_loss_context_manager(),
            peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device),
        ):
            if inputs.completion_indices is not None:
                logps = self._completion_only_row_logps(model, inputs)
            else:
                logps = self._get_per_token_logps(
                    model, inputs.input_ids, None, inputs.input_ids.size(1) - 1, varlen_kwargs=inputs.varlen_kwargs
                )
            loss, sample_values = self._policy_loss(
                logps,
                inputs.loss_mask,
                inputs.advantages,
                inputs.group_sizes,
                None,
                inputs.normalizer,
                inputs.min_log_prob,
            )
        self.accelerator.backward(loss)
        return loss.detach(), {key: value.detach() for key, value in sample_values.items()}

    def _flat_policy_loss(
        self,
        logps: torch.Tensor,
        token_advantages: torch.Tensor,
        token_weights: torch.Tensor,
        normalizer: torch.Tensor,
        min_log_prob: float | torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Offline policy loss over flat packed completion tokens ``[comp_tokens]`` with precomputed per-token
        weights."""
        logps_2d = logps.unsqueeze(1)
        per_token_loss, sample_values = self._token_objective(logps_2d, token_advantages, None, min_log_prob)
        numerator = (per_token_loss.squeeze(1) * token_weights).sum(dtype=torch.float32)
        loss = numerator / resolve_loss_divisor(normalizer)
        return loss, {key: value.squeeze(1) for key, value in sample_values.items()}

    def _packed_step(self, model, inputs: PackedStepInputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The graphed step's forward and backward over a static flat-packed layout: one varlen call over every row's
        real tokens, scoring only packed completion tokens in the output head."""
        direct_head = packed_step_direct_head_enabled() and not self._use_chunked_grpo_logprobs
        with (
            self.compute_loss_context_manager(),
            peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device),
        ):
            logps = self._packed_graph_flat_logps(
                model,
                inputs.rows,
                inputs.targets,
                direct_head=direct_head,
                direct_head_max_bytes=PACKED_DIRECT_HEAD_MAX_BYTES,
            )
            loss, sample_values = self._flat_policy_loss(
                logps,
                inputs.token_advantages,
                inputs.token_weights,
                inputs.normalizer,
                inputs.min_log_prob,
            )
        self.accelerator.backward(loss)
        return loss.detach(), {key: value.detach() for key, value in sample_values.items()}

    def _warm_packed_train_rows(self) -> None:
        """COLLECTIVE. A two-row packed forward and backward through this trainer's own scorer, so the varlen attention
        and the chunked head's tiles load here and not between a MoE dispatch and its combine in the first step. The
        gradients it leaves are dropped, and the expert loads it counted reset."""
        if not torch.cuda.is_available():
            return
        keep = 4
        ids = torch.full((2, 2 * keep), self.padding_value, dtype=torch.long, device=self.accelerator.device)
        was_training = self.model.training
        self.model.train()
        try:
            with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
                logps = self._get_per_token_logps(self.model, ids, torch.ones_like(ids), keep)
                logps.sum().backward()
            self._finish_fsdp2_backward(self.model)
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)
            for router in iter_balancing_routers(self.model):
                router.expert_load_counter = None
            barrier()

    def _get_num_items_in_batch(self, batch_samples: list, device: torch.device) -> torch.Tensor | None:
        """COLLECTIVE over the ranks the step averages gradients across. Each micro-batch's share of the loss
        denominator: the raw normalizer over every row of the optimizer step, divided by the ranks and micro-batches
        whose losses the step averages, so a row's weight does not depend on how the rows split. ``None`` under PP,
        whose runner divides by :meth:`_pp_step_normalizer`."""
        if self._pp_runner is not None or not batch_samples:
            return None
        step_normalizer = offline_loss_normalizer(
            torch.cat([self._row_loss_token_counts(batch).to(device) for batch in batch_samples]),
            torch.cat([batch["group_size"].to(device) for batch in batch_samples]),
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
        )
        return self._replica_mean_across_ranks(step_normalizer) / len(batch_samples)

    def _row_loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each row's supervised-token count, as the loss counts it: from the full-row labels every CP rank holds."""
        if self.parallelism_config.is_cp_mode:
            return loss_token_counts_per_row(batch["labels"]).float()
        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Refuses a micro-batch the train loop hands no step share, which would normalize over its own rows alone."""
        if num_items_in_batch is None and self._pp_runner is None:
            raise RuntimeError(
                "OfflineGRPOTrainer received a training micro-batch without its share of the optimizer step's loss "
                "denominator. Trainer.get_batch_samples computes it through the _get_num_items_in_batch override; "
                "a transformers release that renames or bypasses that hook needs the override moved with it."
            )
        if self._planned_checkpointing is not None:
            apply_checkpointing_policy(self.accelerator.unwrap_model(model), self._planned_checkpointing)
            self._planned_checkpointing = None
        return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OfflineGRPOTrainer does not support returning outputs")

        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            return self._compute_loss_inner(model, inputs, num_items_in_batch)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        """``normalizer`` is the train loop's share of the step's denominator; evaluation batches normalize alone."""
        if self.parallelism_config.is_cp_mode:
            return self._compute_cp_loss_inner(model, inputs, normalizer)
        input_ids, attention_mask, logits_to_keep = self._joined_rows(inputs)
        completion_mask = inputs["completion_attention_mask"]
        advantages = inputs["advantage"]  # [B], pre-computed at tokenization (no gather needed)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(reference, input_ids, attention_mask, logits_to_keep)
        loss, sample_values = self._policy_loss(
            logps, completion_mask, advantages, inputs["group_size"], ref_logps, normalizer, self._live_min_log_prob
        )
        self._record_sign_metrics(sample_values, advantages, completion_mask)
        return loss

    def _policy_loss(self, logps, completion_mask, advantages, group_sizes, ref_logps, normalizer, min_log_prob):
        per_token_loss, sample_values = self._token_objective(logps, advantages, ref_logps, min_log_prob)
        loss = offline_loss(
            per_token_loss,
            completion_mask,
            group_sizes,
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )
        return loss, sample_values

    def _compute_cp_loss_inner(self, model, inputs, normalizer=None):
        """Reduce only each logical row's token sums. The scorer shifts the target at every shard boundary; reference
        values are stored at the target-token positions in that same full-row grid."""
        ids, attention_mask, labels = inputs["input_ids"], inputs["attention_mask"], inputs["labels"]
        local_logps, local_labels = self._cp_chunked_logps(model, ids, attention_mask, labels)
        advantages = inputs["advantage"]

        ref_logps = None
        if self.beta != 0.0:
            if REF_PER_TOKEN_LOGPS_COLUMN not in inputs:
                raise RuntimeError(
                    "CP offline GRPO with kl_beta > 0 needs the run-start raw reference log-probs "
                    "on every row; a fresh run must sweep them before training."
                )
            full_reference = inputs[REF_PER_TOKEN_LOGPS_COLUMN]
            if full_reference.shape != labels.shape:
                raise ValueError("CP reference log-probs must align with the full-row target grid")
            start, _ = cp_chunk_bounds(ids.size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
            ref_logps = full_reference[:, start + 1 : start + 1 + local_logps.size(1)]

        per_token_loss, sample_values = self._token_objective(
            local_logps, advantages, ref_logps, self._live_min_log_prob
        )
        supervised = local_labels != LABEL_IGNORE_INDEX
        loss = offline_loss(
            per_token_loss,
            supervised,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            row_token_counts=loss_token_counts_per_row(labels),
            cp_config=self.cp_config,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, supervised)
        return loss

    @staticmethod
    def _joined_rows(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Each left-padded prompt joined to its right-padded completion in one causal row, and the width the scorer
        keeps."""
        completion_ids = batch["completion_input_ids"]
        input_ids = torch.cat([batch["prompt_input_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        return input_ids, attention_mask, completion_ids.size(1)

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, varlen_kwargs=None):
        """A train-mode micro-batch of several rows scores through the packed chunked sweep; every other call keeps the
        configured scorer, since evaluation, the run-start reference sweep and a one-row micro-batch would pay the
        flattened row's document markers for nothing. ``varlen_kwargs`` is a flash backend's varlen set for that one
        row, in place of a derivation from ``position_ids`` in every attention layer."""
        if self._packs_microbatches and self.model.training:
            selected_logps, _ = self._chunked_completion_logps(model, input_ids, attention_mask, logits_to_keep)
            return selected_logps
        if self._scores_full_logits:
            # +1 because the last logit (next-token pred) is excluded below.
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=logits_to_keep + 1,
                **(varlen_kwargs or {}),
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V)

            input_ids = input_ids[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            selected_logps = selective_log_softmax(logits, input_ids)
        else:
            selected_logps, _ = self._chunked_completion_logps(model, input_ids, attention_mask, logits_to_keep)
        return selected_logps

    @property
    def _scores_full_logits(self) -> bool:
        """TRL's ``selective_log_softmax`` keeps the logits' compute dtype; the chunked kernel (always on under CP) and
        the pipeline's last-stage loss score in fp32."""
        return not self._use_chunked_grpo_logprobs and self._pp_runner is None

    @property
    def _live_min_log_prob(self) -> float | None:
        """``VariableSchedulerCallback`` writes the scheduled value onto the unwrapped ``self.model``; reading the
        wrapper ``compute_loss`` receives would pin step 0's value for the whole run."""
        return getattr(self.model, "min_log_prob", self.min_log_prob)

    def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
        return offline_token_objective(
            clamp_negative_advantage_logps(logps, advantages, min_log_prob),
            logps,
            advantages,
            policy_gradient_formulation=self.args.policy_gradient_formulation,
            beta=self.beta,
            ref_logps=None
            if ref_logps is None
            else clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob),
            ref_logps_unclamped=ref_logps,
        )

    def _record_sign_metrics(
        self,
        sample_values: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Split by advantage sign, on device since a per-microbatch ``.item()`` would be dozens of host syncs a step.
        ``rows`` selects a row-padded pipeline batch's real rows; inert rows would count as zero-valued positive
        samples."""
        # Count and every diagnostic travel in one CP sum, since each shard owns tokens of the same logical rows.
        keys = tuple(sample_values)
        per_token = torch.stack([sample_values[key].detach() for key in keys])
        totals = torch.cat(
            [
                mask.sum(dim=1, dtype=torch.float32).unsqueeze(0),
                (per_token * mask).sum(dim=-1, dtype=torch.float32),
            ]
        )
        totals = cp_sum_rows(totals, self.cp_config if self.parallelism_config.is_cp_mode else None)
        metrics = self._sign_metrics["train" if self.model.training else "eval"]
        _record_sign_totals(metrics, self._SIGN_METRIC_KEYS, keys, totals, advantages, rows)

    def _record_flat_sign_metrics(
        self,
        sample_values: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        mask: torch.Tensor,
        token_row: torch.Tensor,
    ) -> None:
        """Per-row sign metrics reduced from a flat packed completion buffer with one on-device ``index_add_``."""
        keys = tuple(sample_values)
        mask_f = mask.to(torch.float32)
        per_token = torch.stack([sample_values[key].detach().to(torch.float32) * mask_f for key in keys])
        packed = torch.cat([mask_f.unsqueeze(0), per_token], dim=0)
        totals = torch.zeros((len(keys) + 1, advantages.size(0)), dtype=torch.float32, device=packed.device)
        totals.index_add_(1, token_row, packed)
        metrics = self._sign_metrics["train" if self.model.training else "eval"]
        _record_sign_totals(metrics, self._SIGN_METRIC_KEYS, keys, totals, advantages)

    def _score_reference_batch(self, batch) -> list[torch.Tensor]:
        if self.parallelism_config.is_cp_mode:
            return self._cp_score_reference_batch(batch)
        if self._pp_runner is not None:
            return self._pp_score_reference_batch(batch)
        logps = self._get_per_token_logps(
            self.ref_model if self.ref_model is not None else self.model, *self._joined_rows(batch)
        )
        return [
            values[valid.bool()].float().cpu()
            for values, valid in zip(logps, batch["completion_attention_mask"], strict=True)
        ]

    def _cp_score_reference_batch(self, batch) -> list[torch.Tensor]:
        local_logps, _ = self._cp_chunked_logps(
            self.model, batch["input_ids"], batch["attention_mask"], batch["labels"]
        )
        start, end = cp_chunk_bounds(batch["input_ids"].size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
        local_logps = F.pad(local_logps.float(), (0, end - start - local_logps.size(1)))
        full_logps = all_gather_cat(local_logps, 1, self.cp_config.process_group, self.cp_config.cp_size)
        # Every rank holds the full labels; the shards' shifted targets tile this grid.
        full_valid = F.pad(batch["labels"][:, 1:] != LABEL_IGNORE_INDEX, (0, 1))
        return [logps[valid].cpu() for logps, valid in zip(full_logps, full_valid, strict=True)]

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: list[str] | None = None):
        if self._pp_runner is not None:
            # compute_loss and its sign metrics need the full model, so the mixin drives the schedule.
            return self._pp_prediction_step(inputs, prediction_loss_only)
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # model.training, since HF sets should_evaluate alongside should_log and clears it only after evaluate(): a
        # step that logs and evals would read "eval", drop the train sign metrics and prefix eval_* onto a train line.
        mode = "train" if self.model.training else "eval"
        # COLLECTIVE when anything was recorded. Under PP only the last stage's ranks record anything, as DP
        # replicas of the whole sample set, so they fold over the stage group (a world flush would block the other
        # stages in a collective they never enter) and the chain gets the scalars from the broadcast below.
        sign_metrics = self._sign_metrics[mode]
        metrics = sign_metrics.flush(group=self._pp_stage_group) if sign_metrics else {}

        current_min_log_prob = self._live_min_log_prob
        if current_min_log_prob is not None:
            metrics["min_log_prob_restriction"] = current_min_log_prob

        if self._pp_runner is not None:
            metrics = self._pp_broadcast_log_metrics(metrics)

        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
