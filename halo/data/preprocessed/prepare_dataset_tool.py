"""The offline preparation tool's run around the bake, behind ``scripts/before_training/prepare_dataset.py``:
arguments, input, staging and the publish to a local path, S3 or the Hub."""

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import pyarrow.parquet as pq
from accelerate import PartialState
from datasets import Dataset, DatasetDict
from filelock import FileLock, Timeout
from huggingface_hub import HfApi, upload_folder
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PreTrainedTokenizer

from halo.checkpoint.atomic import DISPLACED_SUFFIX, clear_staging_path
from halo.data.collators.collator_rules import reject_unpackable_family
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.pipeline.coordinated_map import (
    dataset_num_proc_override,
    ensure_cache_dir,
    resolve_map_num_proc,
    scratch_dataset_maps,
)
from halo.data.pipeline.native_fused_bake import try_fused_parquet_bake
from halo.data.preprocessed.fast_text_tokenizer import try_load_fast_text_tokenizer
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.render_columns import reject_missing_render_column
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from halo.data.sources.paths import (
    EVAL_SPLIT_NAMES,
    METADATA_FILE,
    data_file_builder,
    parse_dataset_destination,
    parse_dataset_source,
    parse_s3_uri,
)
from halo.data.sources.s3_client import S3Client
from halo.data.sources.sample_prefetch import arm_sample_read, start_sample_read
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.hardware import available_cpu_count
from halo.model_loading.gigatoken_text import text_tokenizer_builder
from halo.model_loading.tokenizer_added_tokens import added_tokens_kwargs
from halo.model_loading.tokenizer_setup import adopt_tokenizer_chat_template, resolve_tokenizer, set_run_chat_template

logger = logging.getLogger(__name__)

# CPUs the bake's default worker count leaves to the tool's own process and the host.
_BAKE_RESERVED_CPUS = 2

# The last tokenizer a load produced, with the inputs that determine it.
_loaded_tokenizer: tuple[tuple, PreTrainedTokenizer] | None = None

# Original AutoConfig reference: tests monkeypatching ``AutoConfig`` stay on ``AutoConfig.from_pretrained``.
_ORIG_AUTO_CONFIG = AutoConfig
_ORIG_AUTO_CONFIG_FROM_PRETRAINED = AutoConfig.from_pretrained.__func__

# Families whose ``PretrainedConfig.__init__`` never synthesizes compressed-KV or linear-attention layers when absent
# from ``config.json``; reading ``config.json`` directly skips lazy transformers config-class loading.
_PURE_ATTENTION_MODEL_TYPES = frozenset(
    {
        "deepseek_v3",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma4",
        "gemma4_text",
        "gpt_oss",
        "llama",
        "ministral3",
        "mistral",
        "mistral4",
        "mixtral",
        "qwen2",
        "qwen3",
    }
)
_HYBRID_CONFIG_KEYS = frozenset(
    {
        "auto_map",
        "compress_rates",
        "full_attention_interval",
        "hybrid_override_pattern",
        "layer_group_size",
        "layer_types",
        "linear_layer_groups",
        "linear_num_key_heads",
        "linear_num_value_heads",
    }
)


class _LocalJsonConfig:
    """Minimal attribute view over a local ``config.json`` for :func:`reject_unpackable_family`."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._text: _LocalJsonConfig | None = None
        for key, value in payload.items():
            if key == "text_config" and isinstance(value, dict):
                self._text = _LocalJsonConfig(value)
                setattr(self, key, self._text)
            else:
                setattr(self, key, value)

    def get_text_config(self) -> "_LocalJsonConfig":
        return self._text if self._text is not None else self


def _try_load_local_packing_config(model_name_or_path: str) -> _LocalJsonConfig | None:
    """Reads a local pure-attention ``config.json`` directly, or returns None to defer to ``AutoConfig``."""
    if (
        AutoConfig is not _ORIG_AUTO_CONFIG
        or getattr(AutoConfig.from_pretrained, "__func__", None) is not _ORIG_AUTO_CONFIG_FROM_PRETRAINED
    ):
        return None
    config_path = os.path.join(model_name_or_path, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        with open(config_path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    levels = [raw]
    text_raw = raw.get("text_config")
    if isinstance(text_raw, dict):
        levels.append(text_raw)
    if any(_HYBRID_CONFIG_KEYS.intersection(level) for level in levels):
        return None
    decoder_type = (text_raw if isinstance(text_raw, dict) else raw).get("model_type")
    if decoder_type not in _PURE_ATTENTION_MODEL_TYPES:
        return None
    return _LocalJsonConfig(raw)


@dataclass
class PrepareDatasetArguments:
    """The tool's own flags; the bake's are :class:`PreprocessingConfig`'s."""

    input: str = field(metadata={"help": "Input dataset: an S3 URI, a Hub ID or a local path."})
    output: str = field(metadata={"help": "Destination: an S3 URI, hf://org/name or a local path."})
    test_size: float | None = field(
        default=None, metadata={"help": "Fraction of a single-split input held out as the test split."}
    )
    private: bool = field(default=False, metadata={"help": "Make a Hub dataset private."})
    overwrite: bool = field(default=False, metadata={"help": "Replace an existing output."})
    dry_run: bool = field(default=False, metadata={"help": "Show what would be done without processing."})
    verbose: bool = field(default=False, metadata={"help": "Log at DEBUG."})
    allow_cross_document_linear_attention: bool = field(
        default=False,
        metadata={
            "help": "Bake --pack_sequences rows for a model whose linear-attention layers or other sequence mixers "
            "receive no document boundary. Training them takes the same opt-in; off, the bake is refused as training "
            "would refuse its rows."
        },
    )

    def __post_init__(self) -> None:
        # Recording the path only: the read itself starts inside the tokenizer load, which shares the clock with it.
        arm_sample_read(self.input)


def bake_num_proc() -> int:
    """``HALO_DATASET_NUM_PROC``, else every CPU but :data:`_BAKE_RESERVED_CPUS`: the tool runs alone on its host, so
    the training default's share and cap would idle most of a large one."""
    override = dataset_num_proc_override()
    return override if override is not None else max(1, available_cpu_count() - _BAKE_RESERVED_CPUS)


def apply_tokenizer_overrides(tokenizer, config: PreprocessingConfig) -> None:
    """Apply recorded pad/eos/bos/chat-template overrides, then guarantee a pad token; both load paths share it."""
    if config.pad_token:
        tokenizer.pad_token = config.pad_token
    if config.eos_token:
        tokenizer.eos_token = config.eos_token
    if config.bos_token:
        tokenizer.bos_token = config.bos_token
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def _tokenizer_cache_key(config: PreprocessingConfig, is_text_bake: bool) -> tuple:
    return (
        config.model_name_or_path,
        config.trust_remote_code,
        config.pad_token,
        config.eos_token,
        config.bos_token,
        config.chat_template,
        is_text_bake,
        config.tokenizer_backend,
    )


def _auto_tokenizer_unpatched() -> bool:
    return (
        AutoTokenizer is _ORIG_AUTO_TOKENIZER
        and getattr(AutoTokenizer.from_pretrained, "__func__", None) is _ORIG_AUTO_TOKENIZER_FROM_PRETRAINED
    )


def load_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer:
    """The tokenizer of one load and one override set, kept for the process: loading the same one twice pays for the
    file twice, and each override mutates the instance, so a different set loads its own. A text bake's native encoder
    and a local parquet input's read both start here so they overlap on separate cores."""
    global _loaded_tokenizer
    is_text_bake = config.mode == "text" and not config.is_vlm
    key = _tokenizer_cache_key(config, is_text_bake)
    if _loaded_tokenizer is None or _loaded_tokenizer[0] != key:
        logger.info(f"Loading tokenizer from {config.model_name_or_path}")
        num_proc = resolve_map_num_proc(config.num_proc)
        start_sample_read([config.text_field] if is_text_bake else None, num_proc=num_proc)
        tokenizer = None
        if is_text_bake and config.tokenizer_backend == "hf" and _auto_tokenizer_unpatched():
            tokenizer = try_load_fast_text_tokenizer(
                config.model_name_or_path,
                trust_remote_code=config.trust_remote_code,
                pad_token=config.pad_token,
                eos_token=config.eos_token,
                bos_token=config.bos_token,
                chat_template=config.chat_template,
                tokenizer_backend=config.tokenizer_backend,
                num_proc=num_proc,
                parse_threads=min(num_proc, 4),
            )
        if tokenizer is not None:
            apply_tokenizer_overrides(tokenizer, config)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                config.model_name_or_path,
                trust_remote_code=config.trust_remote_code,
                **added_tokens_kwargs(config.model_name_or_path),
            )
            apply_tokenizer_overrides(tokenizer, config)
            if is_text_bake:
                text_tokenizer_builder(tokenizer)
        _loaded_tokenizer = (key, tokenizer)

    tokenizer = _loaded_tokenizer[1]
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    logger.info(f"Pad token: {tokenizer.pad_token}")
    logger.info(f"EOS token: {tokenizer.eos_token}")

    return tokenizer


def load_vlm_processor(config: PreprocessingConfig):
    logger.info(f"Loading VLM processor from {config.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    apply_image_pixel_bounds(processor, config.min_pixels, config.max_pixels)
    tokenizer = resolve_tokenizer(processor)
    apply_tokenizer_overrides(tokenizer, config)
    adopt_tokenizer_chat_template(processor)

    logger.info(f"VLM processor type: {type(processor).__name__}")
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")

    return processor


def load_input_dataset(args: PrepareDatasetArguments) -> DatasetDict:
    """A DatasetDict with a ``train`` split, its test split cut by ``test_size`` when set."""
    logger.info(f"Loading dataset from {args.input}")

    dataset = load_dataset_from_source(args.input)

    if isinstance(dataset, Dataset):
        if args.test_size:
            logger.info(f"Creating train/test split with test_size={args.test_size}")
            dataset = split_train_test(dataset, args.test_size)
        else:
            logger.info("No test split, using entire dataset as train")
            dataset = DatasetDict({"train": dataset})
    elif "train" not in dataset:
        # Only train and test are baked, so a split set without train would publish an artifact holding no rows.
        raise ValueError(
            f"{args.input} has no 'train' split ({sorted(dataset)}). Point --input at the split to "
            "prepare: an '@<split>' suffix on a Hub ID, or the split's own directory of a saved DatasetDict."
        )
    elif args.test_size:
        # The most common input form loads as a DatasetDict; splitting only a bare Dataset would drop --test_size.
        held_out = [name for name in EVAL_SPLIT_NAMES if name in dataset]
        if held_out:
            raise ValueError(
                f"--test_size was given but {args.input} already carries an eval split ({held_out}). "
                "Drop the flag, or point --input at the train split alone."
            )
        logger.info(f"Creating train/test split with test_size={args.test_size}")
        dataset = DatasetDict({**dataset, **split_train_test(dataset["train"], args.test_size)})

    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")

    return dataset


def require_declared_columns(dataset: DatasetDict, config: PreprocessingConfig, source: str) -> None:
    """Refuse a column knob naming no column of the baked splits, before a map worker dies on a bare ``KeyError`` or an
    optional column is silently left out."""
    rendered = "text_field" if config.mode == "text" else "conversation_field"
    for knob in (rendered, *TEMPLATE_COLUMN_KNOBS, "images_field"):
        column = getattr(config, knob)
        if column:
            reject_missing_render_column(dataset, source, knob, column)


def load_bake_inputs(args: PrepareDatasetArguments, config: PreprocessingConfig) -> tuple[Any, DatasetDict]:
    """The tokenizer, or a VLM's processor, and the input dataset, each read on its own thread. Starting any armed
    local parquet prefetch before launching the pool prevents the dataset thread from racing ``load_tokenizer`` and
    reading the file twice; a load that fails is re-raised here, after both threads have finished."""
    is_text_bake = getattr(config, "mode", None) == "text" and not config.is_vlm
    text_field = getattr(config, "text_field", None)
    start_sample_read(
        [text_field] if is_text_bake and text_field else None,
        num_proc=resolve_map_num_proc(getattr(config, "num_proc", None)),
    )
    tokenizer_loader = load_vlm_processor if config.is_vlm else load_tokenizer
    with ThreadPoolExecutor(max_workers=2) as pool:
        tokenizer_future = pool.submit(tokenizer_loader, config)
        dataset_future = pool.submit(load_input_dataset, args)
        return tokenizer_future.result(), dataset_future.result()


def save_to_s3(output_dir: str, s3_uri: str, overwrite: bool = False):
    logger.info(f"Uploading to S3: {s3_uri}")
    bucket, key = parse_s3_uri(s3_uri)
    S3Client(bucket=bucket).push_folder(output_dir, key, subfolder=None, overwrite=overwrite, show_progress=True)
    logger.info(f"Uploaded to {s3_uri}")


def stage_local_output(dest: str, overwrite: bool = False) -> str:
    """The sibling of ``dest`` a local output bakes into, on its filesystem so the publish is a rename. An existing
    ``dest`` without ``overwrite`` raises here, before the bake."""
    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    return clear_staging_path(dest)


def stage_remote_output(output_type: str, output_key: str, scratch: str, args: PrepareDatasetArguments) -> str:
    """The directory an S3 or Hub output bakes into, beside ``scratch``. The destination is probed first, so an existing
    one without ``--overwrite``, and on S3 a missing bucket or credentials that may not read it, raise before the bake;
    credentials that may read but not write fail at the upload."""
    if output_type == "s3":
        bucket, key = parse_s3_uri(args.output)
        exists = S3Client(bucket=bucket).exists(key)
    else:
        exists = HfApi().repo_exists(output_key, repo_type="dataset")
    if exists and not args.overwrite:
        raise FileExistsError(f"Dataset already exists at {args.output}. Use --overwrite to replace.")
    return clear_staging_path(scratch)


def publish_local_output(staged: str, dest: str) -> None:
    """Swap the baked ``staged`` tree in as ``dest`` whole: removing the old one first, a run dying mid-write would
    leave a partial tree whose ``metadata.json`` still reads as preprocessed."""
    previous = clear_staging_path(dest, DISPLACED_SUFFIX)
    rotated = os.path.exists(dest)
    if rotated:
        os.rename(dest, previous)
    try:
        os.rename(staged, dest)
    except OSError:
        # Never leave the destination missing while the old dataset sits under a scratch name.
        if rotated:
            os.rename(previous, dest)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    logger.info(f"Saved to {dest}")


def save_to_hf_hub(output_dir: str, repo_id: str, private: bool = False):
    """Upload the staged dataset to the Hub, ``metadata.json`` (the completion marker) cleared first and uploaded
    last, so an interrupted upload reads as raw rather than as a truncated preprocessed dataset. The old bake's files
    the new one lacks go with the upload."""
    logger.info(f"Uploading to HuggingFace Hub: {repo_id}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)

    with contextlib.suppress(EntryNotFoundError, RepositoryNotFoundError):
        api.delete_file(METADATA_FILE, repo_id=repo_id, repo_type="dataset")

    upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=[METADATA_FILE],
        # A sharded bake replaced by an unsharded one would otherwise keep its shard index, which the loader reads
        # first. The dataset card stays.
        delete_patterns=["dataset_dict.json", "train/*", "test/*"],
    )
    api.upload_file(
        path_or_fileobj=os.path.join(output_dir, METADATA_FILE),
        path_in_repo=METADATA_FILE,
        repo_id=repo_id,
        repo_type="dataset",
    )
    logger.info(f"Uploaded to https://huggingface.co/datasets/{repo_id}")


def publish_remote_output(staged: str, output_type: str, output_key: str, args: PrepareDatasetArguments) -> None:
    """Upload ``staged`` and remove it. A failed upload keeps it and names it: only the upload is left to redo."""
    try:
        if output_type == "s3":
            save_to_s3(staged, args.output, args.overwrite)
        else:
            save_to_hf_hub(staged, output_key, args.private)
    except Exception as e:
        finish = (
            f" `python scripts/before_training/s3.py push {staged} {args.output} --overwrite` finishes the publish."
            if output_type == "s3"
            else ""
        )
        raise RuntimeError(
            f"Publishing the bake to {args.output} failed ({type(e).__name__}: {e}). The baked dataset is kept at "
            f"{staged} until the next run to this output.{finish}"
        ) from e
    shutil.rmtree(staged)


def bake_scratch_path(destination: str) -> str:
    """The directory a bake holds intermediate maps in, named after the destination so a rerun reaps a killed one's."""
    return os.path.join(ensure_cache_dir(), f"prepare-dataset-{hashlib.md5(destination.encode()).hexdigest()}")


def _log_preprocessing_complete(metadata: PreprocessedDatasetMetadata, config: PreprocessingConfig) -> None:
    logger.info("=" * 60)
    logger.info("Preprocessing Complete")
    logger.info("=" * 60)
    logger.info(f"Train examples: {metadata.total_train_examples}")
    logger.info(f"Test examples: {metadata.total_test_examples}")
    logger.info(f"Num shards: {metadata.num_shards}")
    if config.is_vlm:
        logger.info(f"VLM mode: {metadata.is_vlm}")
        logger.info(f"Has pixel_values: {metadata.has_pixel_values}")
    else:
        logger.info(f"Packed: {metadata.packed}")
    logger.info("=" * 60)


def bake(
    dataset: DatasetDict, tokenizer_or_processor, config: PreprocessingConfig, output_dir: str, scratch: str
) -> None:
    """Every intermediate map writes ``scratch``, cleared of a killed bake's first and removed afterwards, since no
    later run re-reads them."""
    logger.info(f"Processing dataset into {output_dir}")
    shutil.rmtree(scratch, ignore_errors=True)
    with scratch_dataset_maps(scratch):
        metadata = preprocess_dataset(
            dataset=dataset, tokenizer_or_processor=tokenizer_or_processor, config=config, output_dir=output_dir
        )["metadata"]

    _log_preprocessing_complete(metadata, config)


def _fused_bake_hooks_unpatched() -> bool:
    return (
        load_tokenizer is _ORIG_LOAD_TOKENIZER
        and load_input_dataset is _ORIG_LOAD_INPUT_DATASET
        and require_declared_columns is _ORIG_REQUIRE_DECLARED_COLUMNS
        and preprocess_dataset is _ORIG_PREPROCESS_DATASET
        and load_bake_inputs is _ORIG_LOAD_BAKE_INPUTS
        and bake is _ORIG_BAKE
        and apply_tokenizer_overrides is _ORIG_APPLY_TOKENIZER_OVERRIDES
        and _auto_tokenizer_unpatched()
        and pq.read_table is _ORIG_PQ_READ_TABLE
    )


def _try_run_fused_bake(args: PrepareDatasetArguments, config: PreprocessingConfig, staged: str) -> bool:
    """Runs the single-pass fused C11 local-Parquet raw-text packed bake into ``staged`` when admissible."""
    global _loaded_tokenizer
    if not _fused_bake_hooks_unpatched():
        return False
    if (
        config.mode != "text"
        or config.is_vlm
        or not config.pack_sequences
        or config.packing_strategy not in ("bfd", "bfd_split")
        or config.num_shards != 1
        or args.test_size is not None
        or config.train_on_completions_only
        or config.tokenizer_backend != "hf"
        or config.chat_template is not None
        or config.images_field is not None
        or any(getattr(config, knob) for knob in TEMPLATE_COLUMN_KNOBS)
    ):
        return False

    source_type, _, source_key = parse_dataset_source(args.input)
    if source_type != "local" or data_file_builder(source_key) != "parquet" or not os.path.isfile(source_key):
        return False

    num_proc = resolve_map_num_proc(config.num_proc)
    key = _tokenizer_cache_key(config, True)
    if _loaded_tokenizer is None or _loaded_tokenizer[0] != key:
        logger.info(f"Loading tokenizer from {config.model_name_or_path}")
        tokenizer = try_load_fast_text_tokenizer(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
            pad_token=config.pad_token,
            eos_token=config.eos_token,
            bos_token=config.bos_token,
            chat_template=config.chat_template,
            tokenizer_backend=config.tokenizer_backend,
            num_proc=num_proc,
            parse_threads=num_proc,
        )
        if tokenizer is None:
            return False
        apply_tokenizer_overrides(tokenizer, config)
        _loaded_tokenizer = (key, tokenizer)

    tokenizer = _loaded_tokenizer[1]
    if getattr(tokenizer, "native_bpe", None) is None:
        return False
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    logger.info(f"Pad token: {tokenizer.pad_token}")
    logger.info(f"EOS token: {tokenizer.eos_token}")
    logger.info(f"Processing dataset into {staged}")

    metadata = try_fused_parquet_bake(
        parquet_path=source_key,
        tokenizer=tokenizer,
        config=config,
        output_dir=staged,
        num_proc=num_proc,
    )
    if metadata is None:
        shutil.rmtree(staged, ignore_errors=True)
        return False
    _log_preprocessing_complete(metadata, config)
    return True


def run_dataset_preparation(args: PrepareDatasetArguments, config: PreprocessingConfig) -> None:
    """Refused under a multi-process launch and while another run bakes the same output; a dry run stops after the
    summary. The destination is checked before the input loads; a local output is baked beside it and swapped in."""
    state = PartialState()
    if state.num_processes > 1:
        # The publish does not coordinate: every rank would push one artifact to one S3 key, directory or Hub repo.
        sys.exit(
            f"prepare_dataset.py is a single-process tool but was launched with {state.num_processes} "
            "processes. Launch it with plain python, not torchrun/accelerate."
        )

    # Output-side classification: a bare "org/name" stays local; only an explicit hf:// uploads.
    output_type, output_bucket, output_key = parse_dataset_destination(args.output)

    if args.allow_cross_document_linear_attention and not config.pack_sequences:
        raise ValueError("--allow_cross_document_linear_attention needs --pack_sequences: only packed rows cross.")
    if config.pack_sequences:
        hf_config = _try_load_local_packing_config(config.model_name_or_path)
        if hf_config is None:
            hf_config = AutoConfig.from_pretrained(
                config.model_name_or_path, trust_remote_code=config.trust_remote_code
            )
        reject_unpackable_family(
            hf_config,
            allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
            flag="--pack_sequences",
        )

    logger.info("=" * 60)
    logger.info(f"Dataset Preprocessing ({'VLM' if config.is_vlm else 'Text SFT'})")
    logger.info("=" * 60)
    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output} (type: {output_type})")
    logger.info(f"Model: {config.model_name_or_path}")
    logger.info(f"Max length: {config.max_length}")
    if not config.is_vlm:
        logger.info(f"Pack sequences: {config.pack_sequences}")
    logger.info(f"Num shards: {config.num_shards}")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("DRY RUN - no changes will be made")
        return

    # The parsed key, not args.output: the parser strips a file:// prefix and an S3 key's trailing slashes, so every
    # spelling of one output takes one lock.
    if output_type == "local":
        destination = os.path.abspath(output_key)
    elif output_type == "s3":
        destination = f"s3://{output_bucket}/{output_key}"
    else:
        destination = args.output
    scratch = bake_scratch_path(destination)
    try:
        held = FileLock(f"{scratch}.lock").acquire(timeout=0)
    except Timeout:
        sys.exit(
            f"Another prepare_dataset.py is baking {args.output}: two bakes of one output remove each other's scratch "
            "and staged output. Wait for it to finish, or bake to another --output."
        )
    with held:
        if output_type == "local":
            staged = stage_local_output(destination, args.overwrite)
        else:
            staged = stage_remote_output(output_type, output_key, scratch, args)
        try:
            if not _try_run_fused_bake(args, config, staged):
                tokenizer_or_processor, dataset = load_bake_inputs(args, config)
                require_declared_columns(dataset, config, args.input)
                bake(dataset, tokenizer_or_processor, config, staged, scratch)
            if output_type == "local":
                publish_local_output(staged, destination)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        if output_type != "local":
            publish_remote_output(staged, output_type, output_key, args)

    logger.info("Done!")


# Original hook references: tests monkeypatching any preparation hook bypass the fused C11 bake path.
_ORIG_LOAD_TOKENIZER = load_tokenizer
_ORIG_LOAD_INPUT_DATASET = load_input_dataset
_ORIG_REQUIRE_DECLARED_COLUMNS = require_declared_columns
_ORIG_PREPROCESS_DATASET = preprocess_dataset
_ORIG_LOAD_BAKE_INPUTS = load_bake_inputs
_ORIG_BAKE = bake
_ORIG_APPLY_TOKENIZER_OVERRIDES = apply_tokenizer_overrides
_ORIG_AUTO_TOKENIZER = AutoTokenizer
_ORIG_AUTO_TOKENIZER_FROM_PRETRAINED = AutoTokenizer.from_pretrained.__func__
_ORIG_PQ_READ_TABLE = pq.read_table
