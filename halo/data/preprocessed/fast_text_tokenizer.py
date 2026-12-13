"""Lightweight proxy for local raw-text bakes that parses ``tokenizer.json`` through the C11 BPE engine without
paying for ``AutoTokenizer.from_pretrained()``, lazily materializing the full HF tokenizer on any HF-only attribute."""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

from transformers import AutoTokenizer

from halo.data.pipeline.native_bpe import NativeBpeModel, load_native_bpe_model, parse_tokenizer_header
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_added_tokens import added_tokens_kwargs

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_MAX_LENGTH = 1000000000000000019884624838656


def _extract_token_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        return content if isinstance(content, str) else None
    return None


def _read_optional_json(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _rebuild_materialized(model_name_or_path: str, trust_remote_code: bool, overrides: dict[str, str | None]):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        **added_tokens_kwargs(model_name_or_path),
    )
    for field, value in overrides.items():
        if value is not None:
            setattr(tokenizer, field, value)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class FastTextTokenizerProxy:
    """Stand-in for a local fast BPE tokenizer during raw-text bakes, backed by :class:`NativeBpeModel` for token IDs
    and vocab metadata, and lazily materializing ``AutoTokenizer`` on any attribute outside the raw-text path."""

    is_fast = True

    def __init__(
        self,
        model_name_or_path: str,
        *,
        trust_remote_code: bool,
        native: NativeBpeModel,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
        model_max_length: int,
    ) -> None:
        self.name_or_path = model_name_or_path
        self._trust_remote_code = trust_remote_code
        self._native = native
        self._eos_token = eos_token
        self._eos_token_id = eos_token_id
        self._pad_token = pad_token
        self._pad_token_id = pad_token_id
        self._bos_token = bos_token
        self._bos_token_id = bos_token_id
        self.model_max_length = model_max_length
        self._overrides: dict[str, str | None] = {}
        self._hf: Any = None
        self._hf_lock = threading.Lock()

    @property
    def native_bpe(self) -> NativeBpeModel:
        return self._native

    @property
    def eos_token(self) -> str | None:
        return self._hf.eos_token if self._hf is not None else self._eos_token

    @eos_token.setter
    def eos_token(self, value: str | None) -> None:
        self._set_special_token("eos_token", value)

    @property
    def eos_token_id(self) -> int | None:
        return self._hf.eos_token_id if self._hf is not None else self._eos_token_id

    @property
    def pad_token(self) -> str | None:
        return self._hf.pad_token if self._hf is not None else self._pad_token

    @pad_token.setter
    def pad_token(self, value: str | None) -> None:
        self._set_special_token("pad_token", value)

    @property
    def pad_token_id(self) -> int | None:
        return self._hf.pad_token_id if self._hf is not None else self._pad_token_id

    @property
    def bos_token(self) -> str | None:
        return self._hf.bos_token if self._hf is not None else self._bos_token

    @bos_token.setter
    def bos_token(self, value: str | None) -> None:
        self._set_special_token("bos_token", value)

    @property
    def bos_token_id(self) -> int | None:
        return self._hf.bos_token_id if self._hf is not None else self._bos_token_id

    @property
    def backend_tokenizer(self) -> Any:
        return self.materialize().backend_tokenizer

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int] | None:
        if self._hf is not None:
            return self._hf.convert_tokens_to_ids(tokens)
        if isinstance(tokens, str):
            tid = self._native.token_to_id(tokens)
            return tid if tid is not None else self.materialize().convert_tokens_to_ids(tokens)
        resolved = [self._native.token_to_id(tok) for tok in tokens]
        if any(tid is None for tid in resolved):
            return self.materialize().convert_tokens_to_ids(tokens)
        return resolved

    def __len__(self) -> int:
        return len(self._hf) if self._hf is not None else self._native.vocab_size

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.materialize()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.materialize(), name)

    def __reduce__(self):
        return (_rebuild_materialized, (self.name_or_path, self._trust_remote_code, dict(self._overrides)))

    def _set_special_token(self, field: str, value: str | None) -> None:
        self._overrides[field] = value
        if self._hf is not None:
            setattr(self._hf, field, value)
            return
        if value is None:
            setattr(self, f"_{field}", None)
            setattr(self, f"_{field}_id", None)
            return
        tid = self._native.token_to_id(value)
        if tid is None:
            # Out-of-vocab override: materialize HF tokenizer so its exact special-token semantics apply.
            self.materialize()
            return
        setattr(self, f"_{field}", value)
        setattr(self, f"_{field}_id", tid)

    def materialize(self) -> Any:
        """Loads and caches the underlying HF ``AutoTokenizer`` on demand."""
        if self._hf is not None:
            return self._hf
        with self._hf_lock:
            if self._hf is None:
                hf = AutoTokenizer.from_pretrained(
                    self.name_or_path,
                    trust_remote_code=self._trust_remote_code,
                    **added_tokens_kwargs(self.name_or_path),
                )
                for field, value in self._overrides.items():
                    setattr(hf, field, value)
                if self._pad_token is not None and hf.pad_token != self._pad_token:
                    hf.pad_token = self._pad_token
                self._hf = hf
        return self._hf


def try_load_fast_text_tokenizer(
    model_name_or_path: str,
    *,
    trust_remote_code: bool = False,
    pad_token: str | None = None,
    eos_token: str | None = None,
    bos_token: str | None = None,
    chat_template: str | None = None,
    tokenizer_backend: str = "hf",
    num_proc: int = 1,
    parse_threads: int | None = None,
) -> FastTextTokenizerProxy | None:
    """Loads a local BPE directory into :class:`FastTextTokenizerProxy`, or returns None to keep ``AutoTokenizer``."""
    if tokenizer_backend != "hf" or chat_template is not None or not os.path.isdir(model_name_or_path):
        return None
    tokenizer_json = os.path.join(model_name_or_path, "tokenizer.json")
    config_json = os.path.join(model_name_or_path, "tokenizer_config.json")
    if not (os.path.isfile(tokenizer_json) and os.path.isfile(config_json)):
        return None
    if os.path.isfile(os.path.join(model_name_or_path, "added_tokens.json")):
        return None

    tcfg = _read_optional_json(config_json)
    if tcfg is None or "auto_map" in tcfg:
        return None
    # Check structural header admissibility (<1ms) before waiting on C compilation or vocab parsing.
    if parse_tokenizer_header(tokenizer_json) is None:
        return None

    threads = min(num_proc, 4) if parse_threads is None else parse_threads
    resolved_threads = max(1, min(threads, available_cpu_count()))
    native = load_native_bpe_model(tokenizer_json, resolved_threads)
    if native is None:
        return None

    spm = _read_optional_json(os.path.join(model_name_or_path, "special_tokens_map.json")) or {}
    resolved_eos = _extract_token_str(tcfg.get("eos_token")) or _extract_token_str(spm.get("eos_token"))
    resolved_pad = _extract_token_str(tcfg.get("pad_token")) or _extract_token_str(spm.get("pad_token"))
    resolved_bos = _extract_token_str(tcfg.get("bos_token")) or _extract_token_str(spm.get("bos_token"))

    def _resolve_id(token: str | None) -> tuple[bool, int | None]:
        if token is None:
            return True, None
        tid = native.token_to_id(token)
        return (tid is not None), tid

    ok_eos, eos_id = _resolve_id(resolved_eos)
    ok_pad, pad_id = _resolve_id(resolved_pad)
    ok_bos, bos_id = _resolve_id(resolved_bos)
    if not (ok_eos and ok_pad and ok_bos):
        return None
    # Ensure any caller override also resolves in vocab; otherwise defer to AutoTokenizer.
    for override in (eos_token, pad_token, bos_token):
        if override is not None and native.token_to_id(override) is None:
            return None

    raw_max_len = tcfg.get("model_max_length", _DEFAULT_MODEL_MAX_LENGTH)
    model_max_length = int(raw_max_len) if isinstance(raw_max_len, (int, float)) else _DEFAULT_MODEL_MAX_LENGTH
    return FastTextTokenizerProxy(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        native=native,
        eos_token=resolved_eos,
        eos_token_id=eos_id,
        pad_token=resolved_pad,
        pad_token_id=pad_id,
        bos_token=resolved_bos,
        bos_token_id=bos_id,
        model_max_length=model_max_length,
    )
