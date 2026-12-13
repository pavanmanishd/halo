"""Completion backends: dummies for CPU checks, HuggingFace Transformers, and OpenAI-compatible servers."""

from __future__ import annotations

import configparser
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompt

SERVER_URL_VARIABLE = "VLLM_SERVER_URL"
LOCAL_BASE_URL = "http://localhost:8000/v1"
LEDGER_VARIABLE = "API_COST_LEDGER"
BUDGET_VARIABLE = "API_BUDGET_USD"
RETRY_CODES = {429, 500, 502, 503, 504}
RETRIES = 16
RETRY_BASE_S = 4.0
RETRY_CAP_S = 60.0


class CostLedger:
    """Appends each paid call's reported cost to a file, and refuses a call once the file's total reaches the budget."""

    def __init__(self, path: str, budget: float) -> None:
        self.path = Path(path)
        self.budget = budget
        self.lock = threading.Lock()

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(float(line) for line in self.path.read_text().split() if line)

    def check(self) -> None:
        with self.lock:
            spent = self.spent()
        if self.budget and spent >= self.budget:
            raise RuntimeError(f"API budget reached: ${spent:.4f} of ${self.budget:.2f} spent ({self.path})")

    def add(self, cost: float) -> None:
        with self.lock, self.path.open("a") as ledger:
            ledger.write(f"{cost:.8f}\n")


def default_base_url() -> str:
    """The judges hand a served model through VLLM_SERVER_URL; without it, a local vLLM on the default port."""
    return os.environ.get(SERVER_URL_VARIABLE) or LOCAL_BASE_URL


def served() -> bool:
    return bool(os.environ.get(SERVER_URL_VARIABLE))


class Backend:
    name = "base"

    def set_seed(self, seed: int | None) -> None:
        return None

    def complete(self, conversations: list[list[dict]], max_new_tokens: int, temperature: float) -> list[str]:
        raise NotImplementedError


def examples_from_items(entries: list) -> list[dict]:
    return [
        {"question": prompt.render_prompt(entry.listing)[1]["content"], "target": entry.target, "name": entry.name}
        for entry in entries
    ]


def examples_from_rows(prompts: list[dict], meta: list[dict]) -> list[dict]:
    return [
        {"question": row["prompt"][1]["content"], "target": answer["target"], "name": answer["name"]}
        for row, answer in zip(prompts, meta, strict=True)
    ]


class DummyBackend(Backend):
    """Stand-ins that need no model: the gold answer, nothing, a wrong function, or one that repairs itself."""

    def __init__(self, kind: str, examples: list[dict]) -> None:
        self.name = f"dummy:{kind}"
        self.kind = kind
        self.by_question = {example["question"]: example for example in examples}

    def _example(self, conversation: list[dict]) -> dict | None:
        for message in conversation:
            if message["role"] == "user" and message["content"] in self.by_question:
                return self.by_question[message["content"]]
        return None

    def complete(self, conversations: list[list[dict]], max_new_tokens: int, temperature: float) -> list[str]:
        outputs = []
        for conversation in conversations:
            example = self._example(conversation)
            repaired = any(message["role"] == "assistant" for message in conversation)
            if example is None:
                outputs.append("")
            elif self.kind == "gold" or (self.kind == "repair" and repaired):
                outputs.append(f"```python\n{example['target']}\n```")
            elif self.kind in {"empty", "repair"}:
                outputs.append("")
            else:
                outputs.append(f"```python\ndef {example['name']}(*args, **kwargs):\n    pass\n```")
        return outputs


def resolve_model_class(config):
    """The Auto* class transformers maps this ``model_type`` to: a composite VLM's conditional-generation class,
    else the causal LM. Ministral 3's `mistral3` has no CausalLM mapping, so only the image-text class loads it."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText  # noqa: PLC0415
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES  # noqa: PLC0415

    if getattr(config, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


class TransformersBackend(Backend):
    def __init__(
        self,
        model_name: str,
        adapter: str | None = None,
        batch_size: int = 4,
        revision: str | None = None,
    ) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer  # noqa: PLC0415

        self.name = model_name + (f" + {adapter}" if adapter else "")
        self.torch = torch
        self.batch_size = batch_size
        self._seed: int | None = None
        try:
            self.processor = AutoProcessor.from_pretrained(model_name, revision=revision)
            self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
                model_name, revision=revision
            )
        except (OSError, ValueError):
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)

        def load(model_class):
            try:
                return model_class.from_pretrained(
                    model_name, revision=revision, dtype=torch.bfloat16, device_map="auto"
                )
            except TypeError:
                return model_class.from_pretrained(
                    model_name, revision=revision, torch_dtype=torch.bfloat16, device_map="auto"
                )

        config = AutoConfig.from_pretrained(model_name, revision=revision)
        self.model = load(resolve_model_class(config))
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

    def _render(self, conversation: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

    def set_seed(self, seed: int | None) -> None:
        self._seed = seed

    def complete(self, conversations: list[list[dict]], max_new_tokens: int, temperature: float) -> list[str]:
        if self._seed is not None:
            self.torch.manual_seed(self._seed)
        outputs: list[str] = []
        for start in range(0, len(conversations), self.batch_size):
            batch = conversations[start : start + self.batch_size]
            texts = [self._render(conversation) for conversation in batch]
            encoded = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=False)
            encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=0.95 if temperature > 0 else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            prompt_length = encoded["input_ids"].shape[1]
            for row in generated[:, prompt_length:]:
                outputs.append(self.tokenizer.decode(row, skip_special_tokens=True).strip())
        return outputs


def _resolve_api_key(api_key_env: str) -> str:
    value = os.environ.get(api_key_env, "").strip()
    if value or api_key_env != "BASETEN_API_KEY":
        return value
    trussrc = Path.home() / ".trussrc"
    try:
        if trussrc.is_file():
            cfg = configparser.ConfigParser()
            cfg.read(trussrc, encoding="utf-8")
            for section in ("baseten", *cfg.sections()):
                if cfg.has_option(section, "api_key"):
                    found = cfg.get(section, "api_key").strip()
                    if found:
                        return found
    except OSError:
        pass
    return ""


class OpenAICompatibleBackend(Backend):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        concurrency: int = 8,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = _resolve_api_key(api_key_env)
        self.concurrency = concurrency
        self.name = f"{model} @ {base_url}"
        self._seed: int | None = None
        ledger = os.environ.get(LEDGER_VARIABLE)
        self.ledger = CostLedger(ledger, float(os.environ.get(BUDGET_VARIABLE) or 0)) if ledger else None
        self._rate_lock = threading.Lock()
        self._backoff_until = 0.0
        self._usage_lock = threading.Lock()
        self._usage = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "reported_cost_usd": 0.0,
            "length_truncated": 0,
            "empty_content": 0,
        }

    def set_seed(self, seed: int | None) -> None:
        self._seed = seed

    def usage_summary(self) -> dict:
        with self._usage_lock:
            summary = dict(self._usage)
        summary["reported_cost_usd"] = round(summary["reported_cost_usd"], 6)
        return summary

    def _record_usage(self, body: dict, content: str, finish_reason: str | None) -> None:
        usage = body.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        cost = float(usage.get("cost") or 0.0)
        with self._usage_lock:
            self._usage["requests"] += 1
            self._usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            self._usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            self._usage["cached_tokens"] += int(prompt_details.get("cached_tokens") or 0)
            self._usage["reasoning_tokens"] += int(completion_details.get("reasoning_tokens") or 0)
            self._usage["total_tokens"] += int(usage.get("total_tokens") or 0)
            self._usage["reported_cost_usd"] += cost
            if finish_reason == "length":
                self._usage["length_truncated"] += 1
            if not content.strip():
                self._usage["empty_content"] += 1

    def _one(self, conversation: list[dict], max_new_tokens: int, temperature: float) -> str:
        payload = {
            "model": self.model,
            "messages": conversation,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_new_tokens,
        }
        if self._seed is not None:
            payload["seed"] = self._seed
        if self.ledger:
            self.ledger.check()
            payload["usage"] = {"include": True}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key or 'none'}"},
        )
        for attempt in range(RETRIES + 1):
            with self._rate_lock:
                wait_s = self._backoff_until - time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    body = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_CODES or attempt == RETRIES:
                    raise RuntimeError(f"{self.base_url} answered {error.code}: {error.read()[:400]!r}") from None
                retry_after = None
                if error.headers:
                    try:
                        retry_after = float(error.headers.get("Retry-After") or "")
                    except ValueError:
                        retry_after = None
                base_delay = min(RETRY_CAP_S, RETRY_BASE_S * 1.5**attempt)
                delay = min(RETRY_CAP_S, max(retry_after or 0.0, base_delay))
                if error.code == 429:
                    with self._rate_lock:
                        self._backoff_until = max(self._backoff_until, time.monotonic() + delay)
                sys.stderr.write(
                    f"[openai] {self.model}: HTTP {error.code} (attempt {attempt + 1}/{RETRIES}), retrying in {delay:.1f}s\n"
                )
                sys.stderr.flush()
                time.sleep(delay)
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:
                if attempt == RETRIES:
                    raise RuntimeError(f"{self.base_url} request failed: {error}") from None
                delay = min(RETRY_CAP_S, RETRY_BASE_S * 2**attempt)
                sys.stderr.write(
                    f"[openai] {self.model}: {type(error).__name__}: {error} (attempt {attempt + 1}/{RETRIES}), retrying in {delay:.1f}s\n"
                )
                sys.stderr.flush()
                time.sleep(delay)
        if self.ledger:
            self.ledger.add(float((body.get("usage") or {}).get("cost") or 0.0))
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        self._record_usage(body, content, choice.get("finish_reason"))
        return content

    def complete(self, conversations: list[list[dict]], max_new_tokens: int, temperature: float) -> list[str]:
        total = len(conversations)
        done = 0
        progress_lock = threading.Lock()

        def run_one(conversation: list[dict]) -> str:
            nonlocal done
            result = self._one(conversation, max_new_tokens, temperature)
            if total >= 25:
                with progress_lock:
                    done += 1
                    if done % 25 == 0 or done == total:
                        sys.stderr.write(f"[openai] {self.model}: {done}/{total} completed\n")
                        sys.stderr.flush()
            return result

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(run_one, conversations))


DUMMY_KINDS = ("gold", "empty", "broken", "repair")


def build_backend(
    model: str,
    examples: list[dict],
    adapter: str | None = None,
    backend: str = "auto",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    batch_size: int = 4,
    revision: str | None = None,
    concurrency: int = 8,
) -> Backend:
    dummy_kind = model.split(":", 1)[1] if model.startswith("dummy:") else None
    if backend == "dummy" or dummy_kind is not None:
        if dummy_kind not in DUMMY_KINDS:
            raise ValueError(f"--model dummy:<{'|'.join(DUMMY_KINDS)}> or --backend dummy with one of them")
        return DummyBackend(dummy_kind, examples)
    if backend == "openai":
        if revision is not None:
            raise ValueError(
                "--revision pins a Hub checkpoint for the transformers backend; a served model's revision is the "
                "server's. Drop --revision, or score the checkpoint locally."
            )
        return OpenAICompatibleBackend(
            adapter or model, base_url or default_base_url(), api_key_env=api_key_env, concurrency=concurrency
        )
    if backend not in {"auto", "transformers"}:
        raise ValueError(f"unknown backend {backend!r}")
    return TransformersBackend(model, adapter=adapter, batch_size=batch_size, revision=revision)
