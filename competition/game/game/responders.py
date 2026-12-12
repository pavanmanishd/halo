"""Answer sources for the evaluator: deterministic dummies, random play and a HuggingFace chat model."""

import json
import os
import random

from game.items import Item
from game.search import outcome
from game.world import MOVES, WON


class Responder:
    name = "responder"

    def answer(self, items: list[Item], prompts: list[list[dict]]) -> list[str]:
        raise NotImplementedError

    def answer_prompts(self, prompts: list[list[dict]], *, max_new_tokens: int | None = None) -> list[str]:
        """Answer free-form chat prompts that have no game Item (used by --general-check)."""
        return ["" for _ in prompts]


class SolverResponder(Responder):
    name = "dummy:solver"

    def answer(self, items, prompts):
        return [item.answer() for item in items]


class NoneResponder(Responder):
    name = "dummy:none"

    def answer(self, items, prompts):
        return ["none" for _ in items]


class ConstantResponder(Responder):
    name = "dummy:constant"

    def __init__(self, text: str = "A: U") -> None:
        self.text = text

    def answer(self, items, prompts):
        return [self.text for _ in items]


class RandomResponder(Responder):
    """A uniform random controller and a guessed build label; never answers none."""

    name = "dummy:random"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def answer(self, items, prompts):
        answers = []
        for item in items:
            length = self.rng.randint(1, item.limit)
            actions = tuple(self.rng.choice(MOVES) for _ in range(length))
            answers.append(f"{self.rng.choice(('A', 'B'))}: {' '.join(actions)}")
        return answers


class RandomSearchResponder(Responder):
    """Random key sequences, repeated until one distinguishes the builds or the trial budget runs out."""

    name = "dummy:search"

    def __init__(self, seed: int, trials: int = 128) -> None:
        self.rng = random.Random(seed)
        self.trials = trials

    def answer(self, items, prompts):
        return [self._one(item) for item in items]

    def _one(self, item: Item) -> str:
        level = item.game_map.level()
        for _ in range(self.trials):
            length = self.rng.randint(1, item.limit)
            actions = tuple(self.rng.choice(MOVES) for _ in range(length))
            won_a = outcome(level, item.rules_a, actions)[1] == WON
            won_b = outcome(level, item.rules_b, actions)[1] == WON
            if won_a != won_b:
                build = "A" if won_a else "B"
                return f"{build}: {' '.join(actions)}"
        return "none"


def resolve_checkpoint(model_path: str, adapter: str | None) -> tuple[str, str | None]:
    """Point a bare checkpoint directory at its base model, so one command scores a base id or an adapter."""
    if adapter is None and os.path.isdir(model_path):
        config_path = os.path.join(model_path, "adapter_config.json")
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as handle:
                base = json.load(handle).get("base_model_name_or_path")
            if not base:
                raise ValueError(f"{config_path} names no base_model_name_or_path")
            return base, model_path
    return model_path, adapter


class HuggingFaceResponder(Responder):
    """A chat model served by transformers on one device, greedy unless a temperature is set."""

    name = "hf"

    def __init__(
        self,
        model_path: str,
        adapter: str | None = None,
        device: str | None = None,
        dtype: str = "bfloat16",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        batch_size: int = 8,
        seed: int = 0,
    ) -> None:
        import torch  # noqa: PLC0415 - optional: the dummy responders and the host run without it
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.seed = seed
        model_path, adapter = resolve_checkpoint(model_path, adapter)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch_dtype)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)
        if adapter:
            from peft import PeftModel  # noqa: PLC0415 - only an adapter run needs it

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.to(self.device)
        self.model.eval()

    def answer(self, items, prompts):
        return self.answer_prompts(prompts, max_new_tokens=self.max_new_tokens)

    def answer_prompts(self, prompts: list[list[dict]], *, max_new_tokens: int | None = None) -> list[str]:
        torch = self.torch
        torch.manual_seed(self.seed)
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start : start + self.batch_size]
            texts = [self._render(messages) for messages in batch]
            encoded = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=8192)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=limit,
                    do_sample=self.temperature > 0,
                    temperature=self.temperature if self.temperature > 0 else None,
                    top_p=self.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = generated[:, encoded["input_ids"].shape[1] :]
            outputs.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return outputs

    def _render(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_responder(
    name: str,
    seed: int,
    adapter: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_new_tokens: int = 96,
    batch_size: int = 8,
    device: str | None = None,
    dtype: str = "bfloat16",
    random_trials: int = 128,
    constant: str = "A: U",
) -> Responder:
    if name == "dummy:solver":
        return SolverResponder()
    if name == "dummy:none":
        return NoneResponder()
    if name == "dummy:constant":
        return ConstantResponder(constant)
    if name == "dummy:random":
        return RandomResponder(seed=seed)
    if name == "dummy:search":
        return RandomSearchResponder(seed=seed, trials=random_trials)
    if ":" in name:
        raise ValueError(
            f"unknown responder {name!r}; use dummy:solver, dummy:none, dummy:constant, dummy:random, dummy:search or a Hub id"
        )
    return HuggingFaceResponder(
        model_path=name,
        adapter=adapter,
        device=device,
        dtype=dtype,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        seed=seed,
    )
