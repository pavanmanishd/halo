#!/usr/bin/env python
"""The supervised fused head reproduces a soft-capped, logit-scaled head's full-logits loss and its gradients from
the kept positions alone. Liger's fused kernel is Triton-only, so a plain-torch stand-in supplies it here and an fp64
reference pins the value."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import FusedHeadLossUnavailable, install_supervised_head_loss
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

BATCH = 2
SEQ = 24
PROMPT = 7
SOFTCAP = 20.0
LOGIT_SCALE = 0.196


def torch_fused_linear_cross_entropy(
    input, weight, target, bias=None, *, ignore_index, reduction, softcap, accum_dtype, return_predicted_tokens
):
    """Liger's ``liger_fused_linear_cross_entropy`` contract in plain torch; argmax is ``-1`` at an ignored target."""
    assert accum_dtype is torch.float32 and return_predicted_tokens
    logits = F.linear(input, weight, bias).float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    predicted = torch.where(target == ignore_index, -1, logits.argmax(dim=-1))
    return CrossEntropyOutput(loss=loss, predicted_tokens=predicted)


@pytest.fixture
def model():
    torch.manual_seed(0)
    transform = {"output_multiplier": LOGIT_SCALE, "final_logit_softcapping": SOFTCAP}
    return tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides=transform).float().train()


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, model.config.text_config.vocab_size, (BATCH, SEQ), generator=generator)
    labels = ids.clone()
    labels[:, :PROMPT] = LABEL_IGNORE_INDEX
    labels[0, 12:15] = LABEL_IGNORE_INDEX
    labels[1, -1] = LABEL_IGNORE_INDEX
    return ids, labels


def _install(model, monkeypatch):
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", torch_fused_linear_cross_entropy)
    install_supervised_head_loss(model)


def test_the_kept_positions_reproduce_the_full_logits_loss_and_gradients(model, monkeypatch):
    ids, labels = _batch(model)
    count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())
    reference = copy.deepcopy(model)

    stock = reference(input_ids=ids, labels=labels, num_items_in_batch=count)
    _install(model, monkeypatch)
    sparse = model(input_ids=ids, labels=labels, num_items_in_batch=count)

    hidden = reference.model(input_ids=ids).last_hidden_state[:, :-1]
    logits = reference.lm_head(hidden) * reference.config.text_config.output_multiplier
    logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
    expected = (
        F.cross_entropy(
            logits.double().reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
        )
        / count
    )
    assert sparse.logits is None
    assert torch.isclose(sparse.loss.double(), expected, rtol=1e-6, atol=1e-7)
    assert torch.isclose(sparse.loss.double(), stock.loss.double(), rtol=1e-5, atol=1e-6)

    supervised = labels[:, 1:] != LABEL_IGNORE_INDEX
    accuracy = ((logits.argmax(dim=-1) == labels[:, 1:]) & supervised).sum() / supervised.sum()
    assert torch.isclose(sparse.token_accuracy, accuracy)

    stock.loss.backward()
    sparse.loss.backward()
    for (name, parameter), (_, reference_parameter) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if parameter.grad is None:
            assert reference_parameter.grad is None, name
            continue
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=1e-4, atol=1e-6)


def test_the_kernel_scores_the_head_transform_of_a_soft_capped_head(model, monkeypatch):
    """The scale folds onto the hidden states and the softcap reaches the kernel, as the family's own head applies
    them: ``softcap(logit_scale · (h @ Wᵀ))``, with no [tokens, vocab] plane built."""
    ids, labels = _batch(model)
    seen = []

    def kernel(input, weight, target, bias=None, **kwargs):
        seen.append((input, kwargs["softcap"], target.numel()))
        return torch_fused_linear_cross_entropy(input, weight, target, bias, **kwargs)

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", kernel)
    install_supervised_head_loss(model)
    model(input_ids=ids, labels=labels)

    hidden = model.model(input_ids=ids).last_hidden_state[:, :-1]
    scored = (labels[:, 1:] != LABEL_IGNORE_INDEX).reshape(-1)
    assert len(seen) == 1
    kernel_input, softcap, rows = seen[0]
    assert softcap == SOFTCAP and rows == int(scored.sum())
    assert torch.allclose(kernel_input, hidden.reshape(-1, hidden.size(-1))[scored] * LOGIT_SCALE, rtol=1e-6)


def test_the_normalizer_scales_the_summed_cross_entropy(model, monkeypatch):
    ids, labels = _batch(model)
    count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())
    _install(model, monkeypatch)
    scored = model(input_ids=ids, labels=labels, num_items_in_batch=count).loss
    doubled = model(input_ids=ids, labels=labels, num_items_in_batch=2 * count).loss
    assert torch.isclose(doubled, scored / 2)


def test_without_a_normalizer_the_loss_is_the_mean_over_the_kept_positions(model, monkeypatch):
    ids, labels = _batch(model)
    count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())
    _install(model, monkeypatch)
    unnormalized = model(input_ids=ids, labels=labels).loss
    normalized = model(input_ids=ids, labels=labels, num_items_in_batch=count).loss
    assert torch.isclose(unnormalized, normalized)


def test_a_batch_with_no_supervised_position_scores_zero_and_still_backpropagates(model, monkeypatch):
    """A row too short for a target still owes the backward through the layers that produced it."""
    ids, labels = _batch(model)
    labels[:] = LABEL_IGNORE_INDEX
    _install(model, monkeypatch)
    outputs = model(input_ids=ids, labels=labels, num_items_in_batch=9)
    assert outputs.loss.item() == 0.0 and outputs.token_accuracy.item() == 0.0
    outputs.loss.backward()


def test_a_logit_scale_over_a_biased_head_is_refused(model):
    model.lm_head = nn.Linear(model.lm_head.in_features, model.lm_head.out_features, bias=True)
    with pytest.raises(FusedHeadLossUnavailable, match="bias"):
        install_supervised_head_loss(model)


def test_an_unverifiable_head_path_is_refused(model, monkeypatch):
    monkeypatch.setattr(cross_entropy, "resolve_head_transform", _unverifiable)
    with pytest.raises(FusedHeadLossUnavailable, match="unverifiable"):
        install_supervised_head_loss(model)


def _unverifiable(_model):
    raise ValueError("unverifiable")


def test_the_install_is_idempotent(model, monkeypatch):
    _install(model, monkeypatch)
    forward = model.forward
    install_supervised_head_loss(model)
    assert model.forward == forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
