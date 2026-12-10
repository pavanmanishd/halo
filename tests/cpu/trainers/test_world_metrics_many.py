"""Batched world metrics and offline GRPO's per-sign diagnostics: one sweep per sign records what a pass per
diagnostic recorded, and a row weighs its own masked tokens' mean, whatever the row's length."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics, _column

ROWS = 6
KEYS = ("logps", "pg_objective", "kl")


def _reported(kept: np.ndarray) -> dict[str, float]:
    """The moments of the values a key keeps, ``_report_moments``' columns."""
    kept = np.asarray(kept, dtype=np.float64)
    if not kept.size:
        return {}
    mean = kept.mean()
    return {
        "mean": mean,
        "std": float(np.sqrt(max((kept * kept).mean() - mean * mean, 0.0))),
        "min": kept.min(),
        "max": kept.max(),
        "range": kept.max() - kept.min(),
    }


def _assert_moments(reported: dict[str, float], key: str, expected: dict[str, float]) -> None:
    if not expected:
        assert not [name for name in reported if name.startswith(f"{key}_")], key
        return
    for column, value in expected.items():
        assert reported[f"{key}_{column}"] == pytest.approx(value, rel=1e-9, abs=1e-12), f"{key}_{column}"


def test_moments_many_records_the_same_values_as_a_pass_per_key():
    torch.manual_seed(0)
    values = torch.randn(len(KEYS), ROWS)
    mask = torch.tensor([True, False, True, True, False, True])
    world = WorldMetrics()
    world.moments_many(KEYS, values, mask)
    reported = world.flush()
    for index, key in enumerate(KEYS):
        _assert_moments(reported, key, _reported(values[index].numpy()[mask.numpy()]))


def test_moments_of_a_rows_by_tokens_value_covers_every_masked_token():
    """The online loss forward records ``[rows, tokens]`` values under one key: one record over all of them."""
    torch.manual_seed(1)
    values = torch.randn(3, ROWS)
    mask = torch.rand(3, ROWS) > 0.4
    world = WorldMetrics()
    world.moments("ratio", values, mask)
    _assert_moments(world.flush(), "ratio", _reported(values.numpy()[mask.numpy()]))


def test_moments_many_of_a_key_no_row_keeps_reports_nothing():
    world = WorldMetrics()
    world.moments_many(KEYS, torch.zeros(len(KEYS), ROWS), torch.zeros(ROWS, dtype=torch.bool))
    assert world.flush() == {}


def test_a_column_of_mixed_dtype_scalars_keeps_an_int64_count_exact():
    """Stacked as is, a count past bf16's 8 bits of mantissa beside a bf16 value would round to bf16."""
    count = torch.tensor(16_777_217, dtype=torch.int64)
    column = _column([count, torch.tensor(0.5, dtype=torch.bfloat16)], torch.device("cpu"))
    assert column.dtype == torch.float64
    assert column[0].item() == 16_777_217


def _sign_metrics(sample_values: dict[str, torch.Tensor], advantages: torch.Tensor, mask: torch.Tensor):
    world = WorldMetrics()
    stub = SimpleNamespace(
        _sign_metrics={"train": world, "eval": WorldMetrics()},
        _SIGN_METRIC_KEYS=OfflineGRPOTrainer._SIGN_METRIC_KEYS,
        cp_config=None,
        parallelism_config=SimpleNamespace(is_cp_mode=False),
        model=torch.nn.Linear(1, 1),
    )
    OfflineGRPOTrainer._record_sign_metrics(stub, sample_values, advantages, mask)
    return world.flush()


def test_offline_sign_metrics_split_each_diagnostic_by_advantage_sign():
    """A row's value is its masked tokens' mean; a sign's moments are over its rows, one row one sample."""
    torch.manual_seed(1)
    sample_values = {key: torch.randn(4, ROWS) for key in OfflineGRPOTrainer._SIGN_METRIC_KEYS}
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.25])
    mask = torch.tensor([[1, 1, 0, 1, 1, 0]] * 2 + [[0, 0, 0, 0, 0, 0]] + [[1, 0, 1, 1, 0, 1]]).bool()
    reported = _sign_metrics(sample_values, advantages, mask)
    for key, signs in OfflineGRPOTrainer._SIGN_METRIC_KEYS.items():
        values = sample_values[key]
        row_means = (values * mask).sum(dim=-1, dtype=torch.float32) / mask.sum(dim=1).clamp(min=1)
        for sign in signs:
            kept_rows = advantages >= 0 if sign == "positive" else advantages < 0
            _assert_moments(reported, f"{sign}/{key}", _reported(row_means[kept_rows].numpy()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
