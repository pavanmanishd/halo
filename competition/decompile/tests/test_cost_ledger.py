from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backends  # noqa: E402


def fake_urlopen(cost: float, sent: list):
    def urlopen(request, timeout=None):
        sent.append(json.loads(request.data))
        body = {"choices": [{"message": {"content": "def f():\n    pass"}}], "usage": {"cost": cost}}
        return io.BytesIO(json.dumps(body).encode())

    return urlopen


def test_ledger_records_each_cost_and_stops_at_the_budget(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.txt"
    monkeypatch.setenv(backends.LEDGER_VARIABLE, str(ledger))
    monkeypatch.setenv(backends.BUDGET_VARIABLE, "0.05")
    sent: list = []
    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen(0.02, sent))
    backend = backends.OpenAICompatibleBackend("m", "https://example.invalid/v1", concurrency=1)
    conversation = [{"role": "user", "content": "x"}]

    assert backend.complete([conversation] * 3, 16, 0.0) == ["def f():\n    pass"] * 3
    assert sent[0]["usage"] == {"include": True}
    assert backend.ledger.spent() == pytest.approx(0.06)
    with pytest.raises(RuntimeError, match="API budget reached"):
        backend.complete([conversation], 16, 0.0)
    assert len(sent) == 3


def test_no_ledger_sends_no_usage_field(monkeypatch):
    monkeypatch.delenv(backends.LEDGER_VARIABLE, raising=False)
    sent: list = []
    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen(0.0, sent))
    backend = backends.OpenAICompatibleBackend("m", "https://example.invalid/v1", concurrency=1)
    backend.complete([[{"role": "user", "content": "x"}]], 16, 0.0)
    assert "usage" not in sent[0] and backend.ledger is None


def test_rate_limited_call_is_retried(monkeypatch):
    monkeypatch.delenv(backends.LEDGER_VARIABLE, raising=False)
    monkeypatch.setattr(backends.time, "sleep", lambda seconds: None)
    calls = []

    def urlopen(request, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise backends.urllib.error.HTTPError(request.full_url, 429, "rate", {}, io.BytesIO(b"slow down"))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())

    monkeypatch.setattr(backends.urllib.request, "urlopen", urlopen)
    backend = backends.OpenAICompatibleBackend("m", "https://example.invalid/v1", concurrency=1)
    assert backend.complete([[{"role": "user", "content": "x"}]], 16, 0.0) == ["ok"]
    assert len(calls) == 3
