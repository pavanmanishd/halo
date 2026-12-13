"""Offline unit tests for BasetenSandboxVerifier, eval --verify-backend baseten, and Baseten usage tracking."""

from __future__ import annotations

import base64
import gzip
import io
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import backends  # noqa: E402
import baseten_sandbox  # noqa: E402
import eval as decompile_eval  # noqa: E402
import items  # noqa: E402
import verifier  # noqa: E402

SAMPLE_MODULE = textwrap.dedent(
    """
    def add_scaled(x, y, scale):
        total = x + y
        return total * scale


    def safe_div(a, b):
        try:
            return a / b
        except ZeroDivisionError:
            return 0
    """
)


def _sample_items() -> list[items.Item]:
    found, _dropped = items.extract_module(
        SAMPLE_MODULE,
        package="demo",
        licence="MIT",
        module_path="demo.py",
        split="eval",
        min_dis_lines=5,
    )
    return found


def test_resolve_api_key_prefers_env_then_trussrc(tmp_path, monkeypatch):
    trussrc = tmp_path / ".trussrc"
    trussrc.write_text("[baseten]\napi_key = from-trussrc\n", encoding="utf-8")

    monkeypatch.setenv("BASETEN_API_KEY", "from-env")
    assert baseten_sandbox.resolve_api_key(trussrc_path=trussrc) == "from-env"

    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    monkeypatch.setenv("CUSTOM_KEY", "from-custom")
    assert baseten_sandbox.resolve_api_key("CUSTOM_KEY", trussrc_path=trussrc) == "from-custom"

    monkeypatch.delenv("CUSTOM_KEY", raising=False)
    assert baseten_sandbox.resolve_api_key("CUSTOM_KEY", trussrc_path=trussrc) == "from-trussrc"

    with pytest.raises(RuntimeError, match="Baseten API key missing"):
        baseten_sandbox.resolve_api_key("CUSTOM_KEY", trussrc_path=tmp_path / "missing")


def test_sandbox_client_mints_token_refreshes_on_401_and_polls_deploy(monkeypatch):
    calls: list[tuple[str, str, str]] = []
    status_seq = iter(["INITIALIZING", "DEPLOYED"])
    proc_attempts = 0
    token_count = 0

    def fake_http(method, url, *, auth_header, body=None, timeout_s=60.0):
        nonlocal proc_attempts, token_count
        calls.append((method, url, auth_header))
        if url.endswith("/v1/token"):
            assert auth_header == "Api-Key test-api-key"
            assert body == {"scopes": ["sandboxes"]}
            token_count += 1
            return 200, {"token": f"tok-{token_count}"}, "{}"
        if method == "POST" and url.endswith("/v1/sandboxes/instances"):
            assert body["cpu"] == 2
            assert body["memory"] == 4096
            assert body["lifecycle"]["expiration_policies"] == [
                {"action": "DELETE", "type": "TTL_IDLE", "value": "5m"},
                {"action": "DELETE", "type": "TTL_MAX_AGE", "value": "30m"},
            ]
            return 200, {"name": body["name"], "status": "INITIALIZING", "url": "https://sbx.example.invalid"}, "{}"
        if method == "GET" and "/v1/sandboxes/instances/" in url:
            return 200, {"name": "sbx-1", "status": next(status_seq), "url": "https://sbx.example.invalid"}, "{}"
        if method == "POST" and url == "https://sbx.example.invalid/process":
            proc_attempts += 1
            if proc_attempts == 1:
                return 401, {"error": "expired"}, "{}"
            assert auth_header == "Bearer tok-2"
            return 200, {"exitCode": 0, "stdout": "ok\n"}, "{}"
        if method == "DELETE" and "/v1/sandboxes/instances/" in url:
            return 404, {}, ""
        raise AssertionError(f"unexpected call: {method} {url}")

    monkeypatch.setattr(baseten_sandbox, "_http_request", fake_http)
    client = baseten_sandbox.SandboxClient("test-api-key")
    sbx = client.create_sandbox(
        name="sbx-1",
        image=baseten_sandbox.DEFAULT_IMAGE,
        cpu=2,
        memory=4096,
        ttl_idle="5m",
        ttl_max_age="30m",
    )
    assert sbx["status"] == "INITIALIZING"
    ready = client.wait_until_deployed("sbx-1", timeout_s=10.0, poll_s=0.0)
    assert ready["status"] == "DEPLOYED"
    rc, text, _ = client.run_process("https://sbx.example.invalid", proc_name="p1", command="echo ok")
    assert rc == 0 and text == "ok\n"
    assert token_count == 2
    assert client.delete_sandbox("sbx-1") is True


def _local_sandbox_http(tmp_dir: Path, deleted: list[str], *, python_override: str | None = None):
    """Simulate Baseten Sandbox Management + Runtime API executing commands in a temp dir."""
    remote_dir = tmp_dir / "decompile_verifier"

    def fake_http(method, url, *, auth_header, body=None, timeout_s=60.0):
        if url.endswith("/v1/token"):
            return 200, {"token": "sbx-token"}, "{}"
        if method == "POST" and url.endswith("/v1/sandboxes/instances"):
            return 200, {"name": body["name"], "status": "DEPLOYED", "url": "https://sbx.local.invalid"}, "{}"
        if method == "DELETE" and "/v1/sandboxes/instances/" in url:
            deleted.append(url.rsplit("/", 1)[-1])
            return 200, {}, ""
        if method == "POST" and url == "https://sbx.local.invalid/process":
            cmd = body["command"]
            if python_override is not None and "DECOMPILE_BOOT_START" in cmd:
                return 200, {"exitCode": 3, "stderr": f"Python version mismatch: {python_override}\n"}, "{}"
            rewritten = cmd.replace(baseten_sandbox._REMOTE_DIR, str(remote_dir))
            rewritten = rewritten.replace(
                "PY=$(command -v python3.12 || command -v python3)",
                f"PY={sys.executable}",
            )
            proc = subprocess.run(
                ["bash", "-c", rewritten],
                capture_output=True,
                text=True,
                check=False,
            )
            return 200, {"exitCode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}, ""
        raise AssertionError(f"unexpected call: {method} {url}")

    return fake_http


def test_sandbox_verifier_boots_verifies_batch_with_local_parity_and_deletes(tmp_path, monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(baseten_sandbox, "_http_request", _local_sandbox_http(tmp_path, deleted))

    entries = _sample_items()
    cases = [
        {"source": entries[0].target, "target": entries[0].target, "name": entries[0].name, "item_id": entries[0].item_id},
        {
            "source": "def add_scaled(x, y, scale):\n    return (x - y) * scale\n",
            "target": entries[0].target,
            "name": entries[0].name,
            "item_id": entries[0].item_id,
        },
        {"source": "def safe_div(a, b)\n    return 0\n", "target": entries[1].target, "name": entries[1].name, "item_id": entries[1].item_id},
        {"source": "", "target": entries[1].target, "name": entries[1].name, "item_id": entries[1].item_id},
    ]

    with baseten_sandbox.BasetenSandboxVerifier(api_key="k-test", name="sbx-parity") as sbv:
        assert sbv.python_version is not None and sbv.python_version.startswith("3.12.")
        assert sbv.verify_batch([]) == []
        remote_results = sbv.verify_batch(cases)

    assert deleted == ["sbx-parity"]
    assert sbv.deleted is True
    stats = sbv.stats()
    assert stats["items_verified"] == 4
    assert stats["batches"] == 1
    assert stats["deleted"] is True

    expected_results = [
        verifier.verify(
            c["source"],
            verifier.find_function(verifier.compile_source(c["target"], filename=f"<{c['item_id']}>"), c["name"]),
            c["name"],
        )
        for c in cases
    ]
    assert remote_results == expected_results
    assert remote_results[0].ok is True
    assert remote_results[1].kind == "instructions"
    assert remote_results[2].kind == "syntax"
    assert remote_results[3].kind == "missing_function"


def test_sandbox_verifier_rejects_non_312_python_and_cleans_up(tmp_path, monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(
        baseten_sandbox, "_http_request", _local_sandbox_http(tmp_path, deleted, python_override="3.13.2")
    )
    with (
        pytest.raises(RuntimeError, match="CPython 3.12"),
        baseten_sandbox.BasetenSandboxVerifier(api_key="k-test", name="sbx-badpy"),
    ):
        pass
    assert deleted == ["sbx-badpy"]


def test_sandbox_verifier_deletes_on_caller_exception(tmp_path, monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(baseten_sandbox, "_http_request", _local_sandbox_http(tmp_path, deleted))
    with (
        pytest.raises(ValueError, match="boom"),
        baseten_sandbox.BasetenSandboxVerifier(api_key="k-test", name="sbx-err"),
    ):
        raise ValueError("boom")
    assert deleted == ["sbx-err"]


def test_sandbox_verifier_chunks_and_stages_large_payloads(tmp_path, monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(baseten_sandbox, "_http_request", _local_sandbox_http(tmp_path, deleted))
    monkeypatch.setattr(baseten_sandbox, "MAX_INLINE_B64", 120)
    monkeypatch.setattr(baseten_sandbox, "FILE_CHUNK_B64", 80)

    entries = _sample_items()
    cases = [
        {"source": entry.target, "target": entry.target, "name": entry.name, "item_id": entry.item_id}
        for entry in entries
    ]
    with baseten_sandbox.BasetenSandboxVerifier(api_key="k-test", name="sbx-chunk") as sbv:
        results = sbv.verify_batch(cases)
        assert sbv.chunks >= len(cases)
    assert [r.ok for r in results] == [True, True]
    assert deleted == ["sbx-chunk"]


def test_eval_run_once_with_batch_verifier_single_and_multi_turn():
    entries = _sample_items()
    seen_batches: list[list[dict]] = []

    class FakeBatchVerifier:
        def verify_batch(self, cases: list[dict]) -> list[verifier.Result]:
            seen_batches.append(cases)
            return [
                verifier.verify(
                    c["source"],
                    verifier.find_function(
                        verifier.compile_source(c["target"], filename=f"<{c['item_id']}>"), c["name"]
                    ),
                    c["name"],
                )
                for c in cases
            ]

    trajectories: list[dict] = []
    repair = backends.build_backend("dummy:repair", backends.examples_from_items(entries))
    args = SimpleNamespace(turns=3, max_new_tokens=200, temperature=0.0, general_check=False, budget_minutes=120.0)
    run = decompile_eval.run_once(
        repair,
        entries,
        0,
        args,
        batch_verifier=FakeBatchVerifier(),
        trajectory_writer=trajectories.append,
        split_label="eval",
    )
    assert len(seen_batches) == 2
    assert len(seen_batches[0]) == len(entries)
    assert len(seen_batches[1]) == len(entries)
    assert run["metrics"][decompile_eval.FIRST_TURN] == 0.0
    assert run["metrics"][decompile_eval.ALL_TURNS] == 1.0
    assert run["solved_by_turn"] == {"1": 0, "2": len(entries), "3": len(entries)}
    assert len(trajectories) == 2 * len(entries)
    assert trajectories[0]["ok"] is False and trajectories[-1]["ok"] is True


def test_openai_backend_tracks_baseten_usage_and_empty_reasoning_content(monkeypatch):
    monkeypatch.delenv(backends.LEDGER_VARIABLE, raising=False)
    responses = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "def f():\n    return 1", "reasoning_content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 120,
                    "total_tokens": 620,
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 90},
                },
            },
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": None, "reasoning_content": "still thinking..."},
                    }
                ],
                "usage": {
                    "prompt_tokens": 700,
                    "completion_tokens": 2048,
                    "total_tokens": 2748,
                    "completion_tokens_details": {"reasoning_tokens": 2048},
                },
            },
        ]
    )

    def fake_urlopen(request, timeout=None):
        return io.BytesIO(json.dumps(next(responses)).encode())

    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen)
    backend = backends.OpenAICompatibleBackend("openai/gpt-oss-120b", "https://inference.baseten.co/v1", concurrency=1)
    outputs = backend.complete([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]], 2048, 0.0)
    assert outputs == ["def f():\n    return 1", ""]
    assert backend.usage_summary() == {
        "requests": 2,
        "prompt_tokens": 1200,
        "completion_tokens": 2168,
        "cached_tokens": 64,
        "reasoning_tokens": 2138,
        "total_tokens": 3368,
        "reported_cost_usd": 0.0,
        "length_truncated": 1,
        "empty_content": 1,
    }


def test_sandbox_verifier_lazy_boot_and_idle_expiry_recovery(tmp_path, monkeypatch):
    deleted: list[str] = []
    base_http = _local_sandbox_http(tmp_path, deleted)
    fail_once = {"armed": True}

    def flaky_http(method, url, *, auth_header, body=None, timeout_s=60.0):
        if (
            method == "POST"
            and url == "https://sbx.local.invalid/process"
            and fail_once["armed"]
            and "run_batch.py" in body["command"]
        ):
            fail_once["armed"] = False
            return 404, {"error": "sandbox expired"}, ""
        return base_http(method, url, auth_header=auth_header, body=body, timeout_s=timeout_s)

    monkeypatch.setattr(baseten_sandbox, "_http_request", flaky_http)
    entries = _sample_items()
    cases = [{"source": entries[0].target, "target": entries[0].target, "name": entries[0].name, "item_id": entries[0].item_id}]
    with baseten_sandbox.BasetenSandboxVerifier(api_key="k-test", name="sbx-lazy", lazy=True) as sbv:
        assert sbv.sandboxes_created == 0
        results = sbv.verify_batch(cases)
        assert sbv.sandboxes_created == 2
        assert results[0].ok is True
    assert len(deleted) == 2
    assert sbv.deleted is True


def test_gzip_b64_roundtrip_helper():
    encoded = baseten_sandbox._gzip_b64([{"a": 1}])
    assert json.loads(gzip.decompress(base64.b64decode(encoded)).decode("utf-8")) == [{"a": 1}]
