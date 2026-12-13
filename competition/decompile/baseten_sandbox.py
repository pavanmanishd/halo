"""Isolated Baseten microVM backend for CPython 3.12 bytecode verification.

Decompiling bytecode produces arbitrary untrusted model-generated Python source. Compiling and recursively
inspecting untrusted code objects inside an ephemeral Baseten Sandbox microVM isolates the host node while
pinning verification to CPython 3.12 regardless of the host interpreter version.

Uses Baseten's Sandbox Management API (``POST /v1/token`` -> ``/v1/sandboxes/instances``) and Execution Runtime
API (``POST {sandbox_url}/process``) with ``TTL_IDLE=5m``, ``TTL_MAX_AGE=30m``, and guaranteed ``DELETE`` on exit.
"""

from __future__ import annotations

import base64
import configparser
import gzip
import json
import os
import shlex
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import verifier

API_BASE = "https://api.baseten.co"
DEFAULT_IMAGE = "baseten/py-app:latest"
DEFAULT_CPU = 2
DEFAULT_MEMORY_MB = 4096
DEFAULT_TTL_IDLE = "5m"
DEFAULT_TTL_MAX_AGE = "30m"
DEFAULT_REMOTE_NAME = "baseten"
REQUIRED_PYTHON = (3, 12)
TOKEN_REFRESH_INTERVAL_S = 90 * 60
TERMINAL_SANDBOX_STATUSES = {"FAILED", "TERMINATED", "DELETING", "DEACTIVATED"}
RETRY_HTTP_CODES = {429, 502, 503, 504}
MAX_INLINE_B64 = 48 * 1024
FILE_CHUNK_B64 = 32 * 1024

_BOOT_START = "<<<DECOMPILE_BOOT_START>>>"
_BOOT_END = "<<<DECOMPILE_BOOT_END>>>"
_VERIFY_START = "<<<DECOMPILE_VERIFY_START>>>"
_VERIFY_END = "<<<DECOMPILE_VERIFY_END>>>"
_REMOTE_DIR = "/tmp/decompile_verifier"

_REMOTE_RUNNER = f"""\
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, {_REMOTE_DIR!r})
import verifier


def main() -> None:
    if sys.version_info[:2] != {REQUIRED_PYTHON!r}:
        raise SystemExit(
            f"expected CPython {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}, "
            f"got {{sys.version.split()[0]}}"
        )
    if len(sys.argv) >= 2:
        raw = gzip.decompress(Path(sys.argv[1]).read_bytes())
    else:
        raw = gzip.decompress(sys.stdin.buffer.read())
    cases = json.loads(raw.decode("utf-8"))
    results = []
    for case in cases:
        item_id = str(case.get("item_id") or case["name"])
        max_seconds = float(case.get("max_seconds", verifier.DEFAULT_MAX_SECONDS))
        max_bytes = int(case.get("max_bytes", verifier.DEFAULT_MAX_BYTES))
        module = verifier.compile_source(case["target"], filename=f"<{{item_id}}>")
        original = verifier.find_function(module, case["name"])
        result = verifier.verify(
            case["source"],
            original,
            case["name"],
            max_seconds=max_seconds,
            max_bytes=max_bytes,
        )
        results.append(result.to_dict())
    print({_VERIFY_START!r})
    print(json.dumps(results))
    print({_VERIFY_END!r})


if __name__ == "__main__":
    main()
"""


def resolve_api_key(
    api_key_env: str = "BASETEN_API_KEY",
    *,
    remote_name: str = DEFAULT_REMOTE_NAME,
    trussrc_path: Path | None = None,
) -> str:
    """Resolve Baseten API key from environment variable or ``~/.trussrc`` without ever printing it."""
    for env_name in (api_key_env, "BASETEN_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    path = trussrc_path or (Path.home() / ".trussrc")
    try:
        if path.is_file():
            cfg = configparser.ConfigParser()
            cfg.read(path, encoding="utf-8")
            for section in (remote_name, *cfg.sections()):
                if cfg.has_option(section, "api_key"):
                    val = cfg.get(section, "api_key").strip()
                    if val:
                        return val
    except OSError:
        pass
    raise RuntimeError(
        f"Baseten API key missing: set {api_key_env} / BASETEN_API_KEY or configure ~/.trussrc [{remote_name}]"
    )


def _http_request(
    method: str,
    url: str,
    *,
    auth_header: str,
    body: dict[str, Any] | None = None,
    timeout_s: float = 60.0,
) -> tuple[int, Any, str]:
    headers = {
        "Authorization": auth_header,
        "Accept": "application/json, text/plain;q=0.9, */*;q=0.8",
    }
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {"error": exc.reason}
        except json.JSONDecodeError:
            parsed = {"error": raw or str(exc.reason)}
        return exc.code, parsed, raw


def _extract_logs_text(parsed: Any, raw: str) -> str:
    if isinstance(parsed, dict):
        if isinstance(parsed.get("logs"), str):
            return parsed["logs"]
        out = parsed.get("stdout") or ""
        err = parsed.get("stderr") or ""
        if out or err:
            return f"{out}{err}"
        return ""
    if isinstance(parsed, str):
        return parsed
    return raw


def _extract_marked_json(text: str, start_marker: str, end_marker: str) -> Any:
    start = text.find(start_marker)
    if start == -1:
        raise RuntimeError(f"missing {start_marker} in sandbox output: {text[:400]!r}")
    start += len(start_marker)
    end = text.find(end_marker, start)
    if end == -1:
        raise RuntimeError(f"missing {end_marker} in sandbox output: {text[start : start + 400]!r}")
    payload = text[start:end].strip()
    return json.loads(payload)


def _gzip_b64(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(gzip.compress(raw)).decode("ascii")


class SandboxClient:
    """Thin client for Baseten's Sandbox Management API and per-sandbox Execution Runtime API."""

    def __init__(self, api_key: str, *, api_base: str = API_BASE) -> None:
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._token: str | None = None
        self._token_minted_at: float = 0.0

    def token(self, *, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if (
            not force_refresh
            and self._token is not None
            and (now - self._token_minted_at) < TOKEN_REFRESH_INTERVAL_S
        ):
            return self._token
        code, parsed, raw = _http_request(
            "POST",
            f"{self._api_base}/v1/token",
            auth_header=f"Api-Key {self._api_key}",
            body={"scopes": ["sandboxes"]},
            timeout_s=30.0,
        )
        if code >= 400 or not isinstance(parsed, dict) or not parsed.get("token"):
            raise RuntimeError(f"POST /v1/token failed (HTTP {code}): {str(parsed or raw)[:300]}")
        self._token = str(parsed["token"])
        self._token_minted_at = now
        return self._token

    def _authed(
        self,
        method: str,
        url: str,
        *,
        body: dict[str, Any] | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[int, Any, str]:
        tok = self.token()
        code, parsed, raw = _http_request(method, url, auth_header=f"Bearer {tok}", body=body, timeout_s=timeout_s)
        if code == 401:
            tok = self.token(force_refresh=True)
            code, parsed, raw = _http_request(
                method, url, auth_header=f"Bearer {tok}", body=body, timeout_s=timeout_s
            )
        return code, parsed, raw

    def mgmt(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[int, Any, str]:
        return self._authed(method, f"{self._api_base}{path}", body=body, timeout_s=timeout_s)

    def runtime(
        self,
        sandbox_url: str,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        timeout_s: float = 120.0,
    ) -> tuple[int, Any, str]:
        return self._authed(method, f"{sandbox_url.rstrip('/')}{path}", body=body, timeout_s=timeout_s)

    def create_sandbox(
        self,
        *,
        name: str,
        image: str,
        cpu: int,
        memory: int,
        ttl_idle: str,
        ttl_max_age: str,
        region: str | None = None,
        labels: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "image": image,
            "cpu": cpu,
            "memory": memory,
            "lifecycle": {
                "expiration_policies": [
                    {"action": "DELETE", "type": "TTL_IDLE", "value": ttl_idle},
                    {"action": "DELETE", "type": "TTL_MAX_AGE", "value": ttl_max_age},
                ],
            },
        }
        if region:
            payload["region"] = region
        if labels:
            payload["labels"] = labels
        code, parsed, raw = self.mgmt("POST", "/v1/sandboxes/instances", body=payload, timeout_s=60.0)
        if code >= 400 or not isinstance(parsed, dict):
            raise RuntimeError(f"POST /v1/sandboxes/instances failed (HTTP {code}): {str(parsed or raw)[:300]}")
        return parsed

    def get_sandbox(self, name: str) -> dict[str, Any]:
        qname = urllib.parse.quote(name, safe="")
        code, parsed, raw = self.mgmt("GET", f"/v1/sandboxes/instances/{qname}", timeout_s=30.0)
        if code >= 400 or not isinstance(parsed, dict):
            raise RuntimeError(f"GET /v1/sandboxes/instances/{name} failed (HTTP {code}): {str(parsed or raw)[:300]}")
        return parsed

    def wait_until_deployed(self, name: str, *, timeout_s: float = 180.0, poll_s: float = 1.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            info = self.get_sandbox(name)
            status = str(info.get("status") or "UNKNOWN").upper()
            if status == "DEPLOYED":
                return info
            if status in TERMINAL_SANDBOX_STATUSES:
                raise RuntimeError(f"sandbox {name} entered terminal status {status}")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"timed out waiting for sandbox {name} to deploy (last status={status})")
            time.sleep(poll_s)

    def delete_sandbox(self, name: str, *, retries: int = 3) -> bool:
        qname = urllib.parse.quote(name, safe="")
        for attempt in range(retries):
            try:
                code, _parsed, _raw = self.mgmt("DELETE", f"/v1/sandboxes/instances/{qname}", timeout_s=30.0)
                if code < 400 or code == 404:
                    return True
            except Exception:
                pass
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
        return False

    def run_process(
        self,
        sandbox_url: str,
        *,
        proc_name: str,
        command: str,
        working_dir: str = "/",
        timeout_s: float = 120.0,
    ) -> tuple[int, str, Any]:
        payload = {
            "name": proc_name,
            "command": command,
            "workingDir": working_dir,
            "waitForCompletion": True,
            "timeout": int(timeout_s * 1000),
        }
        last_code = 0
        last_err = ""
        for attempt in range(3):
            code, parsed, raw = self.runtime(
                sandbox_url,
                "POST",
                "/process",
                body=payload,
                timeout_s=max(60.0, timeout_s + 30.0),
            )
            if code < 400:
                text = _extract_logs_text(parsed, raw)
                exit_code = parsed.get("exitCode") if isinstance(parsed, dict) else None
                return (int(exit_code) if isinstance(exit_code, int) else 0), text, parsed
            last_code, last_err = code, str(parsed or raw)[:300]
            if code not in RETRY_HTTP_CODES or attempt == 2:
                break
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"POST {sandbox_url}/process failed (HTTP {last_code}): {last_err}")


class BasetenSandboxVerifier:
    """Context manager that verifies bytecode equivalence inside an isolated CPython 3.12 Baseten microVM."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "BASETEN_API_KEY",
        image: str = DEFAULT_IMAGE,
        cpu: int = DEFAULT_CPU,
        memory_mb: int = DEFAULT_MEMORY_MB,
        ttl_idle: str = DEFAULT_TTL_IDLE,
        ttl_max_age: str = DEFAULT_TTL_MAX_AGE,
        region: str | None = None,
        name: str | None = None,
        lazy: bool = False,
        boot_timeout_s: float = 180.0,
        process_timeout_s: float = 120.0,
        client: SandboxClient | None = None,
        decompile_dir: Path | None = None,
    ) -> None:
        if not (1 <= cpu <= 32):
            raise ValueError(f"cpu must be in 1..32, got {cpu}")
        min_mem, max_mem = cpu * 1024, cpu * 8192
        if not (min_mem <= memory_mb <= max_mem):
            raise ValueError(f"memory_mb {memory_mb} outside {min_mem}..{max_mem} for cpu={cpu}")
        self._api_key = api_key
        self._api_key_env = api_key_env
        self._client = client
        self.image = image
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.ttl_idle = ttl_idle
        self.ttl_max_age = ttl_max_age
        self.region = region
        self._requested_name = name
        self.lazy = lazy
        self.boot_timeout_s = boot_timeout_s
        self.process_timeout_s = process_timeout_s
        self._decompile_dir = decompile_dir or Path(__file__).resolve().parent

        self.sandbox_name: str | None = None
        self.sandbox_url: str | None = None
        self.python_version: str | None = None
        self.python_executable: str = "python3.12"
        self.boot_seconds: float = 0.0
        self.sandboxes_created: int = 0
        self.batches: int = 0
        self.chunks: int = 0
        self.items_verified: int = 0
        self.verify_seconds: float = 0.0
        self.deleted: bool = False
        self._entered: bool = False
        self._closed: bool = False

    def _get_client(self) -> SandboxClient:
        if self._client is None:
            key = self._api_key or resolve_api_key(self._api_key_env)
            self._client = SandboxClient(key)
        return self._client

    def _ship_verifier_bundle(self) -> dict[str, str]:
        listing_src = (self._decompile_dir / "listing.py").read_text(encoding="utf-8")
        verifier_src = (self._decompile_dir / "verifier.py").read_text(encoding="utf-8")
        return {
            "listing.py": listing_src,
            "verifier.py": verifier_src,
            "run_batch.py": _REMOTE_RUNNER,
        }

    def _bootstrap(self, client: SandboxClient, sandbox_url: str) -> None:
        bundle_b64 = _gzip_b64(self._ship_verifier_bundle())
        script = (
            "set -euo pipefail\n"
            "PY=$(command -v python3.12 || command -v python3)\n"
            'if [ -z "$PY" ]; then echo "no python3 interpreter found" >&2; exit 2; fi\n'
            f'mkdir -p {shlex.quote(_REMOTE_DIR)}\n'
            f'"$PY" - <<\'PYEOF\'\n'
            "import base64, gzip, json, sys\n"
            "from pathlib import Path\n"
            f"if sys.version_info[:2] != {REQUIRED_PYTHON!r}:\n"
            '    print(f"Python version mismatch: {sys.version.split()[0]}", file=sys.stderr)\n'
            "    sys.exit(3)\n"
            f"files = json.loads(gzip.decompress(base64.b64decode({bundle_b64!r})).decode('utf-8'))\n"
            f"root = Path({_REMOTE_DIR!r})\n"
            "for rel, text in files.items():\n"
            "    (root / rel).write_text(text, encoding='utf-8')\n"
            f"print({_BOOT_START!r})\n"
            'print(json.dumps({"python_version": sys.version.split()[0], "executable": sys.executable}))\n'
            f"print({_BOOT_END!r})\n"
            "PYEOF\n"
        )
        rc, text, _parsed = client.run_process(
            sandbox_url,
            proc_name=f"boot-{uuid.uuid4().hex[:8]}",
            command=script,
            timeout_s=min(60.0, self.process_timeout_s),
        )
        if rc != 0:
            if rc == 3 or "Python version mismatch" in text:
                raise RuntimeError(
                    f"Baseten sandbox {self.image!r} does not run CPython "
                    f"{REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}: {text.strip()[:240]}"
                )
            raise RuntimeError(f"failed to bootstrap verifier in Baseten sandbox (exit {rc}): {text.strip()[:300]}")
        info = _extract_marked_json(text, _BOOT_START, _BOOT_END)
        version = str(info.get("python_version") or "")
        parts = version.split(".")
        if len(parts) < 2 or (int(parts[0]), int(parts[1])) != REQUIRED_PYTHON:
            raise RuntimeError(
                f"Baseten sandbox {self.image!r} reported Python {version!r}, expected "
                f"{REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}"
            )
        self.python_version = version
        self.python_executable = str(info.get("executable") or "python3.12")

    def _boot_sandbox(self) -> None:
        client = self._get_client()
        started = time.monotonic()
        if self.sandbox_name is not None:
            client.delete_sandbox(self.sandbox_name)
            self.sandbox_name = None
            self.sandbox_url = None
        if self._requested_name and self.sandboxes_created == 0:
            sbx_name = self._requested_name
        else:
            sbx_name = f"decompile-v-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        sbx = client.create_sandbox(
            name=sbx_name,
            image=self.image,
            cpu=self.cpu,
            memory=self.memory_mb,
            ttl_idle=self.ttl_idle,
            ttl_max_age=self.ttl_max_age,
            region=self.region,
            labels={"tool": "decompile-verifier"},
        )
        self.sandbox_name = str(sbx["name"])
        self.sandbox_url = str(sbx["url"])
        self.sandboxes_created += 1
        self.deleted = False
        status = str(sbx.get("status") or "").upper()
        if status != "DEPLOYED":
            sbx = client.wait_until_deployed(self.sandbox_name, timeout_s=self.boot_timeout_s)
            self.sandbox_url = str(sbx["url"])
        self._bootstrap(client, self.sandbox_url)
        self.boot_seconds += time.monotonic() - started

    def __enter__(self) -> BasetenSandboxVerifier:
        self._entered = True
        self._get_client()
        if self.lazy:
            return self
        try:
            self._boot_sandbox()
            return self
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Delete the ephemeral Baseten microVM; safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        if self.sandbox_name is not None and self._client is not None:
            self.deleted = self._client.delete_sandbox(self.sandbox_name)
        elif self.sandboxes_created == 0:
            self.deleted = True

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _run_inline_chunk(self, b64_payload: str) -> list[verifier.Result]:
        if self.sandbox_url is None or self._client is None:
            raise RuntimeError("BasetenSandboxVerifier must be entered as a context manager before verify_batch()")
        py = shlex.quote(self.python_executable)
        runner = shlex.quote(f"{_REMOTE_DIR}/run_batch.py")
        cmd = (
            "set -euo pipefail\n"
            f"base64 -d <<'B64EOF' | {py} {runner}\n"
            f"{b64_payload}\n"
            "B64EOF\n"
        )
        rc, text, _parsed = self._client.run_process(
            self.sandbox_url,
            proc_name=f"vfy-{uuid.uuid4().hex[:8]}",
            command=cmd,
            timeout_s=self.process_timeout_s,
        )
        if rc != 0:
            raise RuntimeError(f"remote verifier exited {rc}: {text.strip()[:400]}")
        raw_results = _extract_marked_json(text, _VERIFY_START, _VERIFY_END)
        return [
            verifier.Result(bool(item["ok"]), str(item["kind"]), str(item["feedback"]))
            for item in raw_results
        ]

    def _run_staged_chunk(self, b64_payload: str) -> list[verifier.Result]:
        if self.sandbox_url is None or self._client is None:
            raise RuntimeError("BasetenSandboxVerifier must be entered as a context manager before verify_batch()")
        tag = uuid.uuid4().hex[:8]
        b64_path = f"{_REMOTE_DIR}/batch-{tag}.b64"
        gz_path = f"{_REMOTE_DIR}/batch-{tag}.gz"
        qb64, qgz = shlex.quote(b64_path), shlex.quote(gz_path)
        for index, start in enumerate(range(0, len(b64_payload), FILE_CHUNK_B64)):
            piece = b64_payload[start : start + FILE_CHUNK_B64]
            redir = ">" if index == 0 else ">>"
            write_cmd = f"set -euo pipefail\ncat {redir} {qb64} <<'B64EOF'\n{piece}\nB64EOF\n"
            rc, text, _parsed = self._client.run_process(
                self.sandbox_url,
                proc_name=f"stage-{tag}-{index}",
                command=write_cmd,
                timeout_s=60.0,
            )
            if rc != 0:
                raise RuntimeError(f"failed staging payload chunk {index} (exit {rc}): {text.strip()[:300]}")
        py = shlex.quote(self.python_executable)
        runner = shlex.quote(f"{_REMOTE_DIR}/run_batch.py")
        run_cmd = (
            "set -euo pipefail\n"
            f'trap "rm -f {qb64} {qgz}" EXIT\n'
            f"tr -d '\\n' < {qb64} | base64 -d > {qgz}\n"
            f"{py} {runner} {qgz}\n"
        )
        rc, text, _parsed = self._client.run_process(
            self.sandbox_url,
            proc_name=f"vfy-{tag}",
            command=run_cmd,
            timeout_s=self.process_timeout_s,
        )
        if rc != 0:
            raise RuntimeError(f"remote staged verifier exited {rc}: {text.strip()[:400]}")
        raw_results = _extract_marked_json(text, _VERIFY_START, _VERIFY_END)
        return [
            verifier.Result(bool(item["ok"]), str(item["kind"]), str(item["feedback"]))
            for item in raw_results
        ]

    def _split_chunks(self, cases: list[dict[str, Any]]) -> list[tuple[int, str]]:
        b64 = _gzip_b64(cases)
        if len(b64) <= MAX_INLINE_B64 or len(cases) == 1:
            return [(len(cases), b64)]
        mid = len(cases) // 2
        return [*self._split_chunks(cases[:mid]), *self._split_chunks(cases[mid:])]

    def _run_chunk_with_recovery(self, b64_payload: str) -> list[verifier.Result]:
        if self.sandbox_url is None:
            self._boot_sandbox()
        run_fn = self._run_inline_chunk if len(b64_payload) <= MAX_INLINE_B64 else self._run_staged_chunk
        try:
            return run_fn(b64_payload)
        except (RuntimeError, urllib.error.URLError, TimeoutError, OSError) as exc:
            msg = str(exc)
            recoverable = isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)) or any(
                code in msg for code in ("HTTP 404", "HTTP 410", "HTTP 502", "HTTP 503", "HTTP 504")
            )
            if not recoverable:
                raise
            self._boot_sandbox()
            return run_fn(b64_payload)

    def verify_batch(self, cases: list[dict[str, Any]]) -> list[verifier.Result]:
        """Verify a batch of ``{source, target, name, item_id}`` dicts inside the isolated CPython 3.12 microVM."""
        if not cases:
            return []
        if not self._entered or self._closed:
            raise RuntimeError("BasetenSandboxVerifier must be entered as a context manager before verify_batch()")
        normalized = [
            {
                "source": str(case["source"]),
                "target": str(case["target"]),
                "name": str(case["name"]),
                "item_id": str(case.get("item_id") or case["name"]),
                **(
                    {"max_seconds": float(case["max_seconds"])}
                    if "max_seconds" in case and case["max_seconds"] is not None
                    else {}
                ),
                **(
                    {"max_bytes": int(case["max_bytes"])}
                    if "max_bytes" in case and case["max_bytes"] is not None
                    else {}
                ),
            }
            for case in cases
        ]
        started = time.monotonic()
        chunks = self._split_chunks(normalized)
        results: list[verifier.Result] = []
        for expected_count, b64_payload in chunks:
            chunk_results = self._run_chunk_with_recovery(b64_payload)
            if len(chunk_results) != expected_count:
                raise RuntimeError(
                    f"remote verifier returned {len(chunk_results)} results for {expected_count} cases"
                )
            results.extend(chunk_results)
        self.batches += 1
        self.chunks += len(chunks)
        self.items_verified += len(results)
        self.verify_seconds += time.monotonic() - started
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "sandbox_name": self.sandbox_name,
            "sandboxes_created": self.sandboxes_created,
            "image": self.image,
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
            "ttl_idle": self.ttl_idle,
            "ttl_max_age": self.ttl_max_age,
            "python_version": self.python_version,
            "boot_seconds": round(self.boot_seconds, 3),
            "batches": self.batches,
            "chunks": self.chunks,
            "items_verified": self.items_verified,
            "verify_seconds": round(self.verify_seconds, 3),
            "deleted": self.deleted,
        }
