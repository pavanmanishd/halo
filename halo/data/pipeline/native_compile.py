"""On-the-fly C11 shared library compilation and zero-copy PyArrow foreign-buffer wrapping."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa

logger = logging.getLogger(__name__)


def _native_arch_flag() -> str:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "-mcpu=native"
    return "-march=native"


def _native_opt_flags() -> list[str]:
    flags = ["-O3", _native_arch_flag(), "-fno-asynchronous-unwind-tables", "-pipe"]
    if platform.system() == "Linux":
        flags.append("-fno-semantic-interposition")
    return flags


def _native_link_flags() -> list[str]:
    flags = ["-shared", "-pthread"]
    if platform.system() == "Linux":
        flags.append("-Wl,-O0")
    return flags


def _dlopen_so(so_path: str) -> ctypes.CDLL:
    try:
        return ctypes.CDLL(so_path)
    except OSError:
        if not hasattr(os, "memfd_create"):
            raise
        with open(so_path, "rb") as handle:
            payload = handle.read()
        mfd = os.memfd_create("halo_native", os.MFD_CLOEXEC)
        try:
            os.write(mfd, payload)
            return ctypes.CDLL(f"/proc/self/fd/{mfd}")
        finally:
            os.close(mfd)


def _compile_objects(compiler: str, opt_flags: list[str], c_paths: list[str], tmpdir: str) -> list[str] | None:
    def _compile_one(c_path: str) -> tuple[str, int, str]:
        o_path = os.path.join(tmpdir, f"{os.path.basename(c_path)}.o")
        cmd = [compiler, *opt_flags, "-fPIC", "-pthread", "-I", tmpdir, "-c", c_path, "-o", o_path]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return o_path, result.returncode, result.stderr

    if len(c_paths) == 1:
        o_path, rc, err = _compile_one(c_paths[0])
        if rc != 0:
            logger.debug("Native C11 compile failed (%s): %s", opt_flags, err[-600:])
            return None
        return [o_path]

    with ThreadPoolExecutor(max_workers=min(len(c_paths), 6)) as pool:
        results = list(pool.map(_compile_one, c_paths))
    for _, rc, err in results:
        if rc != 0:
            logger.debug("Native C11 compile failed (%s): %s", opt_flags, err[-600:])
            return None
    return [o_path for o_path, _, _ in results]


def compile_c_shared_lib(sources: str | Mapping[str, str], prefix: str = "halo-native-") -> ctypes.CDLL | None:
    """Compile one or more C11 translation units into a temporary shared library, dlopen it, and unlink immediately."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        return None
    tmpdir = tempfile.mkdtemp(prefix=prefix)
    try:
        unit_map = {"unit.c": sources} if isinstance(sources, str) else sources
        c_paths = []
        for filename, code in unit_map.items():
            file_path = os.path.join(tmpdir, filename)
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write(code)
            if filename.endswith(".c"):
                c_paths.append(file_path)
        so_path = os.path.join(tmpdir, "libnative.so")
        o_paths = _compile_objects(compiler, _native_opt_flags(), c_paths, tmpdir)
        if o_paths is None:
            o_paths = _compile_objects(compiler, ["-O3"], c_paths, tmpdir)
        if o_paths is None:
            return None
        link_cmd = [compiler, *_native_link_flags(), *o_paths, "-o", so_path]
        result = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            logger.debug("Native C11 link failed: %s", result.stderr[-600:])
            return None
        return _dlopen_so(so_path)
    except OSError:
        return None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class _CBufferOwner:
    """Holds a malloc'd C buffer alive until PyArrow releases the foreign buffer."""

    def __init__(self, ptr: int, free_fn: ctypes._CFuncPtr) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            self._free_fn(ctypes.c_void_p(ptr))


def wrap_foreign_buffer(ptr: int, nbytes: int, free_fn: ctypes._CFuncPtr) -> pa.Buffer:
    """Zero-copy ``pa.Buffer`` backed by a malloc'd C pointer freed on garbage collection."""
    owner = _CBufferOwner(ptr, free_fn)
    return pa.foreign_buffer(ptr, nbytes, base=owner)


def wrap_foreign_array(ptr: int, nbytes: int, free_fn: ctypes._CFuncPtr, dtype: pa.DataType) -> pa.Array:
    """Zero-copy primitive PyArrow array backed by a malloc'd C buffer."""
    buf = wrap_foreign_buffer(ptr, nbytes, free_fn)
    return pa.Array.from_buffers(dtype, nbytes // dtype.byte_width, [None, buf])
