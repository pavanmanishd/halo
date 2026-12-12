"""On-the-fly C11 shared library compilation and zero-copy PyArrow foreign-buffer wrapping."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping

import pyarrow as pa

logger = logging.getLogger(__name__)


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
            c_path = os.path.join(tmpdir, filename)
            with open(c_path, "w", encoding="utf-8") as handle:
                handle.write(code)
            c_paths.append(c_path)
        so_path = os.path.join(tmpdir, "libnative.so")
        cmd = [compiler, "-O2", "-shared", "-fPIC", "-pthread", *c_paths, "-o", so_path]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            logger.debug("Native C11 compile failed: %s", result.stderr[-600:])
            return None
        return ctypes.CDLL(so_path)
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
