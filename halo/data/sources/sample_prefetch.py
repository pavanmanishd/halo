"""A local parquet sample's read started before the bake's tokenizer load, so the two loads inside a bake's clock overlap
instead of adding up. Only a lone local ``.parquet`` input arms it: every other source loads through its own backend,
which the reader does not own."""

import logging
import os
import threading

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.native_parquet import read_parquet_string_column

logger = logging.getLogger(__name__)

# The unmodified PyArrow reader; tests monkeypatching ``pq.read_table`` stay on the PyArrow path.
_PYARROW_READ_TABLE = pq.read_table
# Small files have a single page where PyArrow already finishes in sub-millisecond time.
_NATIVE_PARQUET_MIN_BYTES = 65536

# The input the parsed arguments named, and the one read of it the first load starts.
_armed: "SampleRead | None" = None
_arm_lock = threading.Lock()

# Long enough for a cold read of a sample on a loaded host; a reader that never reports in reads the file itself.
_ENTERED_TIMEOUT_S = 30.0


class SampleRead:
    """One local parquet input's read: started once, then either adopted by the load that wants the rows or dropped."""

    def __init__(self, path: str, columns: list[str] | None, num_proc: int | None = None) -> None:
        self.path = os.path.abspath(path)
        self.columns = columns
        self.num_proc = num_proc
        self._stat: os.stat_result | None = None
        self._table: pa.Table | None = None
        self._error: BaseException | None = None
        self._entered = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, columns: list[str] | None = None, *, num_proc: int | None = None) -> bool:
        """Whether this call started the read; a second call joins the first without mutating in-flight state."""
        with _arm_lock:
            if self._thread is not None:
                return False
            if not os.path.isfile(self.path):
                return False
            if columns is not None:
                self.columns = _readable_columns(self.path, columns)
            if num_proc is not None:
                self.num_proc = num_proc
            self._thread = threading.Thread(target=self._read, name="sample-read", daemon=True)
            self._thread.start()
        return True

    def _read(self) -> None:
        try:
            self._stat = os.stat(self.path)
            self._entered.set()
            if (
                pq.read_table is _PYARROW_READ_TABLE
                and self.columns is not None
                and len(self.columns) == 1
                and self._stat.st_size >= _NATIVE_PARQUET_MIN_BYTES
            ):
                fast = read_parquet_string_column(self.path, self.columns[0], num_proc=self.num_proc)
                if fast is not None:
                    self._table = fast
                    return
            self._table = pq.read_table(self.path, columns=self.columns, use_threads=True, memory_map=True)
        except BaseException as exc:
            self._error = exc
        finally:
            self._done.set()

    def wait_entered(self) -> None:
        """The read is inside Arrow's C++, which releases the GIL: a Python-bound load started now overlaps it."""
        self._entered.wait(_ENTERED_TIMEOUT_S)

    def table(self) -> pa.Table | None:
        """The read table, or None when the read has not started, failed, or the file changed under it."""
        if self._thread is None:
            return None
        self._done.wait()
        if self._error is not None or self._table is None:
            return None
        stat = os.stat(self.path)
        if (stat.st_size, stat.st_mtime_ns) != (self._stat.st_size, self._stat.st_mtime_ns):
            logger.debug("The sample at %s changed while it was read: reading it again", self.path)
            return None
        return self._table


def arm_sample_read(input_path: str) -> None:
    """Records a lone local parquet input for the next tokenizer load to read on a thread; any other input clears it, and
    a second arm of the same path keeps the read already started for it."""
    global _armed
    if not input_path.lower().endswith(".parquet"):
        _armed = None
        return
    if _armed is None or _armed.path != os.path.abspath(input_path):
        _armed = SampleRead(input_path, None)


def start_sample_read(columns: list[str] | None = None, *, num_proc: int | None = None) -> None:
    """Starts the armed read over the columns a bake consumes and waits until it is inside Arrow, so the load that calls
    this overlaps it. ``columns`` narrows the read to what the bake reads; a column the file lacks, or a read that never
    starts, leaves the input load to read the file itself."""
    if _armed is None:
        return
    if _armed.start(columns, num_proc=num_proc):
        _armed.wait_entered()


def take_sample_read(path: str) -> pa.Table | None:
    """The armed read's table when it is ``path``'s, else None: the caller reads the file itself."""
    if _armed is None or _armed.path != os.path.abspath(path):
        return None
    return _armed.table()


def _readable_columns(path: str, columns: list[str]) -> list[str] | None:
    """``columns`` when the file carries all of them, else None for its every column: a missing one is the input
    load's refusal to raise, not a reader's."""
    try:
        names = set(pq.ParquetFile(path).schema_arrow.names)
    except OSError:
        return None
    return columns if set(columns) <= names else None
