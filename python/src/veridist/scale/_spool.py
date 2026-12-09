"""An explicit, opt-in local spool of the projected float64 column for multi-pass fits.

A multi-pass family reads its source several times. That fails for a source that can be
read once (an :class:`~veridist.scale._arrow.ArrowSource` over a reader or a stream
object) and is wasteful when a read is expensive (a Polars plan or a DuckDB query that is
executed again for every pass, remote or slow storage). A *spool* keeps one local copy of
the values the first pass has validated, so that the source is read exactly once and every
later pass reads the copy.

It is never implicit. A fit uses a spool only when the caller passes a
:class:`ScaleSpoolPolicy`; without one, a multi-pass family refuses a source that can be read
only once before it reads anything (``SPOOL_REQUIRED``). A one-pass family reads its
source once and ignores the policy: it does not create a directory or a file.

Layout. The spool is a new private directory, ``veridist-spool-*``, made inside the
directory the policy names (or the system temporary directory, which the policy must
allow explicitly), with permissions for its owner only where the platform supports them.
It holds one Arrow IPC file per partition, named by the partition's position and never by
its identifier, so a partition identifier cannot influence a path. Each file holds the
column ``x``, float64 and without nulls, in record batches of the batches the first pass
read (at most ``max_rows`` rows). The files are created exclusively and mode ``0o600``.
The first pass writes each partition's batches as it reads them, so the source is
read once, in its canonical order. The spool needs ``pyarrow`` (the ``arrow`` extra),
imported on first use.

Reading. Later passes read a file back one record batch at a time and hand it over in
pieces of at most ``max_rows`` rows. The pieces are zero-copy views of a memory-mapped file
where the platform allows it (not on Windows, which cannot delete a file that is still
mapped while a failure unwinds), and of a batch read into memory otherwise. Either way every
read hashes the values it returns.

Integrity. The spool records, for every partition, the row count, the number of record
batches, the size of its largest batch and the SHA-256 of its values as little-endian
binary64 in the order written. Every read verifies the schema, the batch count, that no
batch is larger than the largest written, the row count and the digest.
Any difference, a missing or truncated file included, is ``SPOOL_CHANGED``. The check
completes at the end of the partition, before the partition's last batch is handed over
(the reader raises instead of handing it over), so a pass that read a changed partition
fails and no estimate is returned from it. A digest is an integrity check against accidental change
and a changed file, not authentication.

Budget. ``max_bytes`` bounds the space the spool may use. Every file is charged
``FILE_FRAMING_BYTES`` and every record batch ``8 * rows + BATCH_FRAMING_BYTES``, each of
which is an upper bound on what the Arrow IPC format adds. The charge is checked before the
file is created or the batch is written, and a charge beyond ``max_bytes`` is
``SPOOL_LIMIT_EXCEEDED``, so the files never exceed the budget.

Cleanup. The directory is deleted when the :class:`Spool` context exits, whether the fit
returned, failed or was interrupted (``KeyboardInterrupt`` included): the open handles are
closed first, then the whole directory is removed. A failure to delete is
``SPOOL_UNAVAILABLE``; it is raised only when nothing else is in flight, so that it never
replaces the error or the interrupt that is being handled. No message or attribute holds a
path or a value.

Parallel reads. The first pass of a spooled fit writes the spool, one partition after the
other in canonical order, so it is read serially (``SPOOL_FIRST_PASS``) and a partition that
fails in it is not read again (the source would be asked for it a second time while the
spool holds half of it). Every later pass reads files that exist, and an executor may read
them in parallel: threads share the :class:`Spool` (its handle list is what cleanup closes),
worker processes receive a :class:`SpoolReplay`, a picklable description of the sealed files
that opens and verifies them exactly as the spool does and never writes or deletes. The
fit ends its pool before the spool's directory is deleted.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Any, Final

from veridist.engine.provenance import ScaleSpoolPartitionProvenance, ScaleSpoolProvenance
from veridist.scale._arrow import pyarrow_module
from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode
from veridist.scale._kernels import numpy_module
from veridist.scale._sources import (
    DEFAULT_MAX_ROWS,
    DowngradeReason,
    ExecutorKind,
    Partition,
    Source,
    check_max_rows,
)

DIRECTORY_PREFIX: Final = "veridist-spool-"
"""The name every spool directory starts with."""

FILE_SUFFIX: Final = ".arrow"
FILE_MODE: Final = 0o600
COLUMN_NAME: Final = "x"
VALUE_BYTES: Final = 8
"""Bytes of one float64 value."""

BATCH_FRAMING_BYTES: Final = 256
"""Charged for each record batch beyond its values: an upper bound on its IPC framing."""

FILE_FRAMING_BYTES: Final = 1024
"""Charged for each file: an upper bound on its schema, its footer and its markers."""

MEMORY_MAP: Final = sys.platform != "win32"
"""Whether spool files are memory-mapped when read (see the module documentation)."""

HINT_REQUIRED: Final = (
    "the source can be read only once but this family reads it several times; "
    "pass spool=ScaleSpoolPolicy(...) to keep a local copy"
)
HINT_LIMIT: Final = "the spool would exceed max_bytes; raise max_bytes of the ScaleSpoolPolicy"
HINT_CHANGED: Final = (
    "the spool no longer holds what was written to it; it was changed or damaged"
)
HINT_UNAVAILABLE: Final = (
    "the spool could not be used; check that its directory exists, is writable and has room"
)
HINT_CLEANUP: Final = (
    "the spool could not be fully deleted; remove the veridist-spool-* directories "
    "left in the spool directory"
)

_CREATE_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)


def batch_cost(rows: int) -> int:
    """The bytes a record batch of ``rows`` values is charged against ``max_bytes``."""

    return rows * VALUE_BYTES + BATCH_FRAMING_BYTES


@dataclass(frozen=True, slots=True, kw_only=True)
class ScaleSpoolPolicy:
    """The caller's explicit request for a local spool, and its limits.

    ``max_bytes`` is the budget (a built-in integer of at least one). ``directory`` is an
    existing directory the spool's private directory is made in; it is not created. With
    no ``directory``, ``allow_system_temp=True`` lets the spool use the system temporary
    directory instead, and without that flag a missing directory is refused: a spool never
    chooses where to write on its own.
    """

    max_bytes: int
    directory: str | os.PathLike[str] | None = None
    allow_system_temp: bool = False

    def __post_init__(self) -> None:
        """Guard the policy: a built-in ``max_bytes`` of at least one, and a location.

        ``TypeError`` for a ``max_bytes`` that is not a built-in integer, an
        ``allow_system_temp`` that is not a ``bool``, or a ``directory`` that is not a ``str``
        or path-like of ``str``. ``ValueError`` for a ``max_bytes`` below one, for a missing
        directory without ``allow_system_temp``, or for a ``directory`` together with
        ``allow_system_temp`` (the two are alternatives, not a combination).
        """
        if type(self.max_bytes) is not int:
            raise TypeError("max_bytes must be a built-in integer")
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        if type(self.allow_system_temp) is not bool:
            raise TypeError("allow_system_temp must be a bool")
        if self.directory is None:
            if not self.allow_system_temp:
                raise ValueError("a spool needs a directory, or allow_system_temp=True")
        else:
            if self.allow_system_temp:
                raise ValueError("directory and allow_system_temp cannot both be given")
            if not isinstance(self.directory, str | os.PathLike) or not isinstance(
                os.fspath(self.directory), str
            ):
                raise TypeError("directory must be a str or a path-like object of str")

    def base_directory(self) -> str:
        """The absolute directory the spool's private directory is made in."""

        if self.directory is None:
            return tempfile.gettempdir()
        return os.path.abspath(os.fspath(self.directory))


@dataclass(frozen=True, slots=True)
class _Entry:
    """A partition the spool holds completely."""

    ordinal: int
    path: str
    rows: int
    batches: int
    largest: int
    digest: str


def _refused(code: ScaleSourceErrorCode, hint: str) -> ScaleSourceError:
    """Build the typed ``ScaleSourceError`` for a spool refusal; no message holds a value."""
    return ScaleSourceError(code, hint)


def _hashed(digest: Any, values: Any) -> None:
    """Feed ``values`` to ``digest`` as little-endian binary64, without a copy where possible."""

    digest.update(numpy_module().ascontiguousarray(values, dtype="<f8"))


def spool_schema(pa: Any) -> Any:
    """The schema of every spool file: the one float64 column, without nulls."""

    return pa.schema([pa.field(COLUMN_NAME, pa.float64(), nullable=False)])


def _open_file(pa: Any, path: str) -> tuple[Any, Any]:
    """Open a spool file for reading: its handle and its Arrow file reader."""

    handle = pa.memory_map(path, "r") if MEMORY_MAP else pa.OSFile(path, "rb")
    try:
        return handle, pa.ipc.open_file(handle)
    except BaseException:
        handle.close()
        raise


def _close(handle: Any) -> None:
    """Close a spool file handle (the release used by :class:`SpoolReplay`, which owns no list)."""
    handle.close()


def _replay_entry(
    pa: Any,
    schema: Any,
    entry: _Entry,
    max_rows: int,
    open_reader: Callable[[str], tuple[Any, Any]],
    release: Callable[[Any], None],
) -> Iterator[Any]:
    """Read one sealed partition back in pieces of at most ``max_rows`` rows, verified.

    Every difference from what was written (schema, batch count, a batch larger than the
    largest written, row count, digest, a missing or truncated file) is ``SPOOL_CHANGED``,
    raised before the last piece is handed over. ``open_reader`` opens the file and
    ``release`` closes the handle, which is closed whether the read ends or fails.
    """

    handle = None
    try:
        handle, reader = open_reader(entry.path)
        if reader.num_record_batches != entry.batches or not reader.schema.equals(schema):
            raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED)
        digest = hashlib.sha256()
        rows = 0
        held = None
        for index in range(entry.batches):
            record = reader.get_batch(index)
            if record.num_rows > entry.largest:
                raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED)
            values = record.column(0).to_numpy(zero_copy_only=True)
            _hashed(digest, values)
            rows += record.num_rows
            for start in range(0, record.num_rows, max_rows):
                if held is not None:
                    yield held
                held = values[start : start + max_rows]
        if rows != entry.rows or digest.hexdigest() != entry.digest:
            raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED)
        if held is not None:
            yield held
    except (OSError, pa.ArrowException):
        raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED) from None
    finally:
        if handle is not None:
            release(handle)


def _create_file(path: str) -> Any:
    """A new binary file at ``path``, for its owner only; it must not exist."""

    return os.fdopen(os.open(path, _CREATE_FLAGS, FILE_MODE), "wb")


class SpooledSource:
    """The source a spooled fit reads: the first read of a partition writes it to the spool.

    ``partitions()`` is the underlying source's. The first read of a partition reads the
    underlying source and writes what it yields to the spool; every later read of that
    partition replays the spool, verified. Nothing else reads the underlying source.
    """

    __slots__ = ("_source", "_spool")

    def __init__(self, spool: Spool, source: Source) -> None:
        """Pair a spool with the source it reads once; neither is copied or validated here."""
        self._spool = spool
        self._source = source

    def partitions(self) -> tuple[Partition, ...]:
        """The underlying source's partitions, unchanged; the spool adds none."""
        return self._source.partitions()

    @property
    def retryable(self) -> bool:
        """Whether a failed partition may be read again; asked at the start of a pass.

        It is false until a partition has been written, so the pass that writes the spool is
        never read again partition by partition, and true from then on.
        """

        return self._spool.sealed

    def parallel_obstacle(
        self, kind: ExecutorKind, partitions: Sequence[Partition]
    ) -> DowngradeReason | None:
        """Only the first pass, which writes the spool, cannot be read in parallel."""

        if self._spool.holds(partitions):
            return None
        return DowngradeReason.SPOOL_FIRST_PASS

    def worker_source(self) -> SpoolReplay:
        """What a worker process reads: the sealed files, not the underlying source."""

        return self._spool.replay()

    def batches(
        self, partition: Partition, *, max_rows: int = DEFAULT_MAX_ROWS
    ) -> Iterator[Any]:
        """Read ``partition``: through the underlying source the first time, from the spool after.

        The first read of a partition reads the source and writes the spool; every later read
        replays the sealed file, verified. ``max_rows`` bounds the rows of one piece.
        """
        return self._spool.batches(self._source, partition, check_max_rows(max_rows))


class Spool:
    """A private spool directory; use it as a context manager, which deletes it on exit.

    Creating it needs ``pyarrow`` (``OPTIONAL_DEPENDENCY_MISSING`` otherwise) and a usable
    directory (``SPOOL_UNAVAILABLE`` otherwise); nothing is created in the first case.

    The first read of a partition writes it here and every later read replays it, verified.
    The example reads one partition twice through a spooled source: the first read fills the
    spool from the source, the second replays the sealed file.

    Example::

        >>> import tempfile
        >>> import numpy as np
        >>> from veridist.scale._sources import NumpySource
        >>> from veridist.scale._spool import ScaleSpoolPolicy, Spool
        >>> directory = tempfile.mkdtemp()
        >>> policy = ScaleSpoolPolicy(max_bytes=1 << 20, directory=directory)
        >>> source = NumpySource(np.array([1.0, 2.0, 3.0]))
        >>> partition = source.partitions()[0]
        >>> with Spool(policy) as spool:
        ...     wrapped = spool.source(source)
        ...     first = list(wrapped.batches(partition, max_rows=2))
        ...     second = list(wrapped.batches(partition, max_rows=2))
        >>> len(first), len(second)
        (2, 2)
        >>> all(a.shape == b.shape for a, b in zip(first, second))
        True
    """

    def __init__(self, policy: ScaleSpoolPolicy) -> None:
        """Prepare a spool under ``policy`` and make its private directory.

        ``policy`` is a :class:`ScaleSpoolPolicy`; ``TypeError`` for anything else. The
        private directory ``veridist-spool-*`` is made here (in ``policy``'s base directory),
        so a failure to make it is :class:`~veridist.scale._errors.ScaleSourceError` with
        ``SPOOL_UNAVAILABLE``. ``pyarrow`` is imported here (``OPTIONAL_DEPENDENCY_MISSING``
        when the ``arrow`` extra is absent); nothing is written yet.
        """
        if not isinstance(policy, ScaleSpoolPolicy):
            raise TypeError("policy must be a ScaleSpoolPolicy")
        pa = pyarrow_module()
        self._pa = pa
        self._policy = policy
        self._schema = spool_schema(pa)
        self._begun: set[str] = set()
        self._sealed: dict[str, _Entry] = {}
        self._handles: list[Any] = []
        self._charged = 0
        self._closed = False
        try:
            self._directory = tempfile.mkdtemp(
                prefix=DIRECTORY_PREFIX, dir=policy.base_directory()
            )
        except OSError:
            raise _refused(ScaleSourceErrorCode.SPOOL_UNAVAILABLE, HINT_UNAVAILABLE) from None

    def __enter__(self) -> Spool:
        """Enter the spool's scope; the directory already exists from ``__init__``."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Delete the spool directory, whether the fit returned, failed or was interrupted.

        The open handles are closed first, then the whole directory is removed. A failure to
        delete is raised as ``SPOOL_UNAVAILABLE`` only when nothing else is in flight, so it
        never replaces the error or the interrupt being handled.
        """
        failure = self._delete()
        if failure is not None and exc_type is None:
            raise failure

    def source(self, source: Source) -> SpooledSource:
        """The source that reads ``source`` once and then the spool."""

        return SpooledSource(self, source)

    @property
    def sealed(self) -> bool:
        """Whether the spool holds every partition it has begun, and at least one."""

        return bool(self._sealed) and len(self._sealed) == len(self._begun)

    def holds(self, partitions: Sequence[Partition]) -> bool:
        """Whether every one of ``partitions`` has been written to the spool completely."""

        return all(partition.id in self._sealed for partition in partitions)

    def replay(self) -> SpoolReplay:
        """A picklable reader of the partitions that are sealed now."""

        return SpoolReplay(dict(self._sealed))

    def provenance(self) -> ScaleSpoolProvenance:
        """The row count and the digest of every partition the spool holds, in read order."""

        partitions = tuple(
            ScaleSpoolPartitionProvenance(entry.ordinal, entry.rows, entry.digest)
            for entry in self._sealed.values()
        )
        return ScaleSpoolProvenance(sum(item.rows for item in partitions), partitions)

    def batches(self, source: Source, partition: Partition, max_rows: int) -> Iterator[Any]:
        """Read ``partition``: through ``source`` into the spool the first time, from it after.

        A sealed partition is replayed, verified; a partition that has been begun but not yet
        sealed is refused (``SPOOL_CHANGED``), because its source half would be asked for a
        second time while the spool holds only part of it. ``ValueError`` for a partition that
        is not a :class:`~veridist.scale._sources.Partition` (it does not belong to this source).
        """

        if not isinstance(partition, Partition):
            raise ValueError("partition does not belong to this source")
        entry = self._sealed.get(partition.id)
        if entry is not None:
            return self._replay(entry, max_rows)
        if partition.id in self._begun:
            raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED)
        # Reading the underlying source may refuse at once (a foreign partition, a missing
        # extra); that is raised by this call, and then nothing has been begun.
        inner = source.batches(partition, max_rows=max_rows)
        index = len(self._begun)
        self._begun.add(partition.id)
        return self._record(inner, partition, index)

    def _charge(self, amount: int) -> None:
        """Account for ``amount`` bytes before they are written; refuse beyond the budget."""

        if amount > self._policy.max_bytes - self._charged:
            raise _refused(ScaleSourceErrorCode.SPOOL_LIMIT_EXCEEDED, HINT_LIMIT)
        self._charged += amount

    def _record(self, inner: Iterator[Any], partition: Partition, index: int) -> Iterator[Any]:
        """Write ``partition``'s batches to a new spool file as they are read, then seal it.

        This is the generator behind the first read of a partition: it yields each batch to
        the caller as it writes it, charging every batch against the budget before writing
        (``SPOOL_LIMIT_EXCEEDED`` beyond it), and records the row count, batch count, largest
        batch and SHA-256 so the file can be verified on replay. The file is created
        exclusively at mode ``0o600``; a write failure is ``SPOOL_UNAVAILABLE``. The partition
        is sealed (added to the replay set) only after its last batch, so a read that fails
        partway leaves the partition unsealed and never replayed.
        """
        pa = self._pa
        path = os.path.join(self._directory, f"{index:08d}{FILE_SUFFIX}")
        self._charge(FILE_FRAMING_BYTES)
        try:
            stream = _create_file(path)
            self._handles.append(stream)
            writer = pa.ipc.new_file(stream, self._schema)
        except (OSError, pa.ArrowException):
            raise _refused(ScaleSourceErrorCode.SPOOL_UNAVAILABLE, HINT_UNAVAILABLE) from None
        digest = hashlib.sha256()
        rows = batches = largest = 0
        for batch in inner:
            count = int(batch.shape[0])
            if count == 0:
                yield batch
                continue
            self._charge(batch_cost(count))
            try:
                writer.write_batch(pa.record_batch([pa.array(batch)], schema=self._schema))
            except (OSError, pa.ArrowException):
                raise _refused(
                    ScaleSourceErrorCode.SPOOL_UNAVAILABLE, HINT_UNAVAILABLE
                ) from None
            _hashed(digest, batch)
            rows += count
            batches += 1
            largest = max(largest, count)
            yield batch
        try:
            writer.close()
            self._release(stream)
        except (OSError, pa.ArrowException):
            raise _refused(ScaleSourceErrorCode.SPOOL_UNAVAILABLE, HINT_UNAVAILABLE) from None
        self._sealed[partition.id] = _Entry(
            partition.ordinal, path, rows, batches, largest, digest.hexdigest()
        )

    def _open_reader(self, path: str) -> tuple[Any, Any]:
        """Open a sealed spool file for reading; the handle is tracked for cleanup."""
        pa = self._pa
        handle = pa.memory_map(path, "r") if MEMORY_MAP else pa.OSFile(path, "rb")
        self._handles.append(handle)
        try:
            return handle, pa.ipc.open_file(handle)
        except BaseException:
            self._release(handle)
            raise

    def _replay(self, entry: _Entry, max_rows: int) -> Iterator[Any]:
        """Read a sealed partition back, verified, in pieces of at most ``max_rows`` rows."""
        return _replay_entry(
            self._pa, self._schema, entry, max_rows, self._open_reader, self._release
        )

    def _release(self, handle: Any) -> None:
        """Close one handle and forget it (it may already be gone if the spool was deleted)."""

        if handle in self._handles:
            self._handles.remove(handle)
        handle.close()

    def _delete(self) -> ScaleSourceError | None:
        """Close every handle and remove the directory; the failure, if any, is returned."""

        if self._closed:
            return None
        self._closed = True
        failed = False
        for handle in self._handles:
            try:
                handle.close()
            except OSError:
                failed = True
        self._handles.clear()
        try:
            shutil.rmtree(self._directory)
        except FileNotFoundError:
            pass
        except OSError:
            failed = True
        if failed:
            return _refused(ScaleSourceErrorCode.SPOOL_UNAVAILABLE, HINT_CLEANUP)
        return None


class SpoolReplay:
    """A read-only, picklable view of the partitions a spool had sealed when it was made.

    It holds the file locations and the digests, nothing else, so it crosses a process
    boundary cheaply and a worker can read, and verify, any of its partitions. It never
    writes, never deletes and does not keep handles open between reads.
    """

    WORKER_MODULES: Final = ("pyarrow",)
    """What a worker process imports before its first task."""

    __slots__ = ("_entries",)

    def __init__(self, entries: dict[str, _Entry]) -> None:
        """Freeze the sealed entries of a spool into a picklable, read-only view.

        ``entries`` maps each partition identifier to its :class:`_Entry` (file location,
        row count, batch count, largest batch and digest); it is copied by reference, so the
        view sees exactly the partitions that were sealed when :meth:`Spool.replay` was called.
        """
        self._entries = entries

    def batches(
        self, partition: Partition, *, max_rows: int = DEFAULT_MAX_ROWS
    ) -> Iterator[Any]:
        """Verified pieces of at most ``max_rows`` rows; ``SPOOL_CHANGED`` for a partition the
        spool did not seal."""

        bound = check_max_rows(max_rows)
        entry = self._entries.get(partition.id) if isinstance(partition, Partition) else None
        if entry is None:
            raise _refused(ScaleSourceErrorCode.SPOOL_CHANGED, HINT_CHANGED)
        pa = pyarrow_module()
        return _replay_entry(pa, spool_schema(pa), entry, bound, partial(_open_file, pa), _close)
