"""Arrow and Parquet sources. They need the optional ``arrow`` extra.

``pyarrow`` is imported on first use, never at import time; without it the first
call that needs it raises ``ScaleSourceError`` with ``OPTIONAL_DEPENDENCY_MISSING``
and a hint naming the extra, so the failure never surfaces in the middle of a
pass as a bare ``ImportError``.

* :class:`ArrowSource` reads a ``pyarrow`` ``Table``, ``RecordBatch`` or
  ``RecordBatchReader``, or any object that exports the Arrow C stream interface
  (``__arrow_c_stream__``). It is one partition. Its fingerprint level is
  ``NONE``: a stream cannot be fingerprinted without being read, so the partition
  is *not resumable* and any later resume must refuse it. A reader or a stream
  object can be read once (its ``single_use`` is ``True``, so a multi-pass fit
  refuses it unless a spool is requested); a ``Table`` or a ``RecordBatch`` can be
  read again.
* :class:`ParquetSource` reads one column of one or more Parquet files, one
  partition per (file, row group), pushing the projection down to the reader.

A status column. Both sources take ``status_column=`` (a field name different
from the projected one): the source is then *censored*, its batches are
``(times, status)`` pairs over the same rows, both columns go through the value
policy, and a fit takes the right-censored exponential vertical (every other
family is refused with ``CENSORED_FIT_UNAVAILABLE``). A Parquet fingerprint
covers the status column like the projected one: at the ``METADATA`` level its
chunks' metadata joins the record, and at the ``CONTENT`` level its stored bytes
are hashed too. The exact path is untouched: without ``status_column`` the
records and digests are the ones before the censored vertical.

Parquet fingerprints. The default level is ``METADATA``: a digest of a canonical
record of the partition's file identity (path relative to the declared root,
else absolute, in POSIX form), the file size and modification time in
nanoseconds, the position of the row group, its row count and byte size, and for
each column chunk of the projected column its type, codec, encodings, page
offsets, sizes and statistics, together with the projected column's Arrow type.
It detects a replaced or rewritten file. It does **not** detect an in-place byte
edit that leaves the size, the modification time and the metadata unchanged. With
``content_hash=True`` the level is ``CONTENT`` and the record also holds the
SHA-256 of the column chunk's stored (compressed) bytes, read in bounded blocks;
that costs one extra read of the projected column per call of ``partitions()``.
Moving or copying a file changes its modification time and, without a declared
root, its path, and therefore its fingerprint.

Partition ids are ``"<posix path>#<row group>"`` and so are stable across runs and
platforms when a root is declared (or implied by a single directory). The canonical
order is the sorted path, then the row-group index.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, Final

from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode
from veridist.scale._sources import (
    DEFAULT_MAX_ROWS,
    DowngradeReason,
    ExecutorKind,
    FingerprintLevel,
    Partition,
    canonical_digest,
    check_max_rows,
    float64_values,
)

EXTRA_NAME: Final = "arrow"
PARQUET_SUFFIX: Final = ".parquet"
CONTENT_BLOCK_BYTES: Final = 1 << 20
"""Bytes read at a time when hashing a column chunk."""


def load_optional(name: str, extra: str) -> Any:
    """Import ``name`` on first use; its absence is ``OPTIONAL_DEPENDENCY_MISSING``.

    The failure never surfaces in the middle of a pass as a bare ``ImportError``:
    the first call that needs the module raises the typed error, and the fixed
    hint names ``extra``, the optional extra that provides the module.

    :param name: the module to import (for example ``"pyarrow.parquet"``).
    :param extra: the name of the extra whose installation provides it.
    :returns: the imported module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when the import
        fails for any reason; the hint is the fixed sentence naming ``extra``.

    Example::

        >>> from veridist.scale._arrow import load_optional
        >>> from veridist.scale._errors import ScaleSourceError
        >>> load_optional("json", "arrow").__name__
        'json'
        >>> try:
        ...     load_optional("no_such_module", "arrow")
        ... except ScaleSourceError as error:
        ...     print(error.code)
        ...     print(error.hint)
        OPTIONAL_DEPENDENCY_MISSING
        install the optional "arrow" extra with: pip install "veridist[arrow]"
    """

    try:
        return import_module(name)
    except ImportError as error:
        hint = f'install the optional "{extra}" extra with: pip install "veridist[{extra}]"'
        raise ScaleSourceError(ScaleSourceErrorCode.OPTIONAL_DEPENDENCY_MISSING, hint) from error


def _load(name: str) -> Any:
    """Import ``name`` under the ``arrow`` extra: the loader of this module's modules.

    :param name: the module to import.
    :returns: the imported module; ``OPTIONAL_DEPENDENCY_MISSING`` without the extra.
    """
    return load_optional(name, EXTRA_NAME)


def pyarrow_module() -> Any:
    """Load ``pyarrow`` on first use; ``OPTIONAL_DEPENDENCY_MISSING`` if it is absent.

    :returns: the imported ``pyarrow`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when ``pyarrow``
        is not installed; the hint names the ``arrow`` extra.

    Example::

        >>> from veridist.scale._arrow import pyarrow_module
        >>> pyarrow_module().__name__
        'pyarrow'
    """

    return _load("pyarrow")


def pyarrow_parquet_module() -> Any:
    """Load ``pyarrow.parquet`` on first use; ``OPTIONAL_DEPENDENCY_MISSING`` if absent.

    :returns: the imported ``pyarrow.parquet`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when
        ``pyarrow`` is not installed; the hint names the ``arrow`` extra.
    """

    return _load("pyarrow.parquet")


def arrow_float64(array: Any) -> Any:
    """Apply the value policy to one Arrow array and return finite float64 values.

    The type gate and the null check come first and read no value. A float64
    array without nulls becomes a zero-copy numpy view (read-only); the numpy
    rules of :func:`~veridist.scale._sources.float64_values` do the rest: float32
    is widened exactly, an integer array is widened when every value is exactly
    representable.

    :param array: the Arrow array of one column slice.
    :returns: a one-dimensional float64 array (a read-only view when the input was
        a null-free float64 array).
    :raises ScaleSourceError: ``UNSUPPORTED_DTYPE`` (any type that is not a float
        or an integer, and floats other than float32 and float64), ``NULL_VALUE``,
        ``LOSSY_CAST`` (an integer beyond ``2**53``), ``NAN_VALUE``,
        ``NON_FINITE_VALUE``.

    Example::

        >>> import pyarrow as pa
        >>> from veridist.scale._arrow import arrow_float64
        >>> arrow_float64(pa.array([1.0, 2.0], type=pa.float32())).tolist()
        [1.0, 2.0]
        >>> arrow_float64(pa.array([1.0, None]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleSourceError: NULL_VALUE
        >>> arrow_float64(pa.array(["a"]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleSourceError: UNSUPPORTED_DTYPE
    """

    types = pyarrow_module().types
    if not (types.is_floating(array.type) or types.is_integer(array.type)):
        raise ScaleSourceError(ScaleSourceErrorCode.UNSUPPORTED_DTYPE)
    if array.null_count:
        raise ScaleSourceError(ScaleSourceErrorCode.NULL_VALUE)
    return float64_values(array.to_numpy(zero_copy_only=True))


def column_index(schema: Any, column: str) -> int:
    """The index of the one field called ``column``; none or several is ``COLUMN_NOT_FOUND``.

    :param schema: the Arrow schema of the data.
    :param column: the field name to find.
    :returns: the index of the field in the schema.
    :raises ScaleSourceError: with ``COLUMN_NOT_FOUND`` when the name is absent or
        occurs more than once (a nested name is not a field).
    """

    indices = schema.get_all_field_indices(column)
    if len(indices) != 1:
        raise ScaleSourceError(ScaleSourceErrorCode.COLUMN_NOT_FOUND)
    return int(indices[0])


def column_batches(batches: Any, index: int, max_rows: int) -> Iterator[Any]:
    """Zero-copy slices of at most ``max_rows`` rows of one column, validated.

    Every batch is sliced at the cap and its column ``index`` goes through
    :func:`arrow_float64`, so the value policy and its error codes apply to every
    slice. An Arrow failure while reading a batch is ``SOURCE_UNREADABLE``.

    :param batches: an iterable of Arrow record batches (or a record-batch reader).
    :param index: the column to project.
    :param max_rows: the rows of one slice, at least 1.
    :returns: an iterator of one-dimensional float64 arrays of at most ``max_rows``
        rows.
    :raises ScaleSourceError: as :func:`arrow_float64`, and ``SOURCE_UNREADABLE``
        for an Arrow failure.

    Example::

        >>> import pyarrow as pa
        >>> from veridist.scale._arrow import column_batches
        >>> table = pa.table({"x": [1.0, 2.0, 3.0]})
        >>> [values.tolist() for values in column_batches(table.to_batches(), 0, 2)]
        [[1.0, 2.0], [3.0]]
    """

    pa = pyarrow_module()
    try:
        for batch in batches:
            for start in range(0, batch.num_rows, max_rows):
                yield arrow_float64(batch.slice(start, max_rows).column(index))
    except pa.ArrowException as error:
        raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error


def pair_batches(
    batches: Any, time_index: int, status_index: int, max_rows: int
) -> Iterator[tuple[Any, Any]]:
    """Zero-copy ``(times, status)`` pairs of at most ``max_rows`` rows, validated.

    Every batch is sliced at the cap and both columns go through
    :func:`arrow_float64`, so the value policy and its error codes apply to the
    times and to the statuses of every slice; the ``{0, 1}`` check of the
    statuses themselves happens at fold time, in the state. An Arrow failure
    while reading a batch is ``SOURCE_UNREADABLE``.

    :param batches: an iterable of Arrow record batches (or a record-batch reader).
    :param time_index: the column projected as the times.
    :param status_index: the column projected as the statuses.
    :param max_rows: the rows of one slice, at least 1.
    :returns: an iterator of ``(times, status)`` pairs of one-dimensional
        float64 arrays of at most ``max_rows`` rows.
    :raises ScaleSourceError: as :func:`arrow_float64`, and ``SOURCE_UNREADABLE``
        for an Arrow failure.

    Example::

        >>> import pyarrow as pa
        >>> from veridist.scale._arrow import pair_batches
        >>> table = pa.table({"x": [1.0, 2.0], "s": [1, 0]})
        >>> [(t.tolist(), s.tolist())
        ...  for t, s in pair_batches(table.to_batches(), 0, 1, 2)]
        [([1.0, 2.0], [1.0, 0.0])]
    """

    pa = pyarrow_module()
    try:
        for batch in batches:
            for start in range(0, batch.num_rows, max_rows):
                sliced = batch.slice(start, max_rows)
                yield arrow_float64(sliced.column(time_index)), arrow_float64(
                    sliced.column(status_index)
                )
    except pa.ArrowException as error:
        raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error


def check_column_name(column: object) -> str:
    """The column name, or a ``TypeError``: it must be a non-empty string.

    :param column: the object to check.
    :returns: ``column`` itself when it is a non-empty ``str``.
    :raises TypeError: for any other object (an empty string included).

    Example::

        >>> from veridist.scale._arrow import check_column_name
        >>> check_column_name("x")
        'x'
        >>> check_column_name("")
        Traceback (most recent call last):
            ...
        TypeError: column must be a non-empty string
    """
    if type(column) is not str or not column:
        raise TypeError("column must be a non-empty string")
    return column


def check_status_column_name(column: str, status_column: object) -> str | None:
    """The status column name, or ``None``: a non-empty name different from ``column``.

    :param column: the projected time column name (already checked).
    :param status_column: ``None`` (an exact source) or the status column name.
    :returns: ``status_column`` itself when it is a non-empty ``str`` different
        from ``column``; ``None`` when ``status_column`` is ``None``.
    :raises TypeError: for an object that is neither a non-empty ``str`` nor
        ``None`` (an empty string included).
    :raises ValueError: when the status column is the time column itself.

    Example::

        >>> from veridist.scale._arrow import check_status_column_name
        >>> check_status_column_name("x", "s")
        's'
        >>> check_status_column_name("x", None) is None
        True
        >>> check_status_column_name("x", "x")
        Traceback (most recent call last):
            ...
        ValueError: status_column must differ from column
    """

    if status_column is None:
        return None
    name = check_column_name(status_column)
    if name == column:
        raise ValueError("status_column must differ from column")
    return name


class ArrowSource:
    """A single-partition source over Arrow data; see the module documentation.

    The data is a ``pyarrow.Table``, a ``pyarrow.RecordBatch`` (both can be read
    again) or a ``pyarrow.RecordBatchReader`` / an object exporting the Arrow C
    stream interface (read once: ``single_use`` is ``True``). The one partition
    has fingerprint level ``NONE``, so it is not resumable. With ``status_column``
    the source is censored and its batches are ``(times, status)`` pairs.

    Example::

        >>> import pyarrow as pa
        >>> from veridist.scale._arrow import ArrowSource
        >>> table = pa.table({"x": [1.0, 2.0, 3.0]})
        >>> source = ArrowSource(table, "x")
        >>> source.single_use
        False
        >>> [values.tolist() for values in source.batches(source.partitions()[0])]
        [[1.0, 2.0, 3.0]]
        >>> reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())
        >>> stream = ArrowSource(reader, "x")
        >>> stream.single_use
        True
        >>> [values.tolist() for values in stream.batches(stream.partitions()[0])]
        [[1.0, 2.0, 3.0]]
        >>> stream.batches(stream.partitions()[0])
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleSourceError: SOURCE_CONSUMED
        >>> censored = pa.table({"x": [1.0, 2.0], "s": [1, 0]})
        >>> source = ArrowSource(censored, "x", status_column="s")
        >>> [(t.tolist(), s.tolist()) for t, s in source.batches(source.partitions()[0])]
        [([1.0, 2.0], [1.0, 0.0])]
    """

    PARTITION_ID: Final = "arrow"

    __slots__ = (
        "_batches",
        "_consumed",
        "_index",
        "_reader",
        "_rows",
        "_status_index",
    )

    def __init__(
        self, data: object, column: str, *, status_column: str | None = None
    ) -> None:
        """Bind the source to one column of ``data``; nothing is read yet.

        :param data: a ``pyarrow.Table``, a ``pyarrow.RecordBatch``, a
            ``pyarrow.RecordBatchReader`` or any object exporting the Arrow C
            stream interface (``__arrow_c_stream__``).
        :param column: the name of the column to project; a non-empty string.
        :param status_column: ``None`` (an exact source) or the name of the
            status column (0 = independent right censoring, 1 = exact event),
            a non-empty string different from ``column``; the source is then
            censored and yields ``(times, status)`` pairs.
        :raises TypeError: for a column that is not a non-empty string, a
            ``status_column`` that is neither a non-empty string nor ``None``,
            or data that is none of the four.
        :raises ValueError: when the status column is the time column itself.
        :raises ScaleSourceError: with ``COLUMN_NOT_FOUND`` when the column (or
            the status column) is not the schema's exactly once, or
            ``SOURCE_UNREADABLE`` when a stream object cannot be turned into a
            reader.
        """
        check_column_name(column)
        status = check_status_column_name(column, status_column)
        pa = pyarrow_module()
        self._batches: tuple[Any, ...] | None = None
        self._reader: Any = None
        self._rows: int | None = None
        self._consumed = False
        self._status_index: int | None = None
        if isinstance(data, pa.Table):
            schema = data.schema
            self._batches, self._rows = tuple(data.to_batches()), data.num_rows
        elif isinstance(data, pa.RecordBatch):
            schema = data.schema
            self._batches, self._rows = (data,), data.num_rows
        elif isinstance(data, pa.RecordBatchReader):
            schema, self._reader = data.schema, data
        elif hasattr(data, "__arrow_c_stream__"):
            try:
                self._reader = pa.RecordBatchReader.from_stream(data)
            except pa.ArrowException as error:
                raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
            schema = self._reader.schema
        else:
            raise TypeError(
                "data must be a pyarrow Table, RecordBatch or RecordBatchReader, "
                "or expose __arrow_c_stream__"
            )
        self._index = column_index(schema, column)
        if status is not None:
            self._status_index = column_index(schema, status)

    @property
    def single_use(self) -> bool:
        """Whether the data can be read once only: it comes from a reader or a stream.

        A multi-pass computation refuses a single-use source before it reads
        anything (``SPOOL_REQUIRED``) unless a spool is requested.
        """

        return self._reader is not None

    @property
    def has_status(self) -> bool:
        """Whether the source carries a status column (right-censored fits)."""

        return self._status_index is not None

    def partitions(self) -> tuple[Partition, ...]:
        """The one partition: no fingerprint, hence not resumable.

        :returns: a one-element tuple: partition ``"arrow"``, ordinal 0, the row
            count when the data is in memory (``None`` for a reader or stream),
            fingerprint ``None``, level ``NONE``.
        """

        return (Partition(self.PARTITION_ID, 0, self._rows, None, FingerprintLevel.NONE),)

    def parallel_obstacle(
        self, kind: ExecutorKind, partitions: Sequence[Partition]
    ) -> DowngradeReason | None:
        """A reader or stream is read once; in-memory Arrow data stays in this process.

        :param kind: the executor the pass was to run on.
        :param partitions: the partitions of the pass.
        :returns: ``SINGLE_USE_SOURCE`` for a reader or stream, ``IN_MEMORY_DATA``
            for in-memory data on ``ExecutorKind.PROCESSES``, ``None`` otherwise.
        """

        if self.single_use:
            return DowngradeReason.SINGLE_USE_SOURCE
        if kind is ExecutorKind.PROCESSES:
            return DowngradeReason.IN_MEMORY_DATA
        return None

    def batches(
        self, partition: Partition, *, max_rows: int = DEFAULT_MAX_ROWS
    ) -> Iterator[Any]:
        """Validated float64 batches of at most ``max_rows`` rows.

        An exact source yields plain float64 arrays; a censored source yields
        ``(times, status)`` pairs over the same rows. A source built from a reader
        or a stream object can be read once; a second call is ``SOURCE_CONSUMED``
        (an exhausted stream would otherwise look like an empty one).

        :param partition: the partition this source returned from ``partitions()``.
        :param max_rows: the rows of one batch, at least 1.
        :returns: an iterator of one-dimensional float64 arrays, or of
            ``(times, status)`` pairs for a censored source.
        :raises ValueError: for a ``max_rows`` that is not a built-in integer of at
            least 1, or a partition that is not this source's.
        :raises ScaleSourceError: with ``SOURCE_CONSUMED`` for a second read of a
            single-use source, and the value-policy refusals while reading.
        """

        bound = check_max_rows(max_rows)
        if not isinstance(partition, Partition) or partition.id != self.PARTITION_ID:
            raise ValueError("partition does not belong to this source")
        if self._reader is None:
            if self._status_index is None:
                return column_batches(self._batches, self._index, bound)
            return pair_batches(self._batches, self._index, self._status_index, bound)
        if self._consumed:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_CONSUMED)
        self._consumed = True
        if self._status_index is None:
            return column_batches(self._reader, self._index, bound)
        return pair_batches(self._reader, self._index, self._status_index, bound)


def _stat_text(value: object) -> str:
    """A chunk statistic as text: a float in its exact hexadecimal form, else ``repr``.

    The hexadecimal form is exact and locale-neutral, so the fingerprint record of
    a float statistic is the same on every platform.
    """
    return value.hex() if isinstance(value, float) else repr(value)


def _chunk_record(chunk: Any) -> tuple[object, ...]:
    """The canonical record of one column chunk's metadata.

    :param chunk: the Parquet column chunk metadata.
    :returns: a record of the chunk's path, physical type, compression, sorted
        encodings, dictionary page, data page offset, sizes, value count and
        statistics (``None`` when the chunk holds no statistics).
    """

    stats = chunk.statistics
    if stats is None:
        statistics: tuple[object, ...] | None = None
    elif stats.has_min_max:
        statistics = (
            _stat_text(stats.min),
            _stat_text(stats.max),
            stats.null_count,
            stats.num_values,
        )
    else:
        statistics = (None, None, stats.null_count, stats.num_values)
    return (
        chunk.path_in_schema,
        str(chunk.physical_type),
        str(chunk.compression),
        tuple(sorted(str(encoding) for encoding in chunk.encodings)),
        int(chunk.has_dictionary_page),
        chunk.dictionary_page_offset if chunk.has_dictionary_page else None,
        chunk.data_page_offset,
        chunk.total_compressed_size,
        chunk.total_uncompressed_size,
        chunk.num_values,
        statistics,
    )


def _projected_chunks(row_group: Any, column: str) -> tuple[Any, ...]:
    """The column chunks of ``column`` (one, or the leaves of a nested column).

    :param row_group: the Parquet row-group metadata.
    :param column: the projected column name.
    :returns: the chunks whose schema path is ``column`` or starts with
        ``column + "."`` (the leaves of a nested column), in file order.
    """

    chunks = (row_group.column(index) for index in range(row_group.num_columns))
    prefix = column + "."
    return tuple(
        chunk
        for chunk in chunks
        if chunk.path_in_schema == column or chunk.path_in_schema.startswith(prefix)
    )


def _content_digest(path: Path, chunks: Sequence[Any]) -> str:
    """The SHA-256 of the stored bytes of the given column chunks, in bounded blocks.

    Every read must return the whole block it asked for: a file truncated between
    the stat and the hashing would otherwise contribute partial bytes to the
    fingerprint. A short read is ``SOURCE_UNREADABLE``, never a silent digest.
    """

    digest = sha256()
    with path.open("rb") as stream:
        for chunk in chunks:
            if chunk.has_dictionary_page:
                stream.seek(chunk.dictionary_page_offset)
            else:
                stream.seek(chunk.data_page_offset)
            size = chunk.total_compressed_size
            for position in range(0, size, CONTENT_BLOCK_BYTES):
                count = min(CONTENT_BLOCK_BYTES, size - position)
                block = stream.read(count)
                if len(block) != count:
                    raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE)
                digest.update(block)
    return digest.hexdigest()


def row_group_record(
    identity: str,
    size: int,
    mtime_ns: int,
    row_group_index: int,
    row_group_count: int,
    row_group: Any,
    column: str,
    column_type: str,
    content: str | None,
) -> tuple[object, ...]:
    """The canonical record that a Parquet partition fingerprint is the digest of.

    :param identity: the file's canonical identity (path relative to the declared
        root, else absolute, in POSIX form).
    :param size: the file size in bytes.
    :param mtime_ns: the file modification time in nanoseconds.
    :param row_group_index: the position of the row group in its file.
    :param row_group_count: how many row groups the file holds.
    :param row_group: the row-group metadata (row count, byte size).
    :param column: the projected column name and ``column_type`` its Arrow type.
    :param content: the SHA-256 of the column chunks' stored bytes, or ``None``
        at the ``METADATA`` level.
    :returns: the record; :func:`~veridist.scale._sources.canonical_digest` turns
        it into the partition fingerprint.
    """

    return (
        "parquet",
        identity,
        size,
        mtime_ns,
        row_group_index,
        row_group_count,
        row_group.num_rows,
        row_group.total_byte_size,
        column,
        column_type,
        tuple(_chunk_record(chunk) for chunk in _projected_chunks(row_group, column)),
        content,
    )


def status_record(
    row_group: Any,
    status_column: str,
    status_type: str,
    content: str | None,
) -> tuple[object, ...]:
    """The canonical record of the status column of one row group.

    :param row_group: the Parquet row-group metadata.
    :param status_column: the status column name and ``status_type`` its Arrow
        type.
    :param content: the SHA-256 of the status column chunks' stored bytes, or
        ``None`` at the ``METADATA`` level.
    :returns: the record appended to :func:`row_group_record`'s record when the
        source is censored; an exact source's record stays byte-identical.
    """

    return (
        status_column,
        status_type,
        tuple(_chunk_record(chunk) for chunk in _projected_chunks(row_group, status_column)),
        content,
    )


class ParquetSource:
    """One column of one or more Parquet files, one partition per (file, row group).

    ``paths`` is a file, a directory (searched recursively for ``*.parquet``) or a
    sequence of files and directories; files are processed in sorted order of
    their POSIX identity. ``root`` declares the directory that identities are
    relative to; a single directory argument is its own root. Without a root,
    identities are absolute paths. ``content_hash=True`` selects the ``CONTENT``
    fingerprint level (see the module documentation). ``status_column=`` makes
    the source censored: its batches are ``(times, status)`` pairs and the
    fingerprint covers the status column like the projected one.

    Example::

        >>> import os
        >>> import shutil
        >>> import tempfile
        >>> import pyarrow as pa
        >>> import pyarrow.parquet as pq
        >>> from veridist.scale._arrow import ParquetSource
        >>> directory = tempfile.mkdtemp()
        >>> path = os.path.join(directory, "a.parquet")
        >>> table = pa.table({"x": [1.0, 2.0, 3.0, 4.0], "s": [1, 0, 1, 0]})
        >>> pq.write_table(table, path, row_group_size=2)
        >>> source = ParquetSource(path, "x")
        >>> partitions = source.partitions()
        >>> len(partitions), partitions[0].id.endswith("#0")
        (2, True)
        >>> [values.tolist() for values in source.batches(partitions[0], max_rows=10)]
        [[1.0, 2.0]]
        >>> ParquetSource(path, "x", content_hash=True).partitions()[0].fingerprint_level.value
        'content'
        >>> censored = ParquetSource(path, "x", status_column="s")
        >>> [(t.tolist(), s.tolist())
        ...  for t, s in censored.batches(censored.partitions()[0], max_rows=10)]
        [([1.0, 2.0], [1.0, 0.0])]
        >>> shutil.rmtree(directory)
    """

    WORKER_MODULES: Final = ("pyarrow", "pyarrow.parquet")
    """What a worker process imports before its first task."""

    __slots__ = ("_column", "_content_hash", "_files", "_status_column")

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        column: str,
        *,
        root: str | os.PathLike[str] | None = None,
        content_hash: bool = False,
        status_column: str | None = None,
    ) -> None:
        """Resolve ``paths`` into the ordered file table; nothing is read yet.

        :param paths: a file, a directory (searched recursively for ``*.parquet``)
            or a sequence of either; the same file listed twice is a refusal.
        :param column: the name of the column to project; a non-empty string.
        :param root: the directory identities are relative to; ``None`` for
            absolute identities (a single directory argument is its own root).
        :param content_hash: ``True`` selects the ``CONTENT`` fingerprint level,
            one extra read of the projected column per :meth:`partitions` call.
        :param status_column: ``None`` (an exact source) or the name of the
            status column (0 = independent right censoring, 1 = exact event),
            a non-empty string different from ``column``; the source is then
            censored, yields ``(times, status)`` pairs and its fingerprint
            covers the status column. The column itself is checked when the
            metadata is read (:meth:`partitions` or :meth:`batches`).
        :raises TypeError: for a column that is not a non-empty string, a
            ``status_column`` that is neither a non-empty string nor ``None``, or
            a ``content_hash`` that is not a ``bool``.
        :raises ValueError: for an empty sequence of paths, a file outside the
            declared root, a file listed more than once, or a status column that
            is the time column itself.
        :raises ScaleSourceError: with ``SOURCE_NOT_FOUND`` when no Parquet file
            is found.
        """
        self._column = check_column_name(column)
        if type(content_hash) is not bool:
            raise TypeError("content_hash must be a bool")
        self._content_hash = content_hash
        self._status_column = check_status_column_name(column, status_column)
        entries = [paths] if isinstance(paths, str | os.PathLike) else list(paths)
        if not entries:
            raise ValueError("paths must not be empty")
        base = None if root is None else Path(os.path.abspath(root))
        if base is None and len(entries) == 1 and Path(entries[0]).is_dir():
            base = Path(os.path.abspath(entries[0]))
        found: dict[str, Path] = {}
        for entry in entries:
            for path in self._expand(Path(os.path.abspath(entry))):
                identity = self._identity(path, base)
                if identity in found:
                    raise ValueError("the same file is listed more than once")
                found[identity] = path
        if not found:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_NOT_FOUND)
        self._files: dict[str, Path] = dict(sorted(found.items()))

    @property
    def column(self) -> str:
        """The name of the projected column (a component of the job identity)."""

        return self._column

    @property
    def has_status(self) -> bool:
        """Whether the source carries a status column (right-censored fits)."""

        return self._status_column is not None

    @staticmethod
    def _expand(path: Path) -> list[Path]:
        """The files ``path`` stands for: itself, or every ``*.parquet`` under it.

        :param path: an absolute path to a file or a directory.
        :returns: the list of Parquet files (empty for a directory without one).
        :raises ScaleSourceError: with ``SOURCE_NOT_FOUND`` for a path that is
            neither a file nor a directory.
        """
        if path.is_dir():
            return [item for item in path.rglob(f"*{PARQUET_SUFFIX}") if item.is_file()]
        if path.is_file():
            return [path]
        raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_NOT_FOUND)

    @staticmethod
    def _identity(path: Path, base: Path | None) -> str:
        """The canonical identity of ``path``: POSIX, relative to ``base`` when declared.

        :param path: the absolute file path.
        :param base: the declared root, or ``None`` for absolute identities.
        :returns: the identity string.
        :raises ValueError: when a file is outside the declared root.
        """
        if base is None:
            return path.as_posix()
        try:
            return path.relative_to(base).as_posix()
        except ValueError as error:
            raise ValueError("every file must be under the declared root") from error

    def partitions(self) -> tuple[Partition, ...]:
        """One partition per (file, row group), in canonical order, from metadata only
        (plus one read of the projected column's bytes with ``content_hash``).

        The canonical order is the sorted POSIX identity, then the row-group
        index. The default level is ``METADATA``: a digest of the file identity,
        size, modification time, row-group position and size and the projected
        column chunks' metadata (see the module documentation); with
        ``content_hash`` the level is ``CONTENT`` and the stored bytes are hashed
        too. A censored source's record also holds the status column's name, type
        and chunks (and, at the ``CONTENT`` level, the hash of its stored bytes).

        :returns: the partitions, each with its fingerprint and level.
        :raises ScaleSourceError: with ``SOURCE_UNREADABLE`` when a file cannot be
            stat'ed or opened, or its metadata read (or, at the ``CONTENT`` level,
            a hash read that returns a short block), and with ``COLUMN_NOT_FOUND``
            for a censored source whose status column is not in a file's schema.
        """

        pq = pyarrow_parquet_module()
        pa = pyarrow_module()
        status_name = self._status_column
        found: list[Partition] = []
        try:
            for identity, path in self._files.items():
                status = path.stat()
                with pq.ParquetFile(path) as parquet:
                    schema = parquet.schema_arrow
                    index = column_index(schema, self._column)
                    column_type = str(schema.field(index).type)
                    status_index: int | None = None
                    status_type: str | None = None
                    if status_name is not None:
                        status_index = column_index(schema, status_name)
                        status_type = str(schema.field(status_index).type)
                    metadata = parquet.metadata
                    for group in range(metadata.num_row_groups):
                        row_group = metadata.row_group(group)
                        content = None
                        if self._content_hash:
                            chunks = _projected_chunks(row_group, self._column)
                            content = _content_digest(path, chunks)
                        record = row_group_record(
                            identity,
                            status.st_size,
                            status.st_mtime_ns,
                            group,
                            metadata.num_row_groups,
                            row_group,
                            self._column,
                            column_type,
                            content,
                        )
                        if status_index is not None:
                            assert status_name is not None and status_type is not None
                            status_content = None
                            if self._content_hash:
                                status_content = _content_digest(
                                    path, _projected_chunks(row_group, status_name)
                                )
                            record += status_record(
                                row_group, status_name, status_type, status_content
                            )
                        found.append(
                            Partition(
                                f"{identity}#{group}",
                                len(found),
                                row_group.num_rows,
                                canonical_digest(*record),
                                FingerprintLevel.CONTENT
                                if self._content_hash
                                else FingerprintLevel.METADATA,
                            )
                        )
        except (OSError, pa.ArrowException) as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
        return tuple(found)

    def parallel_obstacle(
        self, kind: ExecutorKind, partitions: Sequence[Partition]
    ) -> DowngradeReason | None:
        """None: workers open the files by path, and the source is a few strings to pickle.

        :param kind: the executor the pass was to run on.
        :param partitions: the partitions of the pass.
        :returns: ``None`` always: the read splits across any executor.
        """

        return None

    def batches(
        self, partition: Partition, *, max_rows: int = DEFAULT_MAX_ROWS
    ) -> Iterator[Any]:
        """Validated float64 batches of one row group, at most ``max_rows`` rows each.

        The row group's presence and row count are checked against the descriptor;
        a mismatch is ``PARTITION_CHANGED``. A censored source yields
        ``(times, status)`` pairs over the same rows.

        :param partition: the partition this source returned from ``partitions()``.
        :param max_rows: the rows of one batch, at least 1.
        :returns: an iterator of one-dimensional float64 arrays, or of
            ``(times, status)`` pairs for a censored source.
        :raises ValueError: for a ``max_rows`` that is not a built-in integer of at
            least 1, or a partition that is not this source's.
        :raises ScaleSourceError: with ``PARTITION_CHANGED`` for a row group that
            changed, and the value-policy refusals while reading.
        """

        bound = check_max_rows(max_rows)
        if not isinstance(partition, Partition):
            raise ValueError("partition does not belong to this source")
        identity, separator, number = partition.id.rpartition("#")
        known = separator and identity in self._files
        if not (known and number.isascii() and number.isdigit()):
            raise ValueError("partition does not belong to this source")
        # Load the optional modules here, so that a missing extra is raised by this
        # call and not by the first batch.
        pq, pa = pyarrow_parquet_module(), pyarrow_module()
        return self._read(pq, pa, self._files[identity], int(number), partition.rows, bound)

    def _read(
        self, pq: Any, pa: Any, path: Path, group: int, rows: int | None, max_rows: int
    ) -> Iterator[Any]:
        """The validated batches of one row group, read with the projection pushed down.

        A row group that is gone, or whose row count differs from the descriptor,
        is ``PARTITION_CHANGED``; an operating-system or Arrow failure is
        ``SOURCE_UNREADABLE``. A censored source projects the status column too
        and yields ``(times, status)`` pairs.
        """
        try:
            with pq.ParquetFile(path) as parquet:
                metadata = parquet.metadata
                if group >= metadata.num_row_groups or (
                    rows is not None and metadata.row_group(group).num_rows != rows
                ):
                    raise ScaleSourceError(ScaleSourceErrorCode.PARTITION_CHANGED)
                column_index(parquet.schema_arrow, self._column)
                if self._status_column is None:
                    reader = parquet.iter_batches(
                        batch_size=max_rows, row_groups=[group], columns=[self._column]
                    )
                    yield from column_batches(reader, 0, max_rows)
                else:
                    column_index(parquet.schema_arrow, self._status_column)
                    reader = parquet.iter_batches(
                        batch_size=max_rows,
                        row_groups=[group],
                        columns=[self._column, self._status_column],
                    )
                    # ``iter_batches`` keeps the requested projection order (not
                    # the file's column order), so the time column is 0 and the
                    # status column is 1 whatever the schema of the file.
                    yield from pair_batches(reader, 0, 1, max_rows)
        except (OSError, pa.ArrowException) as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
