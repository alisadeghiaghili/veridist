"""The Polars source. It needs the optional ``polars`` extra.

``polars`` and ``pyarrow`` are imported on first use, never at import time; without
either, the first call that needs it raises ``ScaleSourceError`` with
``OPTIONAL_DEPENDENCY_MISSING`` and a hint naming the ``polars`` extra, which
installs both.

:class:`PolarsSource` reads one column of a ``polars.LazyFrame`` or a
``polars.DataFrame``. It is one partition. Its fingerprint level is ``NONE``: a
lazy plan can read anything and a frame is a value in memory, neither is a stored
object whose identity can be recognised again without reading all of it, so the
partition is *not resumable* and any later resume must refuse it.

The projection is pushed down: only the named column is selected, so a scan reads
only that column. A ``DataFrame`` is read from memory, zero-copy. A ``LazyFrame``
is run by Polars' streaming engine one bounded chunk at a time
(:func:`collect_batches`, the one place that uses Polars' streaming batch API,
which Polars marks unstable) and never materialised whole. Either way every chunk
is handed to the Arrow value policy of :func:`~veridist.scale._arrow.arrow_float64`
and capped at ``max_rows`` with zero-copy slices, so the accepted types, the
refusal of nulls, NaN and infinities, and the error codes are those of the Arrow
source.

A status column. ``status_column=`` (a field name different from the projected
one) makes the source censored: both columns are selected, the batches are
``(times, status)`` pairs and both go through the Arrow value policy; a fit then
takes the right-censored exponential vertical and every other family is refused
with ``CENSORED_FIT_UNAVAILABLE``.

A source can be read again: each call of ``batches`` re-reads the frame or runs the
plan again. The caller must keep the data unchanged (and the plan deterministic)
between reads; nothing checks this, which is why the partition is not resumable.
A plan that stops early (a refused batch ends the iteration) is stopped by Polars
when the iterator is released. A failure that Polars reports (a missing file, a
malformed input, a failing expression) is ``SOURCE_UNREADABLE``; an exception
raised by the caller's own Python function inside the plan is not a source
failure and propagates unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Final

from veridist.scale._arrow import (
    check_column_name,
    check_status_column_name,
    column_batches,
    load_optional,
    pair_batches,
)
from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode
from veridist.scale._sources import (
    DEFAULT_MAX_ROWS,
    DowngradeReason,
    ExecutorKind,
    FingerprintLevel,
    Partition,
    check_max_rows,
)

EXTRA_NAME: Final = "polars"


def polars_module() -> Any:
    """Load ``polars`` on first use; ``OPTIONAL_DEPENDENCY_MISSING`` if it is absent.

    :returns: the imported ``polars`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when ``polars``
        is not installed; the fixed hint names the ``polars`` extra, which installs
        both ``polars`` and ``pyarrow``.

    Example::

        >>> from veridist.scale._polars import polars_module
        >>> polars_module().__name__
        'polars'
    """

    return load_optional("polars", EXTRA_NAME)


def _pyarrow_module() -> Any:
    """Load ``pyarrow``, which Polars needs to hand over Arrow data; the ``polars`` extra has it.

    :returns: the imported ``pyarrow`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when ``pyarrow``
        is not installed; the hint names the ``polars`` extra.
    """

    return load_optional("pyarrow", EXTRA_NAME)


def collect_batches(lazy: Any, max_rows: int) -> Iterator[Any]:
    """Run a lazy frame with Polars' streaming engine and yield its chunks as frames.

    This is the only call of ``LazyFrame.collect_batches``, which Polars documents
    as unstable. Chunks hold about ``max_rows`` rows, and the caller slices any
    that are larger. An error of the plan is raised by the iterator (from Polars
    1.37.0 on; earlier versions end the stream silently, which is why that is the
    minimum version of the extra).

    :param lazy: the ``polars.LazyFrame`` to run.
    :param max_rows: the chunk size handed to Polars' streaming engine.
    :returns: an iterator of ``polars.DataFrame`` chunks; the plan stops when the
        iterator is released.

    Example::

        >>> import polars as pl
        >>> from veridist.scale._polars import collect_batches
        >>> lazy = pl.LazyFrame({"x": [1.0, 2.0, 3.0]})
        >>> [chunk.height for chunk in collect_batches(lazy, 2)]
        [2, 1]
    """

    chunks: Iterator[Any] = lazy.collect_batches(chunk_size=max_rows)
    return chunks


class PolarsSource:
    """A single-partition source over one column of a Polars frame; see the module text.

    The frame is a ``polars.DataFrame`` (read from memory, zero-copy) or a
    ``polars.LazyFrame`` (run by the streaming engine, never materialised whole).
    The projection is pushed down: only the named column is selected. The one
    partition has fingerprint level ``NONE``, so it is not resumable. With
    ``status_column`` the source is censored and its batches are
    ``(times, status)`` pairs.

    Example::

        >>> import polars as pl
        >>> from veridist.scale._polars import PolarsSource
        >>> source = PolarsSource(pl.DataFrame({"x": [1.0, 2.0, 3.0]}), "x")
        >>> partition = source.partitions()[0]
        >>> partition.rows, partition.fingerprint_level.value
        (3, 'none')
        >>> [values.tolist() for values in source.batches(partition, max_rows=2)]
        [[1.0, 2.0], [3.0]]
        >>> PolarsSource(pl.DataFrame({"x": [1.0]}), "y")
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleSourceError: COLUMN_NOT_FOUND
        >>> censored = pl.DataFrame({"x": [1.0, 2.0], "s": [1, 0]})
        >>> source = PolarsSource(censored, "x", status_column="s")
        >>> [(t.tolist(), s.tolist()) for t, s in source.batches(source.partitions()[0])]
        [([1.0, 2.0], [1.0, 0.0])]
    """

    PARTITION_ID: Final = "polars"

    __slots__ = ("_frame", "_index", "_lazy", "_rows", "_status_index")

    def __init__(
        self, frame: object, column: str, *, status_column: str | None = None
    ) -> None:
        """Bind the source to one column of ``frame``; nothing is read yet.

        :param frame: a ``polars.LazyFrame`` or a ``polars.DataFrame``.
        :param column: the name of the column to project; a non-empty string.
        :param status_column: ``None`` (an exact source) or the name of the
            status column (0 = independent right censoring, 1 = exact event),
            a non-empty string different from ``column``; the source is then
            censored and yields ``(times, status)`` pairs.
        :raises TypeError: for a column that is not a non-empty string, a
            ``status_column`` that is neither a non-empty string nor ``None``, or
            a frame that is neither a ``LazyFrame`` nor a ``DataFrame``.
        :raises ValueError: when the status column is the time column itself.
        :raises ScaleSourceError: with ``COLUMN_NOT_FOUND`` when the column (or
            the status column) is not in the frame's schema, or
            ``SOURCE_UNREADABLE`` when the schema cannot be collected (a plan
            that fails to resolve, a file that cannot open).
        """
        check_column_name(column)
        status = check_status_column_name(column, status_column)
        pl = polars_module()
        _pyarrow_module()
        if isinstance(frame, pl.LazyFrame):
            self._lazy, self._rows = True, None
        elif isinstance(frame, pl.DataFrame):
            self._lazy, self._rows = False, frame.height
        else:
            raise TypeError("frame must be a polars LazyFrame or DataFrame")
        try:
            names = frame.collect_schema().names()
        except (pl.exceptions.PolarsError, OSError) as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
        if column not in names:
            raise ScaleSourceError(ScaleSourceErrorCode.COLUMN_NOT_FOUND)
        if status is not None and status not in names:
            raise ScaleSourceError(ScaleSourceErrorCode.COLUMN_NOT_FOUND)
        self._frame: Any = frame
        self._index = names.index(column)
        self._status_index: int | None = (
            None if status is None else names.index(status)
        )

    @property
    def has_status(self) -> bool:
        """Whether the source carries a status column (right-censored fits)."""

        return self._status_index is not None

    def partitions(self) -> tuple[Partition, ...]:
        """The one partition: the row count of a ``DataFrame`` (``None`` for a plan),
        no fingerprint, hence not resumable.

        :returns: a one-element tuple: partition ``"polars"``, ordinal 0, the row
            count when the frame is in memory, fingerprint ``None``.
        """

        return (Partition(self.PARTITION_ID, 0, self._rows, None, FingerprintLevel.NONE),)

    def parallel_obstacle(
        self, kind: ExecutorKind, partitions: Sequence[Partition]
    ) -> DowngradeReason | None:
        """Polars runs the plan with its own threads and the frame lives in this process.

        :param kind: the executor the pass was to run on.
        :param partitions: the partitions of the pass.
        :returns: ``DowngradeReason.ENGINE_MANAGED`` always: the read is never
            split across workers.
        """

        return DowngradeReason.ENGINE_MANAGED

    def batches(
        self, partition: Partition, *, max_rows: int = DEFAULT_MAX_ROWS
    ) -> Iterator[Any]:
        """Validated float64 batches of at most ``max_rows`` rows.

        Every chunk goes through the Arrow value policy of
        :func:`~veridist.scale._arrow.arrow_float64`, so the accepted types, the
        refusal of nulls, NaN and infinities, and the error codes are those of the
        Arrow source. A censored source yields ``(times, status)`` pairs over the
        same rows. Each call re-reads the frame or re-runs the plan; the caller
        must keep the data unchanged between reads.

        :param partition: the partition this source returned from ``partitions()``.
        :param max_rows: the rows of one batch, at least 1.
        :returns: an iterator of one-dimensional float64 arrays, or of
            ``(times, status)`` pairs for a censored source.
        :raises ValueError: for a ``max_rows`` that is not a built-in integer of at
            least 1, or a partition that is not this source's.
        :raises ScaleSourceError: as the Arrow source (value policy and
            ``SOURCE_UNREADABLE`` for a failure Polars reports).
        """

        bound = check_max_rows(max_rows)
        if not isinstance(partition, Partition) or partition.id != self.PARTITION_ID:
            raise ValueError("partition does not belong to this source")
        # Load the optional modules here, so that a missing extra is raised by this
        # call and not by the first batch.
        pl, pa = polars_module(), _pyarrow_module()
        return self._read(pl, pa, bound)

    def _read(self, pl: Any, pa: Any, max_rows: int) -> Iterator[Any]:
        """The validated batches: the projection re-run, chunk by chunk.

        ``nth`` selects by position, so the name is never read as a pattern; a
        censored source selects the status column next to the time column, in
        that order. A failure Polars or Arrow reports is ``SOURCE_UNREADABLE``;
        an exception raised by the caller's own Python function inside the plan
        is not a source failure and propagates unchanged.
        """
        # ``nth`` selects by position, so the name is never read as a pattern.
        if self._status_index is None:
            projected = self._frame.select(pl.nth(self._index))
        else:
            projected = self._frame.select(
                pl.nth(self._index), pl.nth(self._status_index)
            )
        try:
            chunks = collect_batches(projected, max_rows) if self._lazy else (projected,)
            for chunk in chunks:
                batches = chunk.to_arrow().to_batches()
                if self._status_index is None:
                    yield from column_batches(batches, 0, max_rows)
                else:
                    yield from pair_batches(batches, 0, 1, max_rows)
        except (pl.exceptions.PolarsError, pa.ArrowException, OSError) as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
