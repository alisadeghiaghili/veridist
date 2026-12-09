"""The DuckDB source. It needs the optional ``duckdb`` extra.

``duckdb`` and ``pyarrow`` are imported on first use, never at import time; without
either, the first call that needs it raises ``ScaleSourceError`` with
``OPTIONAL_DEPENDENCY_MISSING`` and a hint naming the ``duckdb`` extra, which
installs both.

:class:`DuckDBSource` reads one column of a DuckDB relation, or of the result of a
query given as a ``(connection, sql)`` pair (the pair is turned into a relation
with ``connection.sql(sql)``, which runs every statement of the string, so the
string must hold exactly one statement and that statement must be a query that
returns rows; anything else, a ``CREATE``, ``INSERT``, ``SET``, a second statement
and the like, is a programmer error and is refused before it runs). It is one
partition. Its fingerprint level is
``NONE``: a query can read anything, and a result is not a stored object whose
identity can be recognised again without running it, so the partition is *not
resumable* and any later resume must refuse it.

The projection is pushed down: only the named column is selected, so a scan reads
only that column. The relation is run with ``to_arrow_reader`` and streamed in
batches of at most ``max_rows`` rows, never materialised whole; every batch goes
through the Arrow value policy of :func:`~veridist.scale._arrow.arrow_float64`
(and is capped with zero-copy slices), so the accepted types, the refusal of nulls,
NaN and infinities, and the error codes are those of the Arrow source. The column
types are DuckDB's own: a ``DECIMAL``, ``HUGEINT``, ``VARCHAR`` or ``BOOLEAN``
column is refused, ``DOUBLE``, ``FLOAT`` and the integer types are accepted.

A status column. ``status_column=`` (a field name different from the projected
one) makes the source censored: both columns are projected, the batches are
``(times, status)`` pairs and both go through the Arrow value policy; a fit then
takes the right-censored exponential vertical and every other family is refused
with ``CENSORED_FIT_UNAVAILABLE``.

A source can be read again: each call of ``batches`` runs the relation again. The
caller must keep the data unchanged between reads; nothing checks this, which is
why the partition is not resumable. The rows of a result without an ``ORDER BY``
come in no guaranteed order. That does not matter here: a state depends on the
multiset of values only, so the folded state is the same whatever the order.
One connection runs one result at a time, so a source must be read to its end, or
dropped, before the same connection is used for another query.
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

EXTRA_NAME: Final = "duckdb"


def duckdb_module() -> Any:
    """Load ``duckdb`` on first use; ``OPTIONAL_DEPENDENCY_MISSING`` if it is absent.

    :returns: the imported ``duckdb`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when ``duckdb``
        is not installed; the fixed hint names the ``duckdb`` extra, which
        installs both ``duckdb`` and ``pyarrow``.

    Example::

        >>> from veridist.scale._duckdb import duckdb_module
        >>> duckdb_module().__name__
        'duckdb'
    """

    return load_optional("duckdb", EXTRA_NAME)


def _pyarrow_module() -> Any:
    """Load ``pyarrow``, which DuckDB needs to hand over Arrow data; the ``duckdb`` extra has it.

    :returns: the imported ``pyarrow`` module.
    :raises ScaleSourceError: with ``OPTIONAL_DEPENDENCY_MISSING`` when ``pyarrow``
        is not installed; the hint names the ``duckdb`` extra.
    """

    return load_optional("pyarrow", EXTRA_NAME)


def to_arrow_reader(relation: Any, max_rows: int) -> Any:
    """Run a relation and return its Arrow ``RecordBatchReader`` of at most ``max_rows`` rows.

    This is the only call of DuckDB's result-streaming API, which has had two names
    (``fetch_arrow_reader`` before DuckDB 1.5.0, deprecated since DuckDB 2.0); the
    extra's minimum version is the first with ``to_arrow_reader``. A failing query is
    raised by this call or by the reader, as a ``duckdb.Error``.
    """

    return relation.to_arrow_reader(max_rows)


def _quoted(name: str) -> str:
    """``name`` as a quoted SQL identifier, so any column name is taken literally.

    Embedded double quotes are doubled, the SQL convention for a quoted
    identifier; the name is never interpolated into the statement as a keyword or
    a string.

    Example::

        >>> from veridist.scale._duckdb import _quoted
        >>> _quoted("plain")
        '"plain"'
        >>> _quoted('a"b')
        '"a""b"'
    """

    return '"' + name.replace('"', '""') + '"'


def _returns_rows(duckdb: Any, connection: Any, sql: str) -> bool:
    """Whether ``sql`` is exactly one statement and that statement produces a result set.

    ``connection.sql`` runs every statement of the string, so the guard cannot look
    at the last statement alone: ``CREATE TABLE ...; SELECT ...`` would run the
    ``CREATE`` and change the database before the query is answered. DuckDB 1.x makes
    ``connection.sql`` return ``None`` for a statement without a result set, and
    DuckDB 2.0 returns a relation with a ``Count`` or ``Success`` column instead, so
    the relation cannot tell a query from a ``CREATE``, ``INSERT`` or ``SET``. The
    parsed statements can, on every supported version: a query expects exactly a
    result set, whereas a statement that changes rows or nothing (an ``INSERT ...
    RETURNING`` included) does not. Deciding before the statements run also means a
    refused string never changes the database. An empty string, or one holding only
    comments, has no statement and no rows.

    :param duckdb: the imported ``duckdb`` module (for ``ExpectedResultType``).
    :param connection: the connection whose ``extract_statements`` parses ``sql``.
    :param sql: the statement string to inspect; nothing of it is run here.
    :returns: ``True`` exactly when ``sql`` holds one statement and that statement
        is a query that returns rows.

    Example::

        >>> import duckdb
        >>> from veridist.scale._duckdb import _returns_rows
        >>> connection = duckdb.connect()
        >>> _returns_rows(duckdb, connection, "SELECT 1.0::DOUBLE AS x")
        True
        >>> _returns_rows(duckdb, connection, "CREATE TABLE t(x DOUBLE)")
        False
        >>> _returns_rows(duckdb, connection, "CREATE TABLE u(x DOUBLE); SELECT x FROM u")
        False
    """

    statements = connection.extract_statements(sql)
    return len(statements) == 1 and statements[0].expected_result_type == [
        duckdb.ExpectedResultType.QUERY_RESULT
    ]


def _as_relation(duckdb: Any, source: object) -> Any:
    """The relation a source argument stands for: itself, or the query of a pair.

    A ``(connection, sql)`` pair is turned into a relation with ``connection.sql``
    only after :func:`_returns_rows` has decided the string is exactly one query;
    a refused string never reaches the connection.

    :param duckdb: the imported ``duckdb`` module.
    :param source: a ``duckdb.DuckDBPyRelation``, or a ``(connection, sql)`` pair
        of a ``DuckDBPyConnection`` and a query string.
    :returns: the relation to project and read.
    :raises TypeError: for any other object.
    :raises ValueError: when the pair's string is not exactly one statement that
        returns rows (a ``CREATE``, ``INSERT``, ``SET``, a second statement, an
        empty string; the statements never run).
    """

    if isinstance(source, duckdb.DuckDBPyRelation):
        return source
    if not (
        type(source) is tuple
        and len(source) == 2
        and isinstance(source[0], duckdb.DuckDBPyConnection)
        and type(source[1]) is str
    ):
        raise TypeError(
            "source must be a duckdb relation or a (connection, sql) pair "
            "of a duckdb connection and a query string"
        )
    connection, sql = source
    if not _returns_rows(duckdb, connection, sql):
        raise ValueError("sql must be a query that returns rows")
    return connection.sql(sql)


class DuckDBSource:
    """A single-partition source over one column of a DuckDB relation or query.

    The source is a ``DuckDBPyRelation`` or a ``(connection, sql)`` pair; the pair
    is run only after the one-query-statement guard has decided the string is
    exactly one query. The one partition has fingerprint level ``NONE``, so it is
    not resumable, and one connection runs one result at a time: the source must
    be read to its end, or dropped, before the same connection is used again.
    With ``status_column`` the source is censored and its batches are
    ``(times, status)`` pairs.

    Example::

        >>> import duckdb
        >>> from veridist.scale._duckdb import DuckDBSource
        >>> sql = "SELECT 1.0::DOUBLE AS x UNION ALL SELECT 2.0::DOUBLE"
        >>> source = DuckDBSource((duckdb.connect(), sql), "x")
        >>> partition = source.partitions()[0]
        >>> partition.rows, partition.fingerprint_level.value
        (None, 'none')
        >>> [values.tolist() for values in source.batches(partition, max_rows=10)]
        [[1.0], [2.0]]
        >>> DuckDBSource((duckdb.connect(), "CREATE TABLE t(x DOUBLE); SELECT x FROM t"), "x")
        Traceback (most recent call last):
            ...
        ValueError: sql must be a query that returns rows
        >>> censored = (
        ...     duckdb.connect(),
        ...     "SELECT 1.0::DOUBLE AS x, 1 AS s UNION ALL SELECT 2.0::DOUBLE, 0",
        ... )
        >>> source = DuckDBSource(censored, "x", status_column="s")
        >>> [(t.tolist(), s.tolist()) for t, s in source.batches(source.partitions()[0])]
        [([1.0], [1.0]), ([2.0], [0.0])]
    """

    PARTITION_ID: Final = "duckdb"

    __slots__ = ("_relation", "_status_column")

    def __init__(
        self, source: object, column: str, *, status_column: str | None = None
    ) -> None:
        """Bind the source to one column of ``source``; the relation is projected now.

        :param source: a ``duckdb.DuckDBPyRelation`` or a ``(connection, sql)``
            pair whose string is exactly one query that returns rows.
        :param column: the name of the column to project; a non-empty string,
            taken literally (quoted as a SQL identifier).
        :param status_column: ``None`` (an exact source) or the name of the
            status column (0 = independent right censoring, 1 = exact event),
            a non-empty string different from ``column``, taken literally; the
            source is then censored and yields ``(times, status)`` pairs.
        :raises TypeError: for a column that is not a non-empty string, a
            ``status_column`` that is neither a non-empty string nor ``None``, or
            a source that is neither a relation nor a well-formed pair.
        :raises ValueError: when the pair's string is not exactly one query, or
            the status column is the time column itself.
        :raises ScaleSourceError: with ``COLUMN_NOT_FOUND`` when the column (or
            the status column) is not the relation's exactly once, or
            ``SOURCE_UNREADABLE`` when DuckDB reports an error (a plan that fails
            to run, a column that cannot resolve).
        """
        check_column_name(column)
        status = check_status_column_name(column, status_column)
        duckdb = duckdb_module()
        _pyarrow_module()
        try:
            relation = _as_relation(duckdb, source)
            if relation.columns.count(column) != 1:
                raise ScaleSourceError(ScaleSourceErrorCode.COLUMN_NOT_FOUND)
            if status is not None and relation.columns.count(status) != 1:
                raise ScaleSourceError(ScaleSourceErrorCode.COLUMN_NOT_FOUND)
            if status is None:
                projected: Any = relation.project(_quoted(column))
            else:
                # ``project`` takes its columns as separate arguments; a list
                # would be one expression (a list literal), not two columns.
                projected = relation.project(_quoted(column), _quoted(status))
            self._relation: Any = projected
            self._status_column = status
        except duckdb.Error as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error

    @property
    def has_status(self) -> bool:
        """Whether the source carries a status column (right-censored fits)."""

        return self._status_column is not None

    def partitions(self) -> tuple[Partition, ...]:
        """The one partition: unknown row count, no fingerprint, hence not resumable.

        :returns: a one-element tuple: partition ``"duckdb"``, ordinal 0, row
            count ``None``, fingerprint ``None``.
        """

        return (Partition(self.PARTITION_ID, 0, None, None, FingerprintLevel.NONE),)

    def parallel_obstacle(
        self, kind: ExecutorKind, partitions: Sequence[Partition]
    ) -> DowngradeReason | None:
        """The relation is bound to its connection, which runs one result at a time.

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

        The relation is run again by every call, streamed with
        :func:`to_arrow_reader` and never materialised whole. Every batch goes
        through the Arrow value policy of :func:`~veridist.scale._arrow.arrow_float64`
        (and is capped with zero-copy slices), so the accepted types — DuckDB's own
        ``DOUBLE``, ``FLOAT`` and the integer types, ``DECIMAL``, ``HUGEINT``,
        ``VARCHAR`` and ``BOOLEAN`` refused — and the error codes are those of the
        Arrow source. The rows of a result without an ``ORDER BY`` come in no
        guaranteed order; the folded state depends on the multiset only.

        :param partition: the partition this source returned from ``partitions()``.
        :param max_rows: the rows of one batch, at least 1.
        :returns: an iterator of one-dimensional float64 arrays, or of
            ``(times, status)`` pairs for a censored source.
        :raises ValueError: for a ``max_rows`` that is not a built-in integer of at
            least 1, or a partition that is not this source's.
        :raises ScaleSourceError: as the Arrow source, and ``SOURCE_UNREADABLE``
            for a DuckDB error raised while streaming.
        """

        bound = check_max_rows(max_rows)
        if not isinstance(partition, Partition) or partition.id != self.PARTITION_ID:
            raise ValueError("partition does not belong to this source")
        # Load the optional modules here, so that a missing extra is raised by this
        # call and not by the first batch.
        duckdb, pa = duckdb_module(), _pyarrow_module()
        return self._read(duckdb, pa, bound)

    def _read(self, duckdb: Any, pa: Any, max_rows: int) -> Iterator[Any]:
        """The validated batches: the relation streamed, slice by slice.

        The relation runs again per call and is never materialised whole; every
        batch is capped and goes through the Arrow value policy. A censored source
        yields ``(times, status)`` pairs: the projection holds the status column
        next to the time column, in that order. A DuckDB or Arrow failure while
        running or streaming is ``SOURCE_UNREADABLE``.
        """
        try:
            reader = to_arrow_reader(self._relation, max_rows)
            if self._status_column is None:
                yield from column_batches(reader, 0, max_rows)
            else:
                yield from pair_batches(reader, 0, 1, max_rows)
        except (duckdb.Error, pa.ArrowException) as error:
            raise ScaleSourceError(ScaleSourceErrorCode.SOURCE_UNREADABLE) from error
