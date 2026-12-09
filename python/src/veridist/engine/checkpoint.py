"""Immutable checkpoint records and a non-durable in-memory CAS test double.

Two store implementations share one contract (:class:`CheckpointStore`):
reads are atomic and never create anything, and writes are single-row
compare-and-swap (CAS) transitions guarded by a SHA-256 integrity checksum
over a canonical payload. :class:`InMemoryCheckpointStore` is the
deterministic, process-local test double; :class:`SQLiteCheckpointStore` is
the local-filesystem durable store, whose reads open ``mode=rw`` so a missing
database is refused rather than created, and whose
:meth:`SQLiteCheckpointStore.create` claims the file with an exclusive
``O_CREAT | O_EXCL`` create, so the creator is always the one that made the
file it writes.

Thread/process contract: the in-memory store is guarded by one
:class:`threading.Lock` and has no durability or cross-process semantics;
the SQLite store opens one short-lived connection per operation, so
concurrent processes on one host serialize through SQLite's own locking, and
CAS conflicts surface as ``CHECKPOINT_CONFLICT`` rather than lost updates.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Protocol

from veridist.engine.errors import EngineContractError, FailureCode, VeridistError

CHECKPOINT_FORMAT_VERSION = 1


def _require_text(label: str, value: str) -> None:
    """Reject empty or whitespace-only text fields.

    :param label: the field name used in the raised message.
    :param value: the candidate text.
    :raises ValueError: when ``value`` is empty or whitespace-only.
    """

    if not value.strip():
        raise ValueError(f"{label} must be non-empty")


def _sqlite_error_context(error: sqlite3.Error) -> dict[str, object]:
    """Surface sqlite's own machine-readable error name, never its free-text message.

    ``sqlite3.Error.sqlite_errorname`` (for example ``SQLITE_BUSY`` or
    ``SQLITE_FULL``) is a stable symbolic constant from the SQLite C API, safe
    to expose in a redacted failure context. The exception's human-readable
    ``str()``, which can embed a path or other local detail, is never used.
    """

    name = getattr(error, "sqlite_errorname", None)
    if isinstance(name, str) and name:
        return {"sqlite_errorname": name}
    return {}


def _canonical_payload(record: CheckpointRecord) -> bytes:
    """Serialize a record to its canonical, key-sorted JSON byte form.

    The checksum is defined over exactly these bytes: sorted keys, compact
    separators, UTF-8, with the opaque state base64-encoded. Two records with
    equal fields always produce equal bytes, which is what makes the checksum
    comparable across processes and runs.

    :param record: the record to serialize.
    :returns: the canonical payload bytes (UTF-8).
    """

    value = {
        "accumulator_schema": record.accumulator_schema,
        "committed_ranges": [list(item) for item in record.committed_ranges],
        "cursor": record.cursor,
        "format_version": record.format_version,
        "generation": record.generation,
        "operation_digest": record.operation_digest,
        "operation_token": record.operation_token,
        "plan_digest": record.plan_digest,
        "reducer_id": record.reducer_id,
        "source_id": record.source_id,
        "source_revision": record.source_revision,
        "source_schema": record.source_schema,
        "state": base64.b64encode(record.state).decode("ascii"),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _checksum(record: CheckpointRecord) -> str:
    """Return the SHA-256 hex digest of the record's canonical payload.

    :param record: the record to digest.
    :returns: the lowercase hex digest — the value stored in ``record.checksum``.
    """

    return hashlib.sha256(_canonical_payload(record)).hexdigest()


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Canonical private resume state protected by a SHA-256 integrity checksum.

    The record is the complete private resume state of one execution: source
    identity and revision, reducer and accumulator schema, plan digest, the
    contiguous committed prefix (``cursor`` / ``committed_ranges``), the CAS
    ``generation``, the last operation's token/digest pair, the opaque
    accumulator ``state``, and the ``checksum`` over the canonical payload.
    Direct construction is possible but useless without a valid checksum;
    build records through :meth:`create` or :meth:`next_generation`, which
    validate and derive the checksum.
    """

    format_version: int
    source_id: str
    source_schema: str
    source_revision: str
    reducer_id: str
    accumulator_schema: str
    plan_digest: str
    cursor: int
    committed_ranges: tuple[tuple[int, int], ...]
    generation: int
    operation_token: str | None
    operation_digest: str | None
    state: bytes
    checksum: str

    @classmethod
    def create(
        cls,
        *,
        format_version: int,
        source_id: str,
        source_schema: str,
        source_revision: str,
        reducer_id: str,
        accumulator_schema: str,
        plan_digest: str,
        cursor: int,
        committed_ranges: tuple[tuple[int, int], ...],
        generation: int,
        operation_token: str | None,
        operation_digest: str | None,
        state: bytes | bytearray | memoryview,
    ) -> CheckpointRecord:
        """Build a validated record and derive its canonical checksum.

        Validation is strict: every identity field is non-empty text;
        ``format_version`` is a positive integer; ``cursor`` and
        ``generation`` are non-negative; ``operation_token`` and
        ``operation_digest`` are both present or both absent; ``state`` is
        bytes-like; and ``committed_ranges`` must be exactly the canonical
        contiguous prefix of ``cursor`` — ``()`` at cursor 0, or
        ``((0, cursor),)`` otherwise. The checksum is computed over the
        canonical payload of the provisional record and stamped in.

        :param format_version: positive checkpoint format version (1 today).
        :param source_id: non-empty identifier of the checkpointed source.
        :param source_schema: non-empty schema version of the source.
        :param source_revision: non-empty revision of the source data.
        :param reducer_id: non-empty identifier of the reducer.
        :param accumulator_schema: non-empty schema of the accumulator state.
        :param plan_digest: non-empty digest of the execution plan.
        :param cursor: non-negative contiguous cursor (rows committed through).
        :param committed_ranges: canonical committed ranges for ``cursor``.
        :param generation: non-negative CAS generation.
        :param operation_token: stable token of the last operation, or
            ``None`` with ``operation_digest``.
        :param operation_digest: digest of the last operation, or ``None``.
        :param state: bytes-like opaque accumulator state.
        :returns: a frozen record with a valid ``checksum``.
        :raises ValueError: on any violated rule above (``bool`` integers are
            rejected as integers).
        :raises TypeError: when ``state`` is not bytes-like.

        Example::

            >>> from veridist.engine.checkpoint import CheckpointRecord
            >>> record = CheckpointRecord.create(
            ...     format_version=1,
            ...     source_id="csv",
            ...     source_schema="v1",
            ...     source_revision="rev-1",
            ...     reducer_id="exp",
            ...     accumulator_schema="v1",
            ...     plan_digest="plan-digest",
            ...     cursor=10,
            ...     committed_ranges=((0, 10),),
            ...     generation=0,
            ...     operation_token=None,
            ...     operation_digest=None,
            ...     state=b"state-bytes",
            ... )
            >>> record.has_valid_checksum()
            True
            >>> try:
            ...     CheckpointRecord.create(
            ...         format_version=1, source_id="csv", source_schema="v1",
            ...         source_revision="rev-1", reducer_id="exp",
            ...         accumulator_schema="v1", plan_digest="plan-digest",
            ...         cursor=10, committed_ranges=(), generation=0,
            ...         operation_token=None, operation_digest=None, state=b"",
            ...     )
            ... except ValueError as exc:
            ...     print(exc)
            committed ranges must be the canonical contiguous cursor prefix
        """

        for label, value in (
            ("source_id", source_id),
            ("source_schema", source_schema),
            ("source_revision", source_revision),
            ("reducer_id", reducer_id),
            ("accumulator_schema", accumulator_schema),
            ("plan_digest", plan_digest),
        ):
            _require_text(label, value)
        if isinstance(format_version, bool) or format_version < 1:
            raise ValueError("format_version must be positive")
        if (
            isinstance(cursor, bool)
            or isinstance(generation, bool)
            or cursor < 0
            or generation < 0
        ):
            raise ValueError("cursor and generation must be non-negative")
        if (operation_token is None) != (operation_digest is None):
            raise ValueError("operation token and digest must both be present or absent")
        if operation_token is not None:
            _require_text("operation_token", operation_token)
            assert operation_digest is not None
            _require_text("operation_digest", operation_digest)
        if not isinstance(state, bytes | bytearray | memoryview):
            raise TypeError("state must be bytes-like")
        for start, stop in committed_ranges:
            if (
                isinstance(start, bool)
                or isinstance(stop, bool)
                or start < 0
                or stop <= start
            ):
                raise ValueError("committed ranges must be non-empty non-negative intervals")
        canonical_ranges = () if cursor == 0 else ((0, cursor),)
        if committed_ranges != canonical_ranges:
            raise ValueError("committed ranges must be the canonical contiguous cursor prefix")
        provisional = cls(
            format_version=format_version,
            source_id=source_id,
            source_schema=source_schema,
            source_revision=source_revision,
            reducer_id=reducer_id,
            accumulator_schema=accumulator_schema,
            plan_digest=plan_digest,
            cursor=cursor,
            committed_ranges=committed_ranges,
            generation=generation,
            operation_token=operation_token,
            operation_digest=operation_digest,
            state=bytes(state),
            checksum="",
        )
        return replace(provisional, checksum=_checksum(provisional))

    def has_valid_checksum(self) -> bool:
        """Return whether the stored checksum matches the canonical record.

        :returns: ``True`` when ``checksum`` equals the SHA-256 digest of the
            canonical payload; ``False`` after any field or byte tampering.
        """

        return self.checksum == _checksum(self)

    def next_generation(
        self,
        *,
        cursor: int,
        committed_ranges: tuple[tuple[int, int], ...],
        operation_token: str,
        operation_digest: str,
        state: bytes,
    ) -> CheckpointRecord:
        """Return the immutable candidate for the next atomic CAS transition.

        Copies every identity field from ``self``, advances ``generation`` by
        one, and applies the new position, operation pair and state; the
        result is fully validated and checksummed, so it is ready to hand to
        ``CheckpointStore.compare_and_swap``.

        :param cursor: the new contiguous cursor (rows committed through).
        :param committed_ranges: the canonical committed ranges for the new
            cursor.
        :param operation_token: non-empty stable token of the operation.
        :param operation_digest: the operation digest recorded with the token.
        :param state: the new opaque accumulator state.
        :returns: the validated candidate record at ``generation + 1``.
        :raises ValueError: whatever :meth:`create` raises on the combined
            record.
        :raises TypeError: when the combined state is not bytes-like.
        """

        return self.create(
            format_version=self.format_version,
            source_id=self.source_id,
            source_schema=self.source_schema,
            source_revision=self.source_revision,
            reducer_id=self.reducer_id,
            accumulator_schema=self.accumulator_schema,
            plan_digest=self.plan_digest,
            cursor=cursor,
            committed_ranges=committed_ranges,
            generation=self.generation + 1,
            operation_token=operation_token,
            operation_digest=operation_digest,
            state=state,
        )


class CheckpointCommitUncertain(VeridistError, RuntimeError):
    """The store cannot say whether a requested CAS transition committed.

    It stays a ``RuntimeError`` so existing handlers keep working, and is also
    a :class:`~veridist.engine.errors.VeridistError` because it is part of the
    public store contract. It carries no failure code or context on purpose:
    the retry layer reconciles the ambiguity and never reports it directly.
    """


class CheckpointStore(Protocol):
    """Minimal atomic checkpoint protocol; implementations define durability.

    A store offers exactly two operations. :meth:`read` returns the current
    record or refuses — it never returns a partial or invented record.
    :meth:`compare_and_swap` replaces the record only while the stored
    generation still equals ``expected_generation``; the winner observes the
    candidate back, and a loser gets a typed conflict. Implementations define
    durability; an unanswerable commit surfaces as
    :class:`CheckpointCommitUncertain`, which the retry layer reconciles by
    re-reading rather than replaying.
    """

    def read(self) -> CheckpointRecord:
        """Return the current record, or raise the store's typed not-found failure."""
        ...

    def compare_and_swap(
        self,
        expected_generation: int,
        candidate: CheckpointRecord,
    ) -> CheckpointRecord:
        """Commit ``candidate`` iff the stored generation is ``expected_generation``.

        :param expected_generation: the generation the caller believes is stored.
        :param candidate: the record to commit.
        :returns: the committed record (the candidate on success).
        """
        ...


class InMemoryCheckpointStore:
    """Deterministic test double with no durability or cross-process guarantees.

    Holds exactly one record behind one :class:`threading.Lock`, so it is
    safe for concurrent in-process use, and its read/write counters make CAS
    behavior observable to tests. It never persists anything and must not be
    used to claim durability.
    """

    __slots__ = ("_lock", "_record", "_read_count", "_write_count")

    def __init__(self, initial: CheckpointRecord) -> None:
        """Seed the store with the initial record.

        :param initial: the record the store starts at (any generation).
        """

        self._record = initial
        self._lock = Lock()
        self._read_count = 0
        self._write_count = 0

    @property
    def read_count(self) -> int:
        """Return the number of :meth:`read` calls observed so far."""
        return self._read_count

    @property
    def write_count(self) -> int:
        """Return the number of successful :meth:`compare_and_swap` calls."""
        return self._write_count

    def read(self) -> CheckpointRecord:
        """Return the current record and count the read.

        :returns: the stored record, unchanged.
        """

        with self._lock:
            self._read_count += 1
            return self._record

    def compare_and_swap(
        self,
        expected_generation: int,
        candidate: CheckpointRecord,
    ) -> CheckpointRecord:
        """Commit ``candidate`` under the in-process generation CAS.

        :param expected_generation: the generation the caller believes is stored.
        :param candidate: the record to commit; must be at
            ``expected_generation + 1`` with a valid checksum.
        :returns: the committed record.
        :raises EngineContractError: ``CHECKPOINT_CONFLICT`` when the stored
            generation differs from ``expected_generation`` or the candidate
            is not adjacent to it; ``CHECKPOINT_CHECKSUM_MISMATCH`` when the
            candidate's checksum is invalid.

        Example::

            >>> from veridist.engine.checkpoint import (
            ...     CheckpointRecord,
            ...     EngineContractError,
            ...     InMemoryCheckpointStore,
            ... )
            >>> record = CheckpointRecord.create(
            ...     format_version=1, source_id="csv", source_schema="v1",
            ...     source_revision="rev-1", reducer_id="exp",
            ...     accumulator_schema="v1", plan_digest="plan", cursor=0,
            ...     committed_ranges=(), generation=0, operation_token=None,
            ...     operation_digest=None, state=b"",
            ... )
            >>> store = InMemoryCheckpointStore(record)
            >>> candidate = record.next_generation(
            ...     cursor=10,
            ...     committed_ranges=((0, 10),),
            ...     operation_token="op-1",
            ...     operation_digest="digest-1",
            ...     state=b"s",
            ... )
            >>> committed = store.compare_and_swap(record.generation, candidate)
            >>> committed.generation
            1
            >>> try:
            ...     store.compare_and_swap(0, candidate)
            ... except EngineContractError as exc:
            ...     print(exc.code.value)
            CHECKPOINT_CONFLICT
        """

        with self._lock:
            if self._record.generation != expected_generation:
                raise EngineContractError(
                    FailureCode.CHECKPOINT_CONFLICT,
                    {
                        "actual_generation": self._record.generation,
                        "expected_generation": expected_generation,
                    },
                )
            if candidate.generation != expected_generation + 1:
                raise EngineContractError(
                    FailureCode.CHECKPOINT_CONFLICT,
                    {
                        "candidate_generation": candidate.generation,
                        "expected_generation": expected_generation + 1,
                    },
                )
            if not candidate.has_valid_checksum():
                raise EngineContractError(FailureCode.CHECKPOINT_CHECKSUM_MISMATCH)
            self._record = candidate
            self._write_count += 1
            return self._record


class SQLiteCheckpointStore:
    """A local SQLite checkpoint store with transactional generation CAS.

    It is scoped to local filesystems and a single host. It is not an
    encryption, authentication, network-filesystem, or distributed-store API.

    Durability and process contract: every operation opens its own
    short-lived connection (so the database file stays deletable on Windows);
    write paths run in ``BEGIN IMMEDIATE`` transactions and set
    ``PRAGMA synchronous = FULL`` before committing; and read paths open
    ``mode=rw``, so a read can never create an empty file — even when the
    file is removed between the existence check and the open. A lost commit
    acknowledgement is reconciled by re-reading the store, never by blindly
    replaying the transition.
    """

    __slots__ = ("_path", "_timeout")

    def __init__(self, path: str | os.PathLike[str], *, timeout: float = 5.0) -> None:
        """Record the database location and the lock-wait timeout.

        This constructor performs no I/O: it never creates, opens or checks
        the file. Use :meth:`create` to claim a new store.

        :param path: the database file location.
        :param timeout: seconds to wait for a SQLite lock; positive.
        :raises ValueError: when ``timeout`` is not positive (``bool`` is
            rejected).
        """

        if isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self._path = Path(path)
        self._timeout = timeout

    @property
    def path(self) -> Path:
        """Return the local database location without placing it in diagnostics."""

        return self._path

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        """Open one connection; read-only opens use ``mode=rw`` and never create.

        :param read_only: when true, open with the ``mode=rw`` URI so SQLite
            refuses to create a missing database.
        :returns: an open connection with autocommit (``isolation_level=None``).
        :raises EngineContractError: ``CHECKPOINT_NOT_FOUND`` when a read-only
            open found no database file; otherwise ``CHECKPOINT_STORAGE_FAILED``
            with sqlite's machine-readable error name (never its free-text
            message) in the context.
        """

        connection: sqlite3.Connection | None = None
        try:
            if read_only:
                # ``mode=rw`` makes SQLite refuse to create the database: a read
                # path can never leave an empty file behind when the file is
                # missing (including one removed after the existence check).
                connection = sqlite3.connect(
                    self._path.absolute().as_uri() + "?mode=rw",
                    timeout=self._timeout,
                    isolation_level=None,
                    uri=True,
                )
            else:
                connection = sqlite3.connect(
                    self._path,
                    timeout=self._timeout,
                    isolation_level=None,
                )
            return connection
        except (OSError, sqlite3.Error) as error:
            if connection is not None:
                connection.close()
            if read_only and not self._path.exists():
                # The file was absent when the read-only open ran: there is no
                # store to read, exactly as when the existence check saw it first.
                raise EngineContractError(FailureCode.CHECKPOINT_NOT_FOUND) from None
            context = _sqlite_error_context(error) if isinstance(error, sqlite3.Error) else {}
            raise EngineContractError(FailureCode.CHECKPOINT_STORAGE_FAILED, context) from None

    @contextmanager
    def _opened(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Open one short-lived connection; durability is requested for writes only.

        Every operation uses its own connection (process safety, and the file
        stays deletable on Windows). ``PRAGMA synchronous = FULL`` is set only
        on write paths, where it governs fsync behaviour at commit; a read has
        nothing to make durable. It is issued before any transaction begins.
        Read paths open ``mode=rw`` so a missing database is refused, not created.
        """

        connection = self._connect(read_only=not write)
        try:
            if write:
                connection.execute("PRAGMA synchronous = FULL")
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        """Create the single-row ``checkpoint`` table inside the current transaction.

        The table enforces its singleton shape with
        ``CHECK (singleton = 1)`` on the primary key, so a second row can
        never be inserted even by a raw SQL path.
        """

        connection.execute(
            """
            CREATE TABLE checkpoint (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                format_version INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                payload TEXT NOT NULL,
                checksum TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def _commit(connection: sqlite3.Connection) -> None:
        """Commit one validated transaction; isolated for fault-injection evidence."""

        connection.execute("COMMIT")

    def _reconcile_uncertain_commit(
        self,
        expected_generation: int,
        candidate: CheckpointRecord,
    ) -> CheckpointRecord:
        """Resolve a lost commit acknowledgement without replaying the transition.

        Re-reads the store: if the observed record is exactly the candidate
        (generation, operation pair and checksum), the commit landed and the
        observed record is returned; if the observed generation moved past
        ``expected_generation`` without matching the candidate, another
        writer won and ``CHECKPOINT_CONFLICT`` is raised; anything else —
        including a store that cannot be read at all — stays genuinely
        uncertain and raises :class:`CheckpointCommitUncertain`, which the
        retry layer reconciles.

        :param expected_generation: the generation the CAS attempted from.
        :param candidate: the record the CAS attempted to commit.
        :returns: the observed record when it is provably the candidate.
        :raises EngineContractError: ``CHECKPOINT_CONFLICT`` on a moved
            generation.
        :raises CheckpointCommitUncertain: when the outcome cannot be proven.
        """

        try:
            observed = self.read()
        except EngineContractError:
            raise CheckpointCommitUncertain(
                "checkpoint commit acknowledgement is uncertain"
            ) from None
        if (
            observed.generation == candidate.generation
            and observed.operation_token == candidate.operation_token
            and observed.operation_digest == candidate.operation_digest
            and observed.checksum == candidate.checksum
        ):
            return observed
        if observed.generation != expected_generation:
            raise EngineContractError(FailureCode.CHECKPOINT_CONFLICT)
        raise CheckpointCommitUncertain("checkpoint commit acknowledgement is uncertain")

    @staticmethod
    def _encode(record: CheckpointRecord) -> tuple[str, str]:
        """Serialize a checksum-valid record for storage.

        :param record: the record to encode.
        :returns: ``(payload, checksum)`` strings ready for the row.
        :raises EngineContractError: ``CHECKPOINT_CHECKSUM_MISMATCH`` when
            the record's checksum is invalid — a corrupted record is never
            stored.
        """

        if not record.has_valid_checksum():
            raise EngineContractError(FailureCode.CHECKPOINT_CHECKSUM_MISMATCH)
        return _canonical_payload(record).decode("utf-8"), record.checksum

    @staticmethod
    def _decode(
        format_version: object,
        generation: object,
        payload: object,
        checksum: object,
    ) -> CheckpointRecord:
        """Rebuild a record from stored columns, verifying every layer.

        Checks, in order: the stored header types and ``format_version``; the
        payload decodes to a well-formed JSON object with the expected key
        types; the rebuilt record agrees with the stored header; and the
        rebuilt checksum equals the stored one.

        :raises EngineContractError: ``CHECKPOINT_FORMAT_UNSUPPORTED`` on an
            unknown format version; ``CHECKPOINT_DECODE_FAILED`` on any
            structural decode failure or header mismatch;
            ``CHECKPOINT_CHECKSUM_MISMATCH`` when the payload does not match
            the stored checksum.
        """

        if type(format_version) is not int or format_version != CHECKPOINT_FORMAT_VERSION:
            raise EngineContractError(FailureCode.CHECKPOINT_FORMAT_UNSUPPORTED)
        if type(generation) is not int or type(payload) is not str or type(checksum) is not str:
            raise EngineContractError(FailureCode.CHECKPOINT_DECODE_FAILED)
        try:
            value = json.loads(payload)
            if not isinstance(value, dict):
                raise ValueError("checkpoint payload is not an object")
            state = base64.b64decode(value["state"], validate=True)
            record = CheckpointRecord.create(
                format_version=value["format_version"],
                source_id=value["source_id"],
                source_schema=value["source_schema"],
                source_revision=value["source_revision"],
                reducer_id=value["reducer_id"],
                accumulator_schema=value["accumulator_schema"],
                plan_digest=value["plan_digest"],
                cursor=value["cursor"],
                committed_ranges=tuple(tuple(item) for item in value["committed_ranges"]),
                generation=value["generation"],
                operation_token=value["operation_token"],
                operation_digest=value["operation_digest"],
                state=state,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            raise EngineContractError(FailureCode.CHECKPOINT_DECODE_FAILED) from None
        if record.format_version != format_version or record.generation != generation:
            raise EngineContractError(FailureCode.CHECKPOINT_DECODE_FAILED)
        if record.checksum != checksum:
            raise EngineContractError(FailureCode.CHECKPOINT_CHECKSUM_MISMATCH)
        return record

    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        initial: CheckpointRecord,
        *,
        timeout: float = 5.0,
    ) -> SQLiteCheckpointStore:
        """Create a new store with the schema and initial row in one transaction.

        The file is claimed with an exclusive create (``O_CREAT | O_EXCL``) before
        anything opens it, so this call is always the one that made the file it
        writes: a store that already exists is ``CHECKPOINT_ALREADY_EXISTS`` and is
        never opened, written or removed by this call — not even by a creator whose
        existence check ran before another creator's commit. Any failure past the
        claim deletes the file this call made: a failed create leaves either no
        file, or a file holding a fully valid record. It never leaves a file with
        the table created but no row, or no table at all.

        :param path: the database file to claim; parent directories are created
            as needed.
        :param initial: the record to store as the initial generation.
        :param timeout: lock-wait timeout in seconds; positive.
        :returns: a store bound to the freshly claimed file.
        :raises EngineContractError: ``CHECKPOINT_ALREADY_EXISTS`` when the
            file or row already exists; ``CHECKPOINT_STORAGE_FAILED`` on any
            other I/O failure, including a directory in the way of the path
            even when the platform reports that collision as ``EEXIST`` — a
            directory cannot hold a store, and ``CHECKPOINT_ALREADY_EXISTS``
            describes a store that already exists at the path; whatever
            :meth:`CheckpointRecord.create` and :meth:`_encode` raise for an
            invalid initial record.

        Example::

            >>> import os
            >>> import tempfile
            >>> from veridist.engine.checkpoint import (
            ...     CheckpointRecord,
            ...     EngineContractError,
            ...     SQLiteCheckpointStore,
            ... )
            >>> record = CheckpointRecord.create(
            ...     format_version=1, source_id="csv", source_schema="v1",
            ...     source_revision="rev-1", reducer_id="exp",
            ...     accumulator_schema="v1", plan_digest="plan", cursor=0,
            ...     committed_ranges=(), generation=0, operation_token=None,
            ...     operation_digest=None, state=b"",
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "checkpoint.db")
            ...     store = SQLiteCheckpointStore.create(path, record)
            ...     loaded = store.read()
            ...     loaded == record
            True
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "checkpoint.db")
            ...     claimed = SQLiteCheckpointStore.create(path, record)
            ...     try:
            ...         SQLiteCheckpointStore.create(path, record)
            ...     except EngineContractError as exc:
            ...         print(exc.code.value)
            ...     print(claimed.path.name)
            CHECKPOINT_ALREADY_EXISTS
            checkpoint.db
        """

        store = cls(path, timeout=timeout)
        payload, checksum = store._encode(initial)
        try:
            store._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise EngineContractError(FailureCode.CHECKPOINT_STORAGE_FAILED) from None
        try:
            descriptor = os.open(store._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            if store._path.is_dir():
                # Some kernels and file systems surface the exclusive claim over
                # an existing directory as EEXIST instead of a directory-specific
                # errno. A directory cannot hold a checkpoint store file, so the
                # collision is a storage failure: CHECKPOINT_ALREADY_EXISTS
                # describes a store that already exists at the path, nothing else.
                raise EngineContractError(FailureCode.CHECKPOINT_STORAGE_FAILED) from None
            raise EngineContractError(FailureCode.CHECKPOINT_ALREADY_EXISTS) from None
        except OSError:
            raise EngineContractError(FailureCode.CHECKPOINT_STORAGE_FAILED) from None
        os.close(descriptor)
        try:
            with store._opened(write=True) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    store._create_schema(connection)
                    connection.execute(
                        "INSERT INTO checkpoint VALUES (1, ?, ?, ?, ?)",
                        (initial.format_version, initial.generation, payload, checksum),
                    )
                    store._commit(connection)
                except sqlite3.Error:
                    try:
                        connection.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
        except sqlite3.IntegrityError:
            # The claim made this file: whatever failed, it is this call's to remove.
            store._path.unlink(missing_ok=True)
            raise EngineContractError(FailureCode.CHECKPOINT_ALREADY_EXISTS) from None
        except sqlite3.OperationalError as error:
            store._path.unlink(missing_ok=True)
            if "already exists" in str(error).casefold():
                raise EngineContractError(FailureCode.CHECKPOINT_ALREADY_EXISTS) from None
            raise EngineContractError(
                FailureCode.CHECKPOINT_STORAGE_FAILED, _sqlite_error_context(error)
            ) from None
        except OSError:
            store._path.unlink(missing_ok=True)
            raise EngineContractError(FailureCode.CHECKPOINT_STORAGE_FAILED) from None
        return store

    def read(self) -> CheckpointRecord:
        """Return the stored record; never create the database.

        A missing file or missing singleton row raises ``CHECKPOINT_NOT_FOUND``;
        the read path opens ``mode=rw``, so even a file removed after the
        existence check cannot be created by this call.

        :returns: the decoded, checksum-verified record.
        :raises EngineContractError: ``CHECKPOINT_NOT_FOUND`` when no store
            exists; ``CHECKPOINT_STORAGE_FAILED`` on I/O failure; the decode
            failures of :meth:`_decode` on corruption.

        Example::

            >>> import os
            >>> import tempfile
            >>> from veridist.engine.checkpoint import (
            ...     EngineContractError,
            ...     SQLiteCheckpointStore,
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     absent = os.path.join(directory, "absent.db")
            ...     store = SQLiteCheckpointStore(absent)
            ...     try:
            ...         store.read()
            ...     except EngineContractError as exc:
            ...         print(exc.code.value)
            ...     print(os.path.exists(absent))
            CHECKPOINT_NOT_FOUND
            False
        """

        if not self._path.exists():
            raise EngineContractError(FailureCode.CHECKPOINT_NOT_FOUND)
        try:
            with self._opened() as connection:
                row = connection.execute(
                    "SELECT format_version, generation, payload, checksum "
                    "FROM checkpoint WHERE singleton = 1"
                ).fetchone()
        except sqlite3.Error as error:
            raise EngineContractError(
                FailureCode.CHECKPOINT_STORAGE_FAILED, _sqlite_error_context(error)
            ) from None
        if row is None:
            raise EngineContractError(FailureCode.CHECKPOINT_NOT_FOUND)
        return self._decode(*row)

    def compare_and_swap(
        self,
        expected_generation: int,
        candidate: CheckpointRecord,
    ) -> CheckpointRecord:
        """Commit ``candidate`` under the durable generation CAS.

        The transition runs in one ``BEGIN IMMEDIATE`` transaction with
        ``PRAGMA synchronous = FULL``: the row is updated only while its
        generation still equals ``expected_generation``, and the commit is
        fsync-governed. If the commit acknowledgement is lost, the result is
        reconciled by re-reading (see :meth:`_reconcile_uncertain_commit`)
        rather than replayed.

        :param expected_generation: the generation the caller believes is
            stored; non-negative.
        :param candidate: the record to commit; must be at
            ``expected_generation + 1`` with a valid checksum.
        :returns: the committed record.
        :raises ValueError: when ``expected_generation`` is negative (or a
            ``bool``).
        :raises EngineContractError: ``CHECKPOINT_CONFLICT`` on a generation
            mismatch; ``CHECKPOINT_CHECKSUM_MISMATCH`` on a corrupted
            candidate; ``CHECKPOINT_STORAGE_FAILED`` on I/O failure.
        """

        if isinstance(expected_generation, bool) or expected_generation < 0:
            raise ValueError("expected_generation must be non-negative")
        if candidate.generation != expected_generation + 1:
            raise EngineContractError(FailureCode.CHECKPOINT_CONFLICT)
        payload, checksum = self._encode(candidate)
        acknowledgement_lost = False
        try:
            with self._opened(write=True) as connection:
                connection.execute("BEGIN IMMEDIATE")
                updated = connection.execute(
                    """
                    UPDATE checkpoint
                    SET format_version = ?, generation = ?, payload = ?, checksum = ?
                    WHERE singleton = 1 AND generation = ?
                    """,
                    (
                        candidate.format_version,
                        candidate.generation,
                        payload,
                        checksum,
                        expected_generation,
                    ),
                ).rowcount
                if updated != 1:
                    connection.execute("ROLLBACK")
                    raise EngineContractError(FailureCode.CHECKPOINT_CONFLICT)
                try:
                    self._commit(connection)
                except sqlite3.Error:
                    try:
                        connection.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    acknowledgement_lost = True
        except EngineContractError:
            raise
        except sqlite3.Error as error:
            raise EngineContractError(
                FailureCode.CHECKPOINT_STORAGE_FAILED, _sqlite_error_context(error)
            ) from None
        if acknowledgement_lost:
            return self._reconcile_uncertain_commit(expected_generation, candidate)
        return candidate