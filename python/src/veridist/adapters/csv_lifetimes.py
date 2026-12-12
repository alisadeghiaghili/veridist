"""Strict sequential CSV lifetime ingestion with no dialect or type inference.

The adapter reads exactly one pass of one declared file: the header must be
the two exact column names the caller declared (no reordering, no extras, no
duplicates), every record must be two cells -- a time literal matching a
fixed grammar and the event token ``1`` or ``0`` -- and nothing else is
inferred: no delimiter sniffing, no dialect detection, no type coercion
beyond ``float``. Chunks are bounded by retained object-graph bytes (not
serialized file bytes), delivered in row order with a stable
``row_start``/``row_stop`` envelope, and the terminal record count parsed
through EOF is recorded independently of what any consumer does with the
chunks. Every failure is a :class:`CsvLifetimeAdapterError` from the closed
engine code taxonomy with a redacted context -- a reason from the fixed
vocabulary, a lifecycle phase, a mutation status, and at most the failing
record offset -- never a path, a header cell or a raw value.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import StrEnum
from io import BufferedIOBase, TextIOWrapper
from math import isfinite
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from veridist.domain.lifetimes import ExactLifetime, LifetimeObservation, RightCensoredLifetime
from veridist.engine.data_source import DataSourceMetadata, Replayability
from veridist.engine.delivery import ChunkEnvelope
from veridist.engine.errors import EngineContractError, FailureCode
from veridist.engine.pass_budget import PassEnforcer
from veridist.engine.provenance import PublicSourceId, SourceMutationStatus

CSV_SCHEMA_VERSION = "1"
_TIME = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_CHUNK_ID = re.compile(r"chk_[0-9a-f]{32}")
_CSV_FAILURE_CODES = frozenset(
    {
        FailureCode.SOURCE_OPEN_FAILED,
        FailureCode.SOURCE_DECODE_FAILED,
        FailureCode.SOURCE_SCHEMA_INVALID,
        FailureCode.SOURCE_ROW_INVALID,
        FailureCode.CHUNK_TOO_LARGE,
        FailureCode.SOURCE_REVISION_MISMATCH,
        FailureCode.SOURCE_REVISION_UNAVAILABLE,
    }
)
_REASONS = frozenset(
    {
        "open_failed",
        "invalid_utf8",
        "header_missing",
        "header_duplicate",
        "header_columns_mismatch",
        "blank_record",
        "malformed_record",
        "invalid_time",
        "invalid_event_token",
        "record_too_large",
        "source_mutated",
        "identity_unavailable",
    }
)


class CsvAdapterFailurePhase(StrEnum):
    """Lifecycle phase assigned by the adapter, never inferred from yielded rows."""

    PREFLIGHT = "preflight"
    DELIVERY = "delivery"
    FINALIZATION = "finalization"


class CsvBinarySource(Protocol):
    """A replayable, testable binary source seam.

    The adapter calls ``open_binary`` once per iterator acquisition and
    ``identity`` before and after the pass to detect mid-read mutation; an
    implementation that cannot provide an identity makes the adapter fail with
    ``SOURCE_REVISION_UNAVAILABLE`` rather than skip the check. The local
    filesystem implementation is :class:`_FilesystemCsvSource`.
    """

    def open_binary(self, path: Path) -> BinaryIO:
        """Open a fresh binary stream for one iterator acquisition."""

    def identity(self, path: Path) -> object:
        """Return an opaque best-effort identity snapshot."""


class _FilesystemCsvSource:
    """Private local-file source; its path/identity never enters public output."""

    def open_binary(self, path: Path) -> BinaryIO:
        """Open the file in binary read mode for one acquisition."""
        return path.open("rb")

    def identity(self, path: Path) -> object:
        """Return a cheap OS-reported identity snapshot, not a content hash.

        The tuple is ``(st_dev, st_ino, st_size, st_mtime_ns)``. Two snapshots
        comparing equal is reported upstream as
        :attr:`~veridist.engine.provenance.SourceMutationStatus.VERIFIED_UNCHANGED`,
        but it only means those four OS-reported values did not change; it is
        not a guarantee that the file's bytes are identical, since a rewrite
        that preserves device, inode, size, and modification time is not
        detected.
        """

        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True, slots=True)
class CsvLifetimeSchema:
    """Exact names of the two CSV columns accepted by this adapter.

    The file's header row must equal ``[time_column, event_observed_column]``
    in that order: no extra columns, no reordering, no duplicates, and no
    case or whitespace folding.

    :param time_column: the header cell naming the time column.
    :param event_observed_column: the header cell naming the event column.
    :raises ValueError: when either name is not a non-empty string, or the
        two names are equal.

    Example::

        >>> from veridist.adapters.csv_lifetimes import CsvLifetimeSchema
        >>> schema = CsvLifetimeSchema("time", "event_observed")
        >>> schema.time_column
        'time'
        >>> try:
        ...     CsvLifetimeSchema("time", "time")
        ... except ValueError as error:
        ...     print(error)
        CSV column names must be distinct
    """

    time_column: str
    event_observed_column: str

    def __post_init__(self) -> None:
        """Require two distinct non-empty built-in strings."""
        for value in (self.time_column, self.event_observed_column):
            if not isinstance(value, str) or not value:
                raise ValueError("CSV column names must be non-empty strings")
        if self.time_column == self.event_observed_column:
            raise ValueError("CSV column names must be distinct")


@dataclass(frozen=True, slots=True)
class CsvLifetimeLimits:
    """Logical retained-payload limits for sequential CSV delivery.

    Both counts are CPython retained object-graph bytes -- the memory a chunk
    and its parsed observations retain while buffered, as measured by
    :func:`retained_object_graph_bytes` -- not serialized file bytes and not
    process RSS.

    :param chunk_bytes: the maximum retained bytes of one delivered chunk.
    :param max_inflight_bytes: the maximum retained bytes buffered at once;
        must cover at least one chunk.
    :raises TypeError: when either value is not a built-in integer (``bool``
        is refused).
    :raises ValueError: when either value is not positive, or
        ``max_inflight_bytes`` is smaller than ``chunk_bytes``.

    Example::

        >>> from veridist.adapters.csv_lifetimes import CsvLifetimeLimits
        >>> CsvLifetimeLimits.default()
        CsvLifetimeLimits(chunk_bytes=65536, max_inflight_bytes=65536)
    """

    chunk_bytes: int
    max_inflight_bytes: int

    def __post_init__(self) -> None:
        """Require two positive built-in integers with inflight covering one chunk."""
        for value in (self.chunk_bytes, self.max_inflight_bytes):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("CSV byte limits must be built-in integers")
            if value <= 0:
                raise ValueError("CSV byte limits must be positive")
        if self.max_inflight_bytes < self.chunk_bytes:
            raise ValueError("max_inflight_bytes must cover one chunk")

    @staticmethod
    def default() -> CsvLifetimeLimits:
        """Return the default byte limits: 65,536 for chunk and inflight bytes.

        The unit is CPython retained object-graph bytes, as measured by
        :func:`retained_object_graph_bytes` -- the memory a chunk and its
        parsed observations retain while buffered -- not serialized file
        bytes, not process RSS, and not any other platform byte count.
        """

        return CsvLifetimeLimits(65_536, 65_536)


class CsvLifetimeAdapterError(EngineContractError):
    """Typed redacted adapter failure from the closed engine code taxonomy.

    The public context carries only ``reason`` -- one of the fixed vocabulary
    ``open_failed``, ``invalid_utf8``, ``header_missing``, ``header_duplicate``,
    ``header_columns_mismatch``, ``blank_record``, ``malformed_record``,
    ``invalid_time``, ``invalid_event_token``, ``record_too_large``,
    ``source_mutated``, ``identity_unavailable`` -- and, for row-level
    failures, the zero-based ``record_offset``. A path, a header cell or a raw
    value never enters the context.

    :param code: a :class:`~veridist.engine.errors.FailureCode` from the CSV
        taxonomy: ``SOURCE_OPEN_FAILED``, ``SOURCE_DECODE_FAILED``,
        ``SOURCE_SCHEMA_INVALID``, ``SOURCE_ROW_INVALID``, ``CHUNK_TOO_LARGE``,
        ``SOURCE_REVISION_MISMATCH`` or ``SOURCE_REVISION_UNAVAILABLE``.
    :param reason: the redacted reason token; must be in the vocabulary above.
    :param phase: the lifecycle phase the failure belongs to; defaults to
        :attr:`CsvAdapterFailurePhase.PREFLIGHT`.
    :param mutation_status: the source's identity-verification status;
        defaults to :attr:`~veridist.engine.provenance.SourceMutationStatus.NOT_CHECKED`.
    :param record_offset: the zero-based offset of the failing record, when
        the failure is row-level.
    :raises ValueError: when ``code`` or ``reason`` is outside its closed
        vocabulary, or ``record_offset`` is negative.
    :raises TypeError: when ``phase`` or ``mutation_status`` is not its exact
        enum type, or ``record_offset`` is not an integer (``bool`` refused).

    Example::

        >>> from veridist.adapters.csv_lifetimes import (
        ...     CsvAdapterFailurePhase,
        ...     CsvLifetimeAdapterError,
        ... )
        >>> from veridist.engine.errors import FailureCode
        >>> error = CsvLifetimeAdapterError(
        ...     FailureCode.SOURCE_ROW_INVALID, reason="invalid_time"
        ... )
        >>> error.code.value
        'SOURCE_ROW_INVALID'
        >>> error.phase is CsvAdapterFailurePhase.PREFLIGHT
        True
    """

    def __init__(
        self,
        code: FailureCode,
        *,
        reason: str,
        phase: CsvAdapterFailurePhase = CsvAdapterFailurePhase.PREFLIGHT,
        mutation_status: SourceMutationStatus = SourceMutationStatus.NOT_CHECKED,
        record_offset: int | None = None,
    ) -> None:
        """Validate the closed vocabularies and assemble the redacted context."""
        if code not in _CSV_FAILURE_CODES:
            raise ValueError("unsupported CSV adapter failure code")
        if reason not in _REASONS:
            raise ValueError("unsupported CSV adapter failure reason")
        if type(phase) is not CsvAdapterFailurePhase:
            raise TypeError("phase must be CsvAdapterFailurePhase")
        if type(mutation_status) is not SourceMutationStatus:
            raise TypeError("mutation_status must be SourceMutationStatus")
        self.phase = phase
        self.mutation_status = mutation_status
        # Phase is typed metadata on the exception, not public diagnostic
        # context.  Keeping context restricted prevents a lifecycle refactor
        # from expanding the redacted failure payload.
        context: dict[str, object] = {"reason": reason}
        if record_offset is not None:
            if isinstance(record_offset, bool) or not isinstance(record_offset, int):
                raise TypeError("record_offset must be an integer")
            if record_offset < 0:
                raise ValueError("record_offset must be non-negative")
            context["record_offset"] = record_offset
        super().__init__(code, context)

    def with_mutation_status(self, status: SourceMutationStatus) -> CsvLifetimeAdapterError:
        """Return a fresh error carrying a later identity-verification fact.

        :param status: the mutation status learned after the failure was
            first recorded (for example ``VERIFIED_UNCHANGED`` once the
            before/after identity snapshots agree).
        :returns: a new :class:`CsvLifetimeAdapterError` with the same code,
            reason, phase and record offset, and the new ``status``.
        """
        offset = self.context.get("record_offset")
        return CsvLifetimeAdapterError(
            self.code,
            reason=cast(str, self.context["reason"]),
            phase=self.phase,
            mutation_status=status,
            record_offset=cast(int | None, offset),
        )


@dataclass(frozen=True, slots=True)
class CsvLifetimeChunk:
    """One bounded parsed chunk with no raw CSV cells or source path.

    :param envelope: the chunk's stable identity and retained-byte accounting;
        an exact :class:`~veridist.engine.delivery.ChunkEnvelope`.
    :param observations: the parsed records in row order, a tuple of
        :class:`~veridist.domain.lifetimes.ExactLifetime` or
        :class:`~veridist.domain.lifetimes.RightCensoredLifetime`.
    :param retained_payload_bytes: the chunk's measured retained graph size;
        must equal ``envelope.byte_size``.
    :raises TypeError: when any field has the wrong exact type, or an
        observation is not one of the two lifetime types.
    :raises ValueError: when ``retained_payload_bytes`` is not positive, the
        envelope's row range does not match the observations, or the envelope's
        byte size does not equal ``retained_payload_bytes``.

    Example::

        >>> from veridist.adapters.csv_lifetimes import CsvLifetimeChunk
        >>> from veridist.domain.lifetimes import ExactLifetime
        >>> from veridist.engine.delivery import ChunkEnvelope
        >>> envelope = ChunkEnvelope(
        ...     "src_0123456789abcdef0123456789abcdef", "chk_" + "0" * 32, 0, 0, 1, 64
        ... )
        >>> chunk = CsvLifetimeChunk(envelope, (ExactLifetime(1.0),), 64)
        >>> chunk.envelope.row_count
        1
    """

    envelope: ChunkEnvelope
    observations: tuple[LifetimeObservation, ...]
    retained_payload_bytes: int

    def __post_init__(self) -> None:
        """Enforce the exact types, the row-range agreement and the byte agreement."""
        if type(self.envelope) is not ChunkEnvelope:
            raise TypeError("envelope must be ChunkEnvelope")
        if type(self.observations) is not tuple:
            raise TypeError("observations must be a tuple")
        if any(
            type(item) not in {ExactLifetime, RightCensoredLifetime} for item in self.observations
        ):
            raise TypeError("observations must be lifetime observations")
        if isinstance(self.retained_payload_bytes, bool) or not isinstance(
            self.retained_payload_bytes, int
        ):
            raise TypeError("retained_payload_bytes must be an integer")
        if self.retained_payload_bytes <= 0:
            raise ValueError("retained_payload_bytes must be positive")
        if self.envelope.row_count != len(self.observations):
            raise ValueError("envelope range must match observations")
        if self.envelope.byte_size != self.retained_payload_bytes:
            raise ValueError("envelope byte size must equal retained payload bytes")


def retained_object_graph_bytes(value: object) -> int:
    """Return closed owned-object accounting for a chunk's retained graph.

    Walks the object once by identity, counting ``sys.getsizeof`` of every
    owned tuple slot and dataclass field it reaches and nothing else: shared
    or referenced objects outside the chunk (modules, classes, interned
    singletons) are never counted, so the number is a closed budget for the
    chunk, not a process measurement.

    :param value: the object whose retained graph to account for -- typically
        a :class:`CsvLifetimeChunk`.
    :returns: the total owned graph size in bytes.

    Example::

        >>> from veridist.adapters.csv_lifetimes import retained_object_graph_bytes
        >>> retained_object_graph_bytes((1, 2)) >= retained_object_graph_bytes(())
        True
    """

    seen: set[int] = set()

    def visit(item: object) -> int:
        """Account one owned object, recursing into tuples and dataclass fields."""
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        if isinstance(item, type) or isinstance(item, type(sys)):
            return 0
        total = sys.getsizeof(item)
        if type(item) is tuple:
            return total + sum(visit(child) for child in item)
        if is_dataclass(item) and not isinstance(item, type):
            return total + sum(visit(getattr(item, field.name)) for field in fields(item))
        return total

    return visit(value)


@dataclass(frozen=True, slots=True)
class CsvLifetimeAdapter:
    """Family-neutral strict CSV source with replayable sequential chunks.

    One adapter instance is contracted to exactly one source pass: the pass
    enforcer reserves the single allowed pass before the file is even opened,
    so a second :meth:`iter_chunks` acquisition is refused without a second
    open or a hidden retry. Delivery is bounded, ordered and self-verifying:
    chunks carry a stable ``(row_start, row_stop)`` range and a measured
    retained-byte size, and the terminal record count parsed through EOF is
    recorded independently of what any consumer does with the chunks.

    :param path: the CSV file; a ``pathlib.Path``, ``str`` or
        ``os.PathLike[str]``.
    :param schema: the exact two column names the header must declare.
    :param source_id: the opaque ``src_`` pseudonym every envelope carries.
    :param limits: the retained-payload byte limits for delivery.
    :param opener: an optional test seam implementing :class:`CsvBinarySource`;
        ``None`` reads the local filesystem.
    :raises TypeError: when any field has the wrong exact type, or ``opener``
        does not define ``open_binary`` and ``identity``.
    :raises ValueError: when a schema or limits field violates its own
        contract.

    See :meth:`iter_chunks` for the failure taxonomy and a worked example.
    """

    path: Path | str | os.PathLike[str]
    schema: CsvLifetimeSchema
    source_id: PublicSourceId
    limits: CsvLifetimeLimits
    opener: CsvBinarySource | None = None
    _estimated_fixed_bytes: int = field(init=False, repr=False, compare=False)
    _passes: PassEnforcer = field(init=False, repr=False, compare=False)
    _terminal_record_count: int | None = field(init=False, repr=False, compare=False)
    _exact_lifetime_bytes: int = field(init=False, repr=False, compare=False)
    _censored_lifetime_bytes: int = field(init=False, repr=False, compare=False)
    _exact_lifetime_needs_single_check: bool = field(init=False, repr=False, compare=False)
    _censored_lifetime_needs_single_check: bool = field(init=False, repr=False, compare=False)
    _tuple_slot_bytes: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Normalize the path, validate every field and precompute the size caches.

        The conservative per-record chunk-size caches are built here once, and
        the value-independence of the retained lifetime-object sizes is
        asserted against sampled floats before anything relies on it.
        """
        if not isinstance(self.path, Path):
            if isinstance(self.path, str | os.PathLike):
                object.__setattr__(self, "path", Path(self.path))
            else:
                raise TypeError("path must be a pathlib.Path, str, or os.PathLike[str]")
        if type(self.schema) is not CsvLifetimeSchema:
            raise TypeError("schema must be CsvLifetimeSchema")
        if type(self.source_id) is not PublicSourceId:
            raise TypeError("source_id must be PublicSourceId")
        if type(self.limits) is not CsvLifetimeLimits:
            raise TypeError("limits must be CsvLifetimeLimits")
        if self.opener is not None:
            if not callable(getattr(self.opener, "open_binary", None)):
                raise TypeError("opener must define open_binary")
            if not callable(getattr(self.opener, "identity", None)):
                raise TypeError("opener must define identity")
        object.__setattr__(self, "_passes", PassEnforcer(max_passes=1))
        object.__setattr__(self, "_terminal_record_count", None)
        empty_envelope = ChunkEnvelope(
            source_id=self.source_id.value,
            chunk_id=_chunk_id(self.source_id, 0, 0),
            sequence_number=0,
            row_start=0,
            row_stop=0,
            byte_size=1,
        )
        fixed = retained_object_graph_bytes(CsvLifetimeChunk(empty_envelope, (), 1))
        # `retained_object_graph_bytes` deduplicates by object identity, and
        # CPython's small-int cache means a chunk's envelope fields (offset,
        # sequence number, byte size) can share objects with each other --
        # or not -- depending on their actual values, in a way the
        # all-zero probe above does not reproduce. An exhaustive sweep over
        # realistic offsets, sequence numbers, and byte sizes found that
        # swing to be at most one machine int's worth (28 bytes on a 64-bit
        # build); the padding below is nearly three times that, so it stays
        # a genuine over-estimate with a wide margin. It is still never
        # treated as exact: it is always re-verified against a real
        # measurement before a chunk boundary decision is final (see
        # `_read_chunks`).
        fixed += 80
        object.__setattr__(self, "_estimated_fixed_bytes", fixed)

        # `ExactLifetime`/`RightCensoredLifetime` each hold exactly one
        # built-in `float` field, and CPython's float object size does not
        # depend on the float's value, so the retained graph size of either
        # type is a per-type constant. Measuring it once here -- instead of
        # on every parsed row -- is the whole point of this cache; the
        # sampled values below are not just a correctness check, they prove
        # the invariant the cache depends on actually holds before anything
        # relies on it. Unlike small ints, built-in floats are not
        # value-cached by CPython, so this measurement is not subject to
        # the identity-sharing swing described above.
        exact_bytes = retained_object_graph_bytes(ExactLifetime(1.0))
        censored_bytes = retained_object_graph_bytes(RightCensoredLifetime(1.0))
        for sample in (0.0, 1e-300, 1.0, 123456.789, 1e300):
            if retained_object_graph_bytes(ExactLifetime(sample)) != exact_bytes:
                raise AssertionError(
                    "ExactLifetime's retained object-graph size must not depend on "
                    "its float value"
                )
            if retained_object_graph_bytes(RightCensoredLifetime(sample)) != censored_bytes:
                raise AssertionError(
                    "RightCensoredLifetime's retained object-graph size must not "
                    "depend on its float value"
                )
        object.__setattr__(self, "_exact_lifetime_bytes", exact_bytes)
        object.__setattr__(self, "_censored_lifetime_bytes", censored_bytes)

        # Conservative (over-estimating, never under-estimating) single-record
        # chunk size, built the same way `_estimated_chunk_bytes` is: it is
        # safe to skip the exact per-row check below whenever this constant
        # already fits comfortably inside the declared limit.
        tuple_slot_bytes = sys.getsizeof((None,)) - sys.getsizeof(())
        object.__setattr__(self, "_tuple_slot_bytes", tuple_slot_bytes)
        object.__setattr__(
            self,
            "_exact_lifetime_needs_single_check",
            fixed + tuple_slot_bytes + exact_bytes > self.limits.chunk_bytes,
        )
        object.__setattr__(
            self,
            "_censored_lifetime_needs_single_check",
            fixed + tuple_slot_bytes + censored_bytes > self.limits.chunk_bytes,
        )

    @property
    def passes(self) -> PassEnforcer:
        """Expose this adapter's own single-pass enforcer for provenance snapshots.

        This is the enforcer actually consulted by :meth:`iter_chunks`, so its
        ``observation`` reflects how many times this adapter's source was
        really acquired -- unlike a pass enforcer created fresh around a
        caller-side iterator, which can only ever report one pass regardless
        of what the adapter itself did.
        """

        return self._passes

    @property
    def terminal_record_count(self) -> int | None:
        """Return the number of records parsed through EOF, or ``None`` before then.

        This is recorded independently of the chunks actually delivered to a
        caller, so a delivery-layer validator can compare the two and detect a
        chunk silently dropped between parsing and delivery, instead of only
        ever re-deriving its expectation from the same chunks it already
        accepted. A tolerated trailing blank record is not a record: the count
        stops at the first of them, so the accepted data prefix matches it.
        """

        return self._terminal_record_count

    @property
    def metadata(self) -> DataSourceMetadata:
        """Expose source planning facts without a file path or private revision."""

        return DataSourceMetadata(
            source_id=self.source_id.value,
            schema_version=CSV_SCHEMA_VERSION,
            provenance_schema_version="1",
            replayability=Replayability.SINGLE_PASS,
            redaction_reason="hash_unavailable",
        )

    def iter_chunks(self) -> Iterator[CsvLifetimeChunk]:
        """Parse one fresh source pass into bounded, ordered lifetime chunks.

        The generator reserves the single allowed pass, opens the source
        exactly once, validates the header against the declared schema, parses
        every record under the strict grammar, and yields chunks whose
        retained size was measured -- never estimated -- at each boundary. The
        source's identity snapshot is compared before and after the pass, so a
        file that mutated mid-read fails with ``SOURCE_REVISION_MISMATCH`` and
        ``MISMATCH_DETECTED``; a row-level failure is raised only after that
        re-check, carrying ``VERIFIED_UNCHANGED`` when the snapshots agree.

        :returns: an iterator of :class:`CsvLifetimeChunk` in row order; the
            final chunk may be shorter than the byte limit.
        :raises CsvLifetimeAdapterError: every failure in the closed
            taxonomy: ``SOURCE_OPEN_FAILED`` (the file cannot be opened),
            ``SOURCE_SCHEMA_INVALID`` (header missing, duplicated, or not the
            exact declared columns), ``SOURCE_ROW_INVALID`` (malformed record,
            blank record before EOF, bad time literal or bad event token),
            ``CHUNK_TOO_LARGE`` (one record alone exceeds ``limits.chunk_bytes``),
            ``SOURCE_REVISION_MISMATCH`` (the file mutated during the pass),
            or ``SOURCE_REVISION_UNAVAILABLE`` (the identity snapshot could
            not be taken). Each carries the redacted reason, phase, mutation
            status and, for row failures, the record offset.
        :raises TypeError: when the opener returns a stream that is not binary
            readable.

        Example::

            >>> import tempfile
            >>> from pathlib import Path
            >>> from veridist.adapters.csv_lifetimes import (
            ...     CsvLifetimeAdapter,
            ...     CsvLifetimeAdapterError,
            ...     CsvLifetimeLimits,
            ...     CsvLifetimeSchema,
            ... )
            >>> from veridist.engine.provenance import PublicSourceId
            >>> source_id = PublicSourceId("src_0123456789abcdef0123456789abcdef")
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = Path(directory) / "lifetimes.csv"
            ...     _ = path.write_text("time,event_observed\\n1.0,1\\n2.5,0\\n", encoding="utf-8")
            ...     adapter = CsvLifetimeAdapter(
            ...         path,
            ...         CsvLifetimeSchema("time", "event_observed"),
            ...         source_id,
            ...         CsvLifetimeLimits(4096, 4096),
            ...     )
            ...     chunks = list(adapter.iter_chunks())
            >>> [chunk.envelope.row_count for chunk in chunks]
            [2]
            >>> chunks[0].observations[0].time == 1.0
            True
            >>> chunks[0].retained_payload_bytes <= 4096
            True
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     bad = Path(directory) / "bad.csv"
            ...     _ = bad.write_text("time,event_observed\\n1,maybe\\n", encoding="utf-8")
            ...     bad_adapter = CsvLifetimeAdapter(
            ...         bad,
            ...         CsvLifetimeSchema("time", "event_observed"),
            ...         source_id,
            ...         CsvLifetimeLimits(4096, 4096),
            ...     )
            ...     try:
            ...         list(bad_adapter.iter_chunks())
            ...     except CsvLifetimeAdapterError as error:
            ...         print(error.code.value, error.context["reason"])
            SOURCE_ROW_INVALID invalid_event_token
        """

        # Reserve before opening: a second acquisition is rejected without a
        # second source open or a hidden retry.
        self._passes.begin_pass((None,))
        source = self.opener if self.opener is not None else _FilesystemCsvSource()
        resolved_path = cast(Path, self.path)
        open_failure: CsvLifetimeAdapterError | None = None
        try:
            binary = source.open_binary(resolved_path)
        except OSError:
            open_failure = CsvLifetimeAdapterError(
                FailureCode.SOURCE_OPEN_FAILED,
                reason="open_failed",
                phase=CsvAdapterFailurePhase.PREFLIGHT,
            )
            binary = None
        if open_failure is not None:
            raise open_failure
        assert binary is not None
        text: TextIOWrapper | None = None
        primary_error: BaseException | None = None
        translated: CsvLifetimeAdapterError | None = None
        try:
            before_identity, identity_failure = _identity_or_failure(
                source, resolved_path, binary=binary
            )
            if identity_failure is not None:
                raise identity_failure
            if not isinstance(binary, BufferedIOBase) and not hasattr(binary, "read"):
                raise TypeError("source must return a binary readable stream")
            text = TextIOWrapper(binary, encoding="utf-8-sig", newline="")
            reader = cast(Iterator[list[str]], csv.reader(text, strict=True))
            header = self._read_header(reader)
            self._validate_header(header)
            semantic_failure = yield from self._read_chunks(reader)
            after_identity, identity_failure = _identity_or_failure(
                source, resolved_path, phase=CsvAdapterFailurePhase.FINALIZATION
            )
            if identity_failure is not None:
                raise identity_failure
            if after_identity != before_identity:
                raise CsvLifetimeAdapterError(
                    FailureCode.SOURCE_REVISION_MISMATCH,
                    reason="source_mutated",
                    phase=CsvAdapterFailurePhase.FINALIZATION,
                    mutation_status=SourceMutationStatus.MISMATCH_DETECTED,
                )
            if semantic_failure is not None:
                raise semantic_failure.with_mutation_status(SourceMutationStatus.VERIFIED_UNCHANGED)
        except UnicodeDecodeError as error:
            primary_error = error
            translated = CsvLifetimeAdapterError(
                FailureCode.SOURCE_DECODE_FAILED,
                reason="invalid_utf8",
                phase=CsvAdapterFailurePhase.DELIVERY,
            )
        except csv.Error as error:
            primary_error = error
            translated = CsvLifetimeAdapterError(
                FailureCode.SOURCE_ROW_INVALID,
                reason="malformed_record",
                phase=CsvAdapterFailurePhase.DELIVERY,
            )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                if text is not None:
                    text.close()
                else:
                    binary.close()
            except Exception:
                if primary_error is None:
                    raise
        if translated is not None:
            raise translated

    def _read_header(self, reader: Iterator[list[str]]) -> list[str]:
        """Read the header row, or fail with ``header_missing`` on an empty file."""
        failure: CsvLifetimeAdapterError | None = None
        try:
            return next(reader)
        except StopIteration:
            failure = CsvLifetimeAdapterError(
                FailureCode.SOURCE_SCHEMA_INVALID,
                reason="header_missing",
                phase=CsvAdapterFailurePhase.PREFLIGHT,
            )
        assert failure is not None
        raise failure

    def _validate_header(self, header: list[str]) -> None:
        """Require the exact declared columns: no duplicates, no extras, exact order.

        :raises CsvLifetimeAdapterError: ``header_duplicate`` when a name
            repeats, ``header_columns_mismatch`` when the header is not
            ``[time_column, event_observed_column]``.
        """
        if len(header) != len(set(header)):
            raise CsvLifetimeAdapterError(
                FailureCode.SOURCE_SCHEMA_INVALID,
                reason="header_duplicate",
                phase=CsvAdapterFailurePhase.PREFLIGHT,
            )
        if header != [self.schema.time_column, self.schema.event_observed_column]:
            raise CsvLifetimeAdapterError(
                FailureCode.SOURCE_SCHEMA_INVALID,
                reason="header_columns_mismatch",
                phase=CsvAdapterFailurePhase.PREFLIGHT,
            )

    def _read_chunks(
        self, reader: Iterator[list[str]]
    ) -> Generator[CsvLifetimeChunk, None, CsvLifetimeAdapterError | None]:
        """Parse records into bounded chunks, deferring one row-level failure to EOF.

        A blank record is only valid as the very last thing in the file; its
        offset stays undecided until a later row proves it was not trailing or
        the reader reaches EOF. The first row-level failure is recorded and
        the parse continues to EOF -- so the terminal record count stays
        honest about what was really read -- and the failure is returned, not
        raised, for :meth:`iter_chunks` to raise after the identity re-check.
        """
        records: list[LifetimeObservation] = []
        record_bytes = 0
        start = 0
        record_offset = 0
        sequence = 0
        failure: CsvLifetimeAdapterError | None = None
        # A blank record is only valid when it is the last thing in the file
        # (for example a trailing "\r\n\r\n" an editor or spreadsheet added).
        # Its offset is held here, undecided, until either a later row proves
        # it was not actually trailing (and it fails at this offset) or the
        # reader reaches EOF (and it is silently dropped).
        pending_blank_offset: int | None = None
        for row in reader:
            if not row:
                if pending_blank_offset is None:
                    pending_blank_offset = record_offset
                record_offset += 1
                continue
            if pending_blank_offset is not None:
                if failure is None:
                    failure = CsvLifetimeAdapterError(
                        FailureCode.SOURCE_ROW_INVALID,
                        reason="blank_record",
                        phase=CsvAdapterFailurePhase.DELIVERY,
                        record_offset=pending_blank_offset,
                    )
                pending_blank_offset = None
            if failure is not None:
                record_offset += 1
                continue
            try:
                observation = self._parse_row(row, record_offset)
            except CsvLifetimeAdapterError as error:
                failure = error
                record_offset += 1
                continue
            if type(observation) is ExactLifetime:
                observation_bytes = self._exact_lifetime_bytes
                needs_single_check = self._exact_lifetime_needs_single_check
            else:
                observation_bytes = self._censored_lifetime_bytes
                needs_single_check = self._censored_lifetime_needs_single_check
            if needs_single_check:
                # `ExactLifetime`/`RightCensoredLifetime` with a float payload
                # have a value-independent retained graph size (asserted in
                # `__post_init__`), so this exact rebuild only ever runs when
                # the declared limit is already tight enough that it might
                # matter -- never once per row on an ordinary file.
                single = self._chunk((observation,), record_offset, sequence)
                if single.retained_payload_bytes > self.limits.chunk_bytes:
                    raise CsvLifetimeAdapterError(
                        FailureCode.CHUNK_TOO_LARGE,
                        reason="record_too_large",
                        phase=CsvAdapterFailurePhase.DELIVERY,
                        record_offset=record_offset,
                    )
            candidate_bytes = self._estimated_chunk_bytes(
                records, record_bytes + observation_bytes, start, sequence
            )
            if records and candidate_bytes > self.limits.chunk_bytes:
                # The conservative tally can deliberately over-estimate.  An
                # exact check at this impending boundary retains exact-fit
                # semantics while still avoiding a graph walk per record.
                candidate = self._chunk(tuple([*records, observation]), start, sequence)
                if candidate.retained_payload_bytes <= self.limits.chunk_bytes:
                    records.append(observation)
                    record_bytes += observation_bytes
                else:
                    yield self._chunk(tuple(records), start, sequence)
                    start = record_offset
                    sequence += 1
                    records = [observation]
                    record_bytes = observation_bytes
            else:
                records.append(observation)
                record_bytes += observation_bytes
            record_offset += 1
        # Recorded once the source reader itself has reached EOF, independent
        # of whatever a caller does with the chunks yielded below -- so a
        # chunk silently lost downstream can be detected by comparison. A
        # trailing blank record is tolerated and silently dropped, so the count
        # stops at the first of them: the accepted data prefix then covers the
        # terminal extent exactly, and a trailing blank is never a missing
        # chunk (issue #131).
        if pending_blank_offset is not None:
            record_offset = pending_blank_offset
        object.__setattr__(self, "_terminal_record_count", record_offset)
        if failure is not None:
            return failure
        if records:
            yield self._chunk(tuple(records), start, sequence)
        return None

    def _estimated_chunk_bytes(
        self,
        records: list[LifetimeObservation],
        observation_bytes: int,
        start: int,
        sequence: int,
    ) -> int:
        """O(1) conservative bound used while accumulating a chunk.

        The exact owned graph is measured once for each emitted chunk.  This
        deliberately avoids reconstructing and walking every prefix of a long
        chunk (the former quadratic hot path).
        """
        count = len(records) + 1
        # Account from declared graph components.  The tuple capacity follows
        # CPython's published object-size seam (empty tuple plus one element),
        # cached once in `__post_init__`, so no O(k) prefix tuple is ever
        # constructed merely to estimate it.  The final emitted chunk is
        # still measured exactly below.
        # Object ownership is exact at emission, while this pre-emission tally
        # intentionally avoids an O(k) graph walk.  Different chunk-id values
        # can have small interpreter-specific graph overhead, so reserve a
        # fixed conservative guard.  Without it an otherwise valid chunk can
        # cross the public byte cap only after emission.
        return (
            self._estimated_fixed_bytes
            + self._tuple_slot_bytes * count
            + observation_bytes
        )

    def _parse_row(self, row: list[str], record_offset: int) -> LifetimeObservation:
        """Parse one two-cell record into an exact or right-censored observation.

        :raises CsvLifetimeAdapterError: ``malformed_record`` when the record
            is not exactly two cells, ``invalid_event_token`` when the event
            cell is neither ``"1"`` nor ``"0"``.
        """
        # Blank records are intercepted by `_read_chunks` before this is
        # called, because a blank record's validity depends on whether it is
        # the last row in the file -- something only the caller's loop, not
        # this single-row parser, can know.
        if len(row) != 2:
            raise CsvLifetimeAdapterError(
                FailureCode.SOURCE_ROW_INVALID,
                reason="malformed_record",
                phase=CsvAdapterFailurePhase.DELIVERY,
                record_offset=record_offset,
            )
        time = self._parse_time(row[0], record_offset)
        if row[1] == "1":
            return ExactLifetime(time)
        if row[1] == "0":
            return RightCensoredLifetime(time)
        raise CsvLifetimeAdapterError(
            FailureCode.SOURCE_ROW_INVALID,
            reason="invalid_event_token",
            phase=CsvAdapterFailurePhase.DELIVERY,
            record_offset=record_offset,
        )

    @staticmethod
    def _parse_time(value: str, record_offset: int) -> float:
        """Parse one time literal; ``_TIME`` restricts the grammar first.

        After the grammar check ``float(value)`` is the single conversion and
        is correctly rounded, exactly as converting through ``Decimal`` first
        would be. A literal is rejected when it overflows to infinity, or when
        its mantissa has a nonzero digit yet the result is ``0.0`` (a positive
        time that underflowed); a literal such as ``0.0e5`` is a genuine zero.
        """

        if _TIME.fullmatch(value) is None:
            raise CsvLifetimeAdapterError(
                FailureCode.SOURCE_ROW_INVALID,
                reason="invalid_time",
                phase=CsvAdapterFailurePhase.DELIVERY,
                record_offset=record_offset,
            )
        converted = float(value)
        if not isfinite(converted) or (
            converted == 0.0 and value.partition("e")[0].partition("E")[0].strip("0.") != ""
        ):
            raise CsvLifetimeAdapterError(
                FailureCode.SOURCE_ROW_INVALID,
                reason="invalid_time",
                phase=CsvAdapterFailurePhase.DELIVERY,
                record_offset=record_offset,
            )
        return converted

    def _chunk(
        self,
        observations: tuple[LifetimeObservation, ...],
        start: int,
        sequence: int,
    ) -> CsvLifetimeChunk:
        """Assemble one chunk with its exact measured retained size.

        The envelope's ``byte_size`` and the chunk's ``retained_payload_bytes``
        are both set to the measured graph size, and the measurement is taken
        once more so a size change that alters the graph converges before the
        chunk is emitted.
        """
        stop = start + len(observations)
        envelope = ChunkEnvelope(
            source_id=self.source_id.value,
            chunk_id=_chunk_id(self.source_id, start, stop),
            sequence_number=sequence,
            row_start=start,
            row_stop=stop,
            byte_size=1,
        )
        chunk = CsvLifetimeChunk(envelope, observations, 1)
        measured = retained_object_graph_bytes(chunk)
        chunk = replace(
            chunk,
            envelope=replace(envelope, byte_size=measured),
            retained_payload_bytes=measured,
        )
        final = retained_object_graph_bytes(chunk)
        if final != measured:
            chunk = replace(
                chunk,
                envelope=replace(chunk.envelope, byte_size=final),
                retained_payload_bytes=final,
            )
        return chunk


def _chunk_id(source_id: PublicSourceId, start: int, stop: int) -> str:
    """Derive the deterministic ``chk_`` chunk id from the source id and row range."""
    digest = hashlib.sha256(f"{source_id.value}:{start}:{stop}".encode("ascii")).hexdigest()
    value = f"chk_{digest[:32]}"
    assert _CHUNK_ID.fullmatch(value) is not None
    return value


def _identity_or_failure(
    source: CsvBinarySource,
    path: Path,
    *,
    phase: CsvAdapterFailurePhase = CsvAdapterFailurePhase.PREFLIGHT,
    binary: BinaryIO | None = None,
) -> tuple[object | None, CsvLifetimeAdapterError | None]:
    """Take the source's identity snapshot, or translate the failure to a typed error.

    For the built-in filesystem source with an open handle, the identity comes
    from ``os.fstat`` on that handle, not a second path lookup that could race
    the open.

    :returns: ``(identity, None)`` on success, or ``(None, error)`` with a
        ``SOURCE_REVISION_UNAVAILABLE`` / ``identity_unavailable`` failure
        when the snapshot raises ``OSError`` or comes back ``None``.
    """
    try:
        # For the built-in filesystem source the initial identity comes from the
        # opened handle, not a second path lookup that could race the open.
        if type(source) is _FilesystemCsvSource and binary is not None:
            stat = os.fstat(binary.fileno())
            value: object = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        else:
            value = source.identity(path)
    except OSError:
        return None, CsvLifetimeAdapterError(
            FailureCode.SOURCE_REVISION_UNAVAILABLE,
            reason="identity_unavailable",
            phase=phase,
            mutation_status=SourceMutationStatus.UNAVAILABLE,
        )
    if value is None:
        return None, CsvLifetimeAdapterError(
            FailureCode.SOURCE_REVISION_UNAVAILABLE,
            reason="identity_unavailable",
            phase=phase,
            mutation_status=SourceMutationStatus.UNAVAILABLE,
        )
    return value, None


__all__ = [
    "CSV_SCHEMA_VERSION",
    "CsvAdapterFailurePhase",
    "CsvBinarySource",
    "CsvLifetimeAdapter",
    "CsvLifetimeAdapterError",
    "CsvLifetimeChunk",
    "CsvLifetimeLimits",
    "CsvLifetimeSchema",
    "retained_object_graph_bytes",
]
