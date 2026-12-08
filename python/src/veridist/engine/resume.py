"""Strict checkpoint compatibility validation and immutable resume results.

:func:`resume_checkpoint` is the only entry point: it loads the store's
record, validates it against a :class:`ResumeExpectation` in a fixed order
(checksum, format version, source identity, source schema, source revision,
reducer identity, accumulator schema, plan digest, cursor/range), and only
then decodes the accumulator with the caller's reducer. The store is never
written — resume is strictly read-only — and every mismatch raises the exact
typed failure code for that fact, in that order.

The decoded result is a frozen :class:`ResumedCheckpoint` envelope: the
accumulator, the committed position, and :class:`PublicResumeMetadata` that
deliberately omits the private source revision.

Example::

    >>> from veridist.engine.checkpoint import CheckpointRecord, InMemoryCheckpointStore
    >>> from veridist.engine.resume import ResumeExpectation, resume_checkpoint
    >>> from veridist.engine.retry import PureReducer
    >>> class EchoReducer(PureReducer[bytes]):
    ...     reducer_id = "echo"
    ...     accumulator_schema = "v1"
    ...     def decode_state(self, state: bytes) -> bytes:
    ...         return state
    ...     def reduce(self, accumulator: bytes, payload: bytes) -> bytes:
    ...         return accumulator
    ...     def encode_state(self, accumulator: bytes) -> bytes:
    ...         return accumulator
    >>> record = CheckpointRecord.create(
    ...     format_version=1, source_id="csv", source_schema="v1",
    ...     source_revision="rev-1", reducer_id="echo",
    ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
    ...     committed_ranges=((0, 5),), generation=3, operation_token="op-1",
    ...     operation_digest="digest-1", state=b"acc",
    ... )
    >>> store = InMemoryCheckpointStore(record)
    >>> expectation = ResumeExpectation(
    ...     format_version=1, source_id="csv", source_schema="v1",
    ...     source_revision="rev-1", reducer_id="echo",
    ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
    ... )
    >>> resumed = resume_checkpoint(store=store, expected=expectation, reducer=EchoReducer())
    >>> (resumed.accumulator, resumed.cursor, resumed.generation)
    (b'acc', 5, 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from veridist.engine.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointRecord,
    CheckpointStore,
)
from veridist.engine.errors import (
    EngineContractError,
    FailureCode,
    VeridistError,
    safe_exception_type,
)
from veridist.engine.retry import PureReducer

Accumulator = TypeVar("Accumulator")


def _require_text(label: str, value: str) -> None:
    """Reject empty or whitespace-only text fields.

    :param label: the field name used in the raised message.
    :param value: the candidate text.
    :raises ValueError: when ``value`` is empty or whitespace-only.
    """

    if not value.strip():
        raise ValueError(f"{label} must be non-empty")


@dataclass(frozen=True, slots=True)
class ResumeExpectation:
    """Private compatibility facts supplied by source and execution preflight.

    The facts a resume must match, gathered from the current source and
    execution plan — never from the checkpoint itself. ``source_revision``
    is the one fact that must stay private: it is compared but never exposed
    in :class:`PublicResumeMetadata`.

    :raises ValueError: when ``format_version`` is not a positive integer,
        ``cursor`` is negative (``bool`` is rejected for both), or any text
        field is empty.
    """

    format_version: int
    source_id: str
    source_schema: str
    source_revision: str | None
    reducer_id: str
    accumulator_schema: str
    plan_digest: str
    cursor: int

    def __post_init__(self) -> None:
        """Validate the format version, cursor and required text fields."""

        if isinstance(self.format_version, bool) or self.format_version < 1:
            raise ValueError("format_version must be positive")
        if isinstance(self.cursor, bool) or self.cursor < 0:
            raise ValueError("cursor must be non-negative")
        for label, value in (
            ("source_id", self.source_id),
            ("source_schema", self.source_schema),
            ("reducer_id", self.reducer_id),
            ("accumulator_schema", self.accumulator_schema),
            ("plan_digest", self.plan_digest),
        ):
            _require_text(label, value)


@dataclass(frozen=True, slots=True)
class PublicResumeMetadata:
    """Public checkpoint facts; the private source revision is intentionally absent.

    Safe to expose, log or serialize: everything a caller may know about the
    resumed checkpoint except ``source_revision``, which stays inside the
    validation layer.
    """

    format_version: int
    source_id: str
    source_schema: str
    reducer_id: str
    accumulator_schema: str
    plan_digest: str
    cursor: int
    committed_ranges: tuple[tuple[int, int], ...]
    generation: int


@dataclass(frozen=True, slots=True)
class ResumedCheckpoint(Generic[Accumulator]):
    """Validated decoded state in a frozen envelope with privacy-safe metadata.

    Constructed only by :func:`resume_checkpoint` after every compatibility
    check passed: ``accumulator`` is the decoded state, ``cursor`` and
    ``committed_ranges`` are the committed position, ``generation`` is the
    CAS generation the record was read at, and ``public_metadata`` is the
    revision-free public view.
    """

    accumulator: Accumulator
    cursor: int
    committed_ranges: tuple[tuple[int, int], ...]
    generation: int
    public_metadata: PublicResumeMetadata


def source_id_mismatch(record: CheckpointRecord, source_id: str) -> bool:
    """Return whether the checkpoint's public source id differs from the expected one.

    Shared by `_validate_compatibility` and
    `execution.fit_exponential_checkpointed_csv` so the comparison is defined
    exactly once.
    """

    return record.source_id != source_id


def source_schema_mismatch(record: CheckpointRecord, source_schema: str) -> bool:
    """Return whether the checkpoint's source schema differs from the expected one.

    Shared by `_validate_compatibility` and
    `execution.fit_exponential_checkpointed_csv` so the comparison is defined
    exactly once.
    """

    return record.source_schema != source_schema


def _validate_compatibility(
    record: CheckpointRecord,
    expected: ResumeExpectation,
    reducer: PureReducer[Accumulator],
) -> None:
    """Validate checksum, format, source, revision, accumulator, plan and range.

    The order is fixed and each check raises the exact code for its fact:
    ``CHECKPOINT_CHECKSUM_MISMATCH``; ``CHECKPOINT_FORMAT_UNSUPPORTED``
    (either side); ``SOURCE_ID_MISMATCH``; ``SOURCE_SCHEMA_MISMATCH``;
    ``SOURCE_REVISION_MISMATCH``; ``REDUCER_MISMATCH`` (record or reducer
    side); ``ACCUMULATOR_SCHEMA_MISMATCH`` (record or reducer side);
    ``PLAN_MISMATCH``; ``RANGE_MISMATCH`` (cursor differs from the
    expectation, or the committed ranges are not the canonical contiguous
    prefix).

    :param record: the checkpoint record to validate.
    :param expected: the current run's compatibility facts.
    :param reducer: the reducer whose identity must also match.
    :raises EngineContractError: with the first code whose fact disagrees.
    """

    if not record.has_valid_checksum():
        raise EngineContractError(FailureCode.CHECKPOINT_CHECKSUM_MISMATCH)
    if (
        record.format_version != CHECKPOINT_FORMAT_VERSION
        or expected.format_version != CHECKPOINT_FORMAT_VERSION
    ):
        raise EngineContractError(FailureCode.CHECKPOINT_FORMAT_UNSUPPORTED)
    if source_id_mismatch(record, expected.source_id):
        raise EngineContractError(FailureCode.SOURCE_ID_MISMATCH)
    if source_schema_mismatch(record, expected.source_schema):
        raise EngineContractError(FailureCode.SOURCE_SCHEMA_MISMATCH)
    if record.source_revision != expected.source_revision:
        raise EngineContractError(FailureCode.SOURCE_REVISION_MISMATCH)
    if record.reducer_id != expected.reducer_id or reducer.reducer_id != expected.reducer_id:
        raise EngineContractError(FailureCode.REDUCER_MISMATCH)
    if (
        record.accumulator_schema != expected.accumulator_schema
        or reducer.accumulator_schema != expected.accumulator_schema
    ):
        raise EngineContractError(FailureCode.ACCUMULATOR_SCHEMA_MISMATCH)
    if record.plan_digest != expected.plan_digest:
        raise EngineContractError(FailureCode.PLAN_MISMATCH)
    canonical_ranges = () if record.cursor == 0 else ((0, record.cursor),)
    if record.cursor != expected.cursor or record.committed_ranges != canonical_ranges:
        raise EngineContractError(FailureCode.RANGE_MISMATCH)


def resume_checkpoint(
    *,
    store: CheckpointStore,
    expected: ResumeExpectation,
    reducer: PureReducer[Accumulator],
) -> ResumedCheckpoint[Accumulator]:
    """Load, validate in fixed order, then decode without writing checkpoint state.

    The store is read exactly once and never written: resume is strictly
    read-only, so a failed resume leaves no trace. Admission comes first
    (the reducer must be a ``PureReducer``), then the source revision must
    exist (a resume without one is impossible), then the fixed-order
    validation of :func:`_validate_compatibility`, then ``decode_state``. A
    typed ``VeridistError`` raised by the reducer propagates with its
    original type and code; only non-typed exceptions are relabelled
    ``REDUCER_FAILURE``.

    :param store: the checkpoint store to read from.
    :param expected: the compatibility facts of the current run.
    :param reducer: the reducer whose ``decode_state`` interprets the state.
    :returns: the frozen :class:`ResumedCheckpoint` envelope.
    :raises EngineContractError: ``RETRY_NOT_ADMISSIBLE`` when the reducer
        is not admitted; ``SOURCE_REVISION_UNAVAILABLE`` when the
        expectation carries no usable revision; the fixed-order validation
        codes listed on :func:`_validate_compatibility`; ``REDUCER_FAILURE``
        for a non-typed decode failure.

    Example::

        >>> from veridist.engine.checkpoint import CheckpointRecord, InMemoryCheckpointStore
        >>> from veridist.engine.errors import EngineContractError
        >>> from veridist.engine.resume import ResumeExpectation, resume_checkpoint
        >>> from veridist.engine.retry import PureReducer
        >>> class EchoReducer(PureReducer[bytes]):
        ...     reducer_id = "echo"
        ...     accumulator_schema = "v1"
        ...     def decode_state(self, state: bytes) -> bytes:
        ...         return state
        ...     def reduce(self, accumulator: bytes, payload: bytes) -> bytes:
        ...         return accumulator
        ...     def encode_state(self, accumulator: bytes) -> bytes:
        ...         return accumulator
        >>> record = CheckpointRecord.create(
        ...     format_version=1, source_id="csv", source_schema="v1",
        ...     source_revision="rev-1", reducer_id="echo",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
        ...     committed_ranges=((0, 5),), generation=3, operation_token="op-1",
        ...     operation_digest="digest-1", state=b"acc",
        ... )
        >>> store = InMemoryCheckpointStore(record)
        >>> expectation = ResumeExpectation(
        ...     format_version=1, source_id="csv", source_schema="v1",
        ...     source_revision="rev-1", reducer_id="echo",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
        ... )
        >>> resumed = resume_checkpoint(
        ...     store=store, expected=expectation, reducer=EchoReducer()
        ... )
        >>> (resumed.accumulator, resumed.cursor, resumed.generation)
        (b'acc', 5, 3)
        >>> resumed.public_metadata.source_id
        'csv'
        >>> wrong = ResumeExpectation(
        ...     format_version=1, source_id="other", source_schema="v1",
        ...     source_revision="rev-1", reducer_id="echo",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
        ... )
        >>> try:
        ...     resume_checkpoint(store=store, expected=wrong, reducer=EchoReducer())
        ... except EngineContractError as exc:
        ...     print(exc.code.value)
        SOURCE_ID_MISMATCH
        >>> no_revision = ResumeExpectation(
        ...     format_version=1, source_id="csv", source_schema="v1",
        ...     source_revision=None, reducer_id="echo",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=5,
        ... )
        >>> try:
        ...     resume_checkpoint(store=store, expected=no_revision, reducer=EchoReducer())
        ... except EngineContractError as exc:
        ...     print(exc.code.value)
        SOURCE_REVISION_UNAVAILABLE
    """

    if not isinstance(reducer, PureReducer):
        raise EngineContractError(FailureCode.RETRY_NOT_ADMISSIBLE)
    if expected.source_revision is None or not expected.source_revision.strip():
        raise EngineContractError(FailureCode.SOURCE_REVISION_UNAVAILABLE)
    record = store.read()
    _validate_compatibility(record, expected, reducer)
    try:
        accumulator = reducer.decode_state(record.state)
    except VeridistError:
        # A typed veridist failure raised by the reducer itself is a
        # deterministic contract failure: it keeps its own type and code
        # instead of being relabelled REDUCER_FAILURE.
        raise
    except Exception as exc:
        raise EngineContractError(
            FailureCode.REDUCER_FAILURE,
            {"failure_type": safe_exception_type(exc)},
        ) from None
    public = PublicResumeMetadata(
        format_version=record.format_version,
        source_id=record.source_id,
        source_schema=record.source_schema,
        reducer_id=record.reducer_id,
        accumulator_schema=record.accumulator_schema,
        plan_digest=record.plan_digest,
        cursor=record.cursor,
        committed_ranges=record.committed_ranges,
        generation=record.generation,
    )
    return ResumedCheckpoint(
        accumulator=accumulator,
        cursor=record.cursor,
        committed_ranges=record.committed_ranges,
        generation=record.generation,
        public_metadata=public,
    )