"""Sequential logical-once retry protocols accepted by ADR-0015.

The two entry points implement the same reconciliation loop over a
:class:`~veridist.engine.checkpoint.CheckpointStore`:

- :func:`apply_pure_update` advances a deterministic, side-effect-free
  reducer's accumulator and the cursor in a single checkpoint CAS, so the
  transition is atomic with the progress record;
- :func:`apply_sink_update` applies one durable idempotent effect first and
  then reconciles the non-atomic checkpoint, because the sink and the store
  can never commit together.

Both are logical-once, not physical-once: a replayed request with the same
``operation_token`` and ``operation_digest`` returns the committed record
without re-running the reducer or re-applying the sink effect, and a lost
commit acknowledgement is resolved by re-reading the store
(:class:`~veridist.engine.checkpoint.CheckpointCommitUncertain`) instead of
blindly replaying. Typed :class:`~veridist.engine.errors.VeridistError`
failures raised by a reducer or sink propagate with their original type and
code — they are never relabelled ``REDUCER_FAILURE`` / ``SINK_FAILURE``;
only non-typed exceptions are relabelled, with an allowlisted type label.

The functions are sequential: no internal threads, no parallel attempts;
concurrent callers serialize on the store's own CAS, and the loser retries
within ``max_attempts``.

Example::

    >>> import hashlib
    >>> from veridist.engine.checkpoint import CheckpointRecord, InMemoryCheckpointStore
    >>> from veridist.engine.retry import PureReducer, apply_pure_update
    >>> class SumReducer(PureReducer[bytes]):
    ...     reducer_id = "sum"
    ...     accumulator_schema = "v1"
    ...     def decode_state(self, state: bytes) -> bytes:
    ...         return state
    ...     def reduce(self, accumulator: bytes, payload: bytes) -> bytes:
    ...         return accumulator + payload
    ...     def encode_state(self, accumulator: bytes) -> bytes:
    ...         return accumulator
    >>> base = CheckpointRecord.create(
    ...     format_version=1, source_id="csv", source_schema="v1",
    ...     source_revision="rev", reducer_id="sum", accumulator_schema="v1",
    ...     plan_digest="plan", cursor=0, committed_ranges=(), generation=0,
    ...     operation_token=None, operation_digest=None, state=b"",
    ... )
    >>> store = InMemoryCheckpointStore(base)
    >>> payload = b"chunk"
    >>> committed = apply_pure_update(
    ...     store=store, source_revision="rev", payload=payload,
    ...     payload_sha256=hashlib.sha256(payload).hexdigest(),
    ...     row_start=0, row_stop=len(payload), operation_token="op-0",
    ...     reducer=SumReducer(),
    ... )
    >>> (committed.generation, committed.cursor, committed.state)
    (1, 5, b'chunk')
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Generic, TypeVar

from veridist.engine.checkpoint import (
    CheckpointCommitUncertain,
    CheckpointRecord,
    CheckpointStore,
)
from veridist.engine.errors import (
    EngineContractError,
    FailureCode,
    VeridistError,
    safe_exception_type,
)

Accumulator = TypeVar("Accumulator")


class PureReducer(ABC, Generic[Accumulator]):
    """Explicit admission surface for a deterministic, side-effect-free reducer.

    A reducer is admitted only by implementing all three abstract methods:
    ``decode_state`` turns checkpoint bytes into an accumulator, ``reduce``
    folds one payload into it, and ``encode_state`` turns the result back
    into immutable bytes. The contract is purity: no I/O, no mutation of
    external or global state, and identical inputs always produce identical
    output — that is what makes replay safe. ``reducer_id`` and
    ``accumulator_schema`` identity the reducer against checkpoint records.
    """

    reducer_id: str
    accumulator_schema: str

    @abstractmethod
    def decode_state(self, state: bytes) -> Accumulator:
        """Decode immutable checkpoint bytes.

        :param state: the opaque accumulator state from a checkpoint record.
        :returns: the decoded accumulator.
        """

    @abstractmethod
    def reduce(self, accumulator: Accumulator, payload: bytes) -> Accumulator:
        """Produce the next accumulator without mutating external state.

        :param accumulator: the decoded current accumulator.
        :param payload: the chunk payload to fold in.
        :returns: the next accumulator; the input must not be mutated.
        """

    @abstractmethod
    def encode_state(self, accumulator: Accumulator) -> bytes:
        """Encode the next accumulator as immutable bytes.

        :param accumulator: the accumulator produced by :meth:`reduce`.
        :returns: the bytes to store in the next checkpoint record.
        """


class SinkResult(StrEnum):
    """A durable idempotent sink's result for one stable operation token.

    ``APPLIED`` — the effect was applied by this call; ``ALREADY_APPLIED`` —
    the sink recognized the token and had already applied it. Both are
    successes; any other value is a ``SINK_FAILURE``.
    """

    APPLIED = "applied"
    ALREADY_APPLIED = "already_applied"


class EffectStatus(StrEnum):
    """Safe effect status reported when checkpoint reconciliation is exhausted.

    Exactly one status exists: ``APPLIED_OR_UNKNOWN`` — after a lost commit
    acknowledgement the sink effect may or may not have been applied, and
    the layer refuses to claim more than that. It is recorded in the
    ``RETRY_EXHAUSTED`` context as ``effect_status``.
    """

    APPLIED_OR_UNKNOWN = "applied_or_unknown"


class IdempotentSink(ABC):
    """Explicit external-effect protocol; checkpoint and sink are not atomic together.

    A sink must apply each ``(operation_token, operation_digest)`` pair at
    most once durably, and must recognize a repeated token — returning
    ``ALREADY_APPLIED`` rather than re-applying. Because the sink and the
    checkpoint store cannot commit in one transaction,
    :func:`apply_sink_update` applies the effect first and then reconciles
    the checkpoint, recording ``APPLIED_OR_UNKNOWN`` if reconciliation runs
    out.
    """

    @abstractmethod
    def apply_once(
        self,
        operation_token: str,
        operation_digest: str,
        payload: bytes,
    ) -> SinkResult:
        """Durably apply or recognize one operation under a stable token.

        :param operation_token: the stable token identifying the operation.
        :param operation_digest: the digest binding token, payload and
            position.
        :param payload: the effect payload.
        :returns: ``SinkResult.APPLIED`` or ``SinkResult.ALREADY_APPLIED``.
        """


def _validate_request(
    *,
    payload: bytes,
    payload_sha256: str,
    row_start: int,
    row_stop: int,
    operation_token: str,
    max_attempts: int,
) -> None:
    """Validate one update request before any state is read.

    :param payload: the chunk payload; hashed and compared, never interpreted.
    :param payload_sha256: the caller-declared SHA-256 hex digest.
    :param row_start: first row offset of the update.
    :param row_stop: one-past-the-last row offset.
    :param operation_token: the logical-once token.
    :param max_attempts: CAS reconciliation attempt budget.
    :raises ValueError: when the row range is not an ordered non-negative
        interval (``bool`` rejected), ``operation_token`` is empty, or
        ``max_attempts`` is not a positive built-in integer.
    :raises EngineContractError: ``PAYLOAD_CHECKSUM_MISMATCH`` when
        ``payload_sha256`` differs from ``sha256(payload)``.
    """

    if (
        isinstance(row_start, bool)
        or isinstance(row_stop, bool)
        or row_start < 0
        or row_stop < row_start
    ):
        raise ValueError("row range must be an ordered non-negative interval")
    if not operation_token.strip():
        raise ValueError("operation_token must be non-empty")
    if isinstance(max_attempts, bool) or max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    actual = hashlib.sha256(payload).hexdigest()
    if actual != payload_sha256:
        raise EngineContractError(
            FailureCode.PAYLOAD_CHECKSUM_MISMATCH,
            {"integrity_check": "sha256", "match": False},
        )


def _operation_digest(
    record: CheckpointRecord,
    *,
    payload_sha256: str,
    row_start: int,
    row_stop: int,
    operation_token: str,
) -> str:
    """Compute the canonical digest binding token, payload and position to a record.

    The digest covers the token, payload hash, plan digest, reducer id, row
    range, source id and source revision — every fact that must agree for a
    replay to be recognized as the same operation.

    :param record: the base checkpoint record the operation applies to.
    :param payload_sha256: the payload digest.
    :param row_start: first row offset of the update.
    :param row_stop: one-past-the-last row offset.
    :param operation_token: the logical-once token.
    :returns: the lowercase hex SHA-256 of the canonical JSON encoding.
    """

    value = {
        "operation_token": operation_token,
        "payload_sha256": payload_sha256,
        "plan_digest": record.plan_digest,
        "reducer_id": record.reducer_id,
        "row_start": row_start,
        "row_stop": row_stop,
        "source_id": record.source_id,
        "source_revision": record.source_revision,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_loaded_record(record: CheckpointRecord, source_revision: str) -> None:
    """Verify a loaded record's integrity checksum and source revision.

    :param record: the record just read from the store.
    :param source_revision: the current source revision the run uses.
    :raises EngineContractError: ``CHECKPOINT_CHECKSUM_MISMATCH`` on a
        corrupted record; ``SOURCE_REVISION_MISMATCH`` when the record was
        written for a different source revision.
    """

    if not record.has_valid_checksum():
        raise EngineContractError(FailureCode.CHECKPOINT_CHECKSUM_MISMATCH)
    if record.source_revision != source_revision:
        raise EngineContractError(FailureCode.SOURCE_REVISION_MISMATCH)


def _validate_update_position(
    record: CheckpointRecord,
    *,
    operation_token: str,
    operation_digest: str,
    row_start: int,
    row_stop: int,
) -> bool:
    """Decide whether this request is a recognized replay or a new position.

    :param record: the base checkpoint record.
    :param operation_token: the request's logical-once token.
    :param operation_digest: the request's computed digest.
    :param row_start: the request's first row offset.
    :param row_stop: the request's one-past-the-last row offset.
    :returns: ``True`` when the record already carries the same token with a
        matching digest — a replay, so the caller returns the record
        unchanged; ``False`` for a new operation, which must begin exactly
        at the record's cursor.
    :raises EngineContractError: ``OPERATION_DIGEST_CONFLICT`` when the token
        matches but the digest does not; ``RANGE_MISMATCH`` when a new
        operation's range does not begin at the cursor.
    """

    if record.operation_token == operation_token:
        if record.operation_digest != operation_digest:
            raise EngineContractError(FailureCode.OPERATION_DIGEST_CONFLICT)
        return True
    if row_start != record.cursor or row_stop < row_start:
        raise EngineContractError(
            FailureCode.RANGE_MISMATCH,
            {"checkpoint_cursor": record.cursor, "row_start": row_start, "row_stop": row_stop},
        )
    return False


def _committed_ranges(row_start: int, row_stop: int) -> tuple[tuple[int, int], ...]:
    """Return the canonical committed ranges for a cursor at ``row_stop``.

    The checkpoint format stores the contiguous prefix only: ``()`` at
    cursor 0, ``((0, row_stop),)`` otherwise.

    :param row_start: ignored for the canonical form; kept for call-site clarity.
    :param row_stop: the new cursor value.
    :returns: the canonical committed-ranges tuple.
    """

    return () if row_stop == 0 else ((0, row_stop),)


def _commit_with_reconciliation(
    store: CheckpointStore,
    base: CheckpointRecord,
    candidate: CheckpointRecord,
    *,
    max_attempts: int,
    effect_status: EffectStatus | None = None,
) -> CheckpointRecord:
    """Retry the CAS while resolving uncertain commits by re-reading.

    Each attempt calls ``store.compare_and_swap(base.generation, candidate)``.
    A :class:`~veridist.engine.checkpoint.CheckpointCommitUncertain` is
    resolved by re-reading: if the observed record is exactly the candidate
    (generation, token and digest), the commit landed and the observed
    record is returned; if the observed generation moved past
    ``base.generation`` without matching, another writer won and
    ``CHECKPOINT_CONFLICT`` is raised. The candidate is never replayed
    blindly.

    :param store: the store to commit through.
    :param base: the record the CAS attempts from.
    :param candidate: the record to commit.
    :param max_attempts: reconciliation attempt budget.
    :param effect_status: optional effect status recorded in the exhausted
        context (set by the sink path).
    :returns: the committed record.
    :raises EngineContractError: ``CHECKPOINT_CONFLICT`` on a lost race;
        ``RETRY_EXHAUSTED`` — with ``attempts``, ``operation_id_present``
        and optional ``effect_status`` — when the budget is exhausted.
    """

    for _attempt in range(max_attempts):
        try:
            return store.compare_and_swap(base.generation, candidate)
        except CheckpointCommitUncertain:
            observed = store.read()
            if (
                observed.generation == candidate.generation
                and observed.operation_token == candidate.operation_token
                and observed.operation_digest == candidate.operation_digest
            ):
                return observed
            if observed.generation != base.generation:
                raise EngineContractError(FailureCode.CHECKPOINT_CONFLICT) from None
    context: dict[str, object] = {
        "attempts": max_attempts,
        "operation_id_present": candidate.operation_token is not None,
    }
    if effect_status is not None:
        context["effect_status"] = effect_status.value
    raise EngineContractError(FailureCode.RETRY_EXHAUSTED, context)


def apply_pure_update(
    *,
    store: CheckpointStore,
    source_revision: str,
    payload: bytes,
    payload_sha256: str,
    row_start: int,
    row_stop: int,
    operation_token: str,
    reducer: PureReducer[Accumulator],
    max_attempts: int = 3,
) -> CheckpointRecord:
    """Commit one pure reducer transition with checkpoint advancement in one CAS.

    The exact guarantee: the accumulator transition and the cursor advance
    commit atomically, or not at all. A replay with the same
    ``(operation_token, operation_digest)`` returns the committed record
    without running the reducer again; a request whose range does not begin
    at the committed cursor is refused with ``RANGE_MISMATCH``; reducer or
    accumulator schema mismatches are refused before any state is read.

    Ordering: admission check, request validation, store read, record
    validation (checksum, revision, reducer id, accumulator schema),
    operation-position check, then the reducer, then the CAS with
    reconciliation.

    :param store: the checkpoint store to read and commit.
    :param source_revision: the current source revision; the loaded record
        must match it.
    :param payload: the chunk payload to fold in.
    :param payload_sha256: the payload's SHA-256 hex digest.
    :param row_start: first row offset; must equal the committed cursor for
        a new operation.
    :param row_stop: one-past-the-last row offset; becomes the new cursor.
    :param operation_token: non-empty stable token for logical-once replay.
    :param reducer: the admitted pure reducer.
    :param max_attempts: CAS reconciliation attempts; positive, default 3.
    :returns: the committed record (the stored record on a replay).
    :raises EngineContractError: ``RETRY_NOT_ADMISSIBLE`` when the reducer
        is not a ``PureReducer``; ``PAYLOAD_CHECKSUM_MISMATCH``,
        ``CHECKPOINT_CHECKSUM_MISMATCH``, ``SOURCE_REVISION_MISMATCH``,
        ``REDUCER_MISMATCH``, ``ACCUMULATOR_SCHEMA_MISMATCH``,
        ``OPERATION_DIGEST_CONFLICT``, ``RANGE_MISMATCH``, ``REDUCER_FAILURE``
        (non-typed reducer exception only), ``CHECKPOINT_CONFLICT`` or
        ``RETRY_EXHAUSTED`` as described above. A typed ``VeridistError``
        raised by the reducer propagates with its original type and code.
    :raises ValueError: on an invalid row range, empty token or non-positive
        ``max_attempts``.

    Example::

        >>> import hashlib
        >>> from veridist.engine.checkpoint import (
        ...     CheckpointRecord,
        ...     EngineContractError,
        ...     FailureCode,
        ...     InMemoryCheckpointStore,
        ... )
        >>> from veridist.engine.retry import PureReducer, apply_pure_update
        >>> class CountingReducer(PureReducer[bytes]):
        ...     reducer_id = "count-bytes"
        ...     accumulator_schema = "v1"
        ...     def decode_state(self, state: bytes) -> bytes:
        ...         return state
        ...     def reduce(self, accumulator: bytes, payload: bytes) -> bytes:
        ...         return accumulator + payload
        ...     def encode_state(self, accumulator: bytes) -> bytes:
        ...         return accumulator
        >>> base = CheckpointRecord.create(
        ...     format_version=1, source_id="csv", source_schema="v1",
        ...     source_revision="rev-1", reducer_id="count-bytes",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=0,
        ...     committed_ranges=(), generation=0, operation_token=None,
        ...     operation_digest=None, state=b"",
        ... )
        >>> store = InMemoryCheckpointStore(base)
        >>> payload = b"row-data"
        >>> digest = hashlib.sha256(payload).hexdigest()
        >>> committed = apply_pure_update(
        ...     store=store, source_revision="rev-1", payload=payload,
        ...     payload_sha256=digest, row_start=0, row_stop=len(payload),
        ...     operation_token="op-1", reducer=CountingReducer(),
        ... )
        >>> (committed.generation, committed.cursor, committed.state)
        (1, 8, b'row-data')
        >>> replayed = apply_pure_update(
        ...     store=store, source_revision="rev-1", payload=payload,
        ...     payload_sha256=digest, row_start=0, row_stop=len(payload),
        ...     operation_token="op-1", reducer=CountingReducer(),
        ... )
        >>> replayed is committed
        True
        >>> class RejectingReducer(CountingReducer):
        ...     def reduce(self, accumulator: bytes, payload: bytes) -> bytes:
        ...         raise EngineContractError(FailureCode.PLAN_MISMATCH)
        >>> fresh = InMemoryCheckpointStore(base)
        >>> try:
        ...     apply_pure_update(
        ...         store=fresh, source_revision="rev-1", payload=payload,
        ...         payload_sha256=digest, row_start=0, row_stop=len(payload),
        ...         operation_token="op-2", reducer=RejectingReducer(),
        ...     )
        ... except EngineContractError as exc:
        ...     print(exc.code.value)
        PLAN_MISMATCH
    """

    if not isinstance(reducer, PureReducer):
        raise EngineContractError(FailureCode.RETRY_NOT_ADMISSIBLE)
    _validate_request(
        payload=payload,
        payload_sha256=payload_sha256,
        row_start=row_start,
        row_stop=row_stop,
        operation_token=operation_token,
        max_attempts=max_attempts,
    )
    base = store.read()
    _validate_loaded_record(base, source_revision)
    if base.reducer_id != reducer.reducer_id:
        raise EngineContractError(FailureCode.REDUCER_MISMATCH)
    if base.accumulator_schema != reducer.accumulator_schema:
        raise EngineContractError(FailureCode.ACCUMULATOR_SCHEMA_MISMATCH)
    operation_digest = _operation_digest(
        base,
        payload_sha256=payload_sha256,
        row_start=row_start,
        row_stop=row_stop,
        operation_token=operation_token,
    )
    if _validate_update_position(
        base,
        operation_token=operation_token,
        operation_digest=operation_digest,
        row_start=row_start,
        row_stop=row_stop,
    ):
        return base
    try:
        decoded = reducer.decode_state(base.state)
        updated = reducer.reduce(decoded, payload)
        encoded = bytes(reducer.encode_state(updated))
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
    candidate = base.next_generation(
        cursor=row_stop,
        committed_ranges=_committed_ranges(row_start, row_stop),
        operation_token=operation_token,
        operation_digest=operation_digest,
        state=encoded,
    )
    return _commit_with_reconciliation(store, base, candidate, max_attempts=max_attempts)


def apply_sink_update(
    *,
    store: CheckpointStore,
    sink: IdempotentSink,
    source_revision: str,
    payload: bytes,
    payload_sha256: str,
    row_start: int,
    row_stop: int,
    operation_token: str,
    max_attempts: int = 3,
) -> CheckpointRecord:
    """Apply one idempotent effect, then reconcile its non-atomic checkpoint.

    The exact guarantee: the sink effect is applied (or recognized as
    already applied) *before* the checkpoint advances, and the checkpoint
    transition is a single CAS reconciled exactly as in
    :func:`apply_pure_update` — except that when reconciliation runs out,
    the exhausted context records ``effect_status=applied_or_unknown``,
    because the effect may have landed while the acknowledgement was lost.
    A replay with the same ``(operation_token, operation_digest)`` returns
    the committed record without calling the sink again.

    Ordering: admission check, request validation, store read, record
    validation (checksum, revision), operation-position check, then the
    sink, then the CAS with reconciliation.

    :param store: the checkpoint store to read and commit.
    :param sink: the admitted idempotent sink.
    :param source_revision: the current source revision; the loaded record
        must match it.
    :param payload: the effect payload handed to the sink.
    :param payload_sha256: the payload's SHA-256 hex digest.
    :param row_start: first row offset; must equal the committed cursor for
        a new operation.
    :param row_stop: one-past-the-last row offset; becomes the new cursor.
    :param operation_token: non-empty stable token for logical-once replay.
    :param max_attempts: CAS reconciliation attempts; positive, default 3.
    :returns: the committed record (the stored record on a replay).
    :raises EngineContractError: ``RETRY_NOT_ADMISSIBLE`` when the sink is
        not an ``IdempotentSink``; ``PAYLOAD_CHECKSUM_MISMATCH``,
        ``CHECKPOINT_CHECKSUM_MISMATCH``, ``SOURCE_REVISION_MISMATCH``,
        ``OPERATION_DIGEST_CONFLICT``, ``RANGE_MISMATCH``, ``SINK_FAILURE``
        (non-typed sink exception or an out-of-set result),
        ``CHECKPOINT_CONFLICT`` or ``RETRY_EXHAUSTED`` (carrying
        ``effect_status=applied_or_unknown``) as described above. A typed
        ``VeridistError`` raised by the sink propagates with its original
        type and code.
    :raises ValueError: on an invalid row range, empty token or non-positive
        ``max_attempts``.

    Example::

        >>> import hashlib
        >>> from veridist.engine.checkpoint import CheckpointRecord, InMemoryCheckpointStore
        >>> from veridist.engine.retry import IdempotentSink, SinkResult, apply_sink_update
        >>> class RecordingSink(IdempotentSink):
        ...     def __init__(self) -> None:
        ...         self.tokens: list[str] = []
        ...     def apply_once(
        ...         self,
        ...         operation_token: str,
        ...         operation_digest: str,
        ...         payload: bytes,
        ...     ) -> SinkResult:
        ...         self.tokens.append(operation_token)
        ...         return SinkResult.APPLIED
        >>> base = CheckpointRecord.create(
        ...     format_version=1, source_id="csv", source_schema="v1",
        ...     source_revision="rev-1", reducer_id="exp",
        ...     accumulator_schema="v1", plan_digest="plan", cursor=0,
        ...     committed_ranges=(), generation=0, operation_token=None,
        ...     operation_digest=None, state=b"state",
        ... )
        >>> sink = RecordingSink()
        >>> store = InMemoryCheckpointStore(base)
        >>> payload = b"payload"
        >>> digest = hashlib.sha256(payload).hexdigest()
        >>> committed = apply_sink_update(
        ...     store=store, sink=sink, source_revision="rev-1", payload=payload,
        ...     payload_sha256=digest, row_start=0, row_stop=len(payload),
        ...     operation_token="op-1",
        ... )
        >>> (committed.cursor, committed.state, sink.tokens)
        (7, b'state', ['op-1'])
        >>> apply_sink_update(
        ...     store=store, sink=sink, source_revision="rev-1", payload=payload,
        ...     payload_sha256=digest, row_start=0, row_stop=len(payload),
        ...     operation_token="op-1",
        ... ).generation
        1
        >>> sink.tokens
        ['op-1']
    """

    if not isinstance(sink, IdempotentSink):
        raise EngineContractError(FailureCode.RETRY_NOT_ADMISSIBLE)
    _validate_request(
        payload=payload,
        payload_sha256=payload_sha256,
        row_start=row_start,
        row_stop=row_stop,
        operation_token=operation_token,
        max_attempts=max_attempts,
    )
    base = store.read()
    _validate_loaded_record(base, source_revision)
    operation_digest = _operation_digest(
        base,
        payload_sha256=payload_sha256,
        row_start=row_start,
        row_stop=row_stop,
        operation_token=operation_token,
    )
    if _validate_update_position(
        base,
        operation_token=operation_token,
        operation_digest=operation_digest,
        row_start=row_start,
        row_stop=row_stop,
    ):
        return base
    try:
        result = sink.apply_once(operation_token, operation_digest, payload)
    except VeridistError:
        # As above: a typed veridist failure raised by the sink itself keeps
        # its own type and code instead of being relabelled SINK_FAILURE.
        raise
    except Exception as exc:
        raise EngineContractError(
            FailureCode.SINK_FAILURE,
            {"failure_type": safe_exception_type(exc)},
        ) from None
    if result not in (SinkResult.APPLIED, SinkResult.ALREADY_APPLIED):
        raise EngineContractError(FailureCode.SINK_FAILURE)
    candidate = base.next_generation(
        cursor=row_stop,
        committed_ranges=_committed_ranges(row_start, row_stop),
        operation_token=operation_token,
        operation_digest=operation_digest,
        state=base.state,
    )
    return _commit_with_reconciliation(
        store,
        base,
        candidate,
        max_attempts=max_attempts,
        effect_status=EffectStatus.APPLIED_OR_UNKNOWN,
    )