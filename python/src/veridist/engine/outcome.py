"""Immutable coverage facts and honestly labelled execution outcomes.

This module defines the vocabulary an execution reports its result in: exact
processed and missing row ranges (:class:`RowRange`, :class:`KnownCoverage`,
:class:`UnknownMissingRanges`), the typed public failure record
(:class:`FailureRecord`), and the three exhaustive outcome tags
(:class:`CompleteOutcome`, :class:`PartialOutcome`, :class:`FailedOutcome`)
produced by :func:`classify_execution_outcome`. Nothing here computes a
scientific fit value or claims coverage that was not observed: a partial
outcome always carries its exact missing ranges, and an outcome whose final
extent could not be learned carries :class:`UnknownMissingRanges` with the
``MISSING_RANGE_UNKNOWN`` label. All values are frozen dataclasses; every
constructor validates its arguments and raises built-in ``TypeError`` /
``ValueError`` for programmer errors.

Example::

    >>> from veridist.engine.outcome import (
    ...     KnownCoverage,
    ...     KnownExtent,
    ...     RowRange,
    ...     classify_execution_outcome,
    ... )
    >>> coverage = KnownCoverage(
    ...     extent=KnownExtent(0, 6),
    ...     processed_ranges=(RowRange(0, 6),),
    ...     accepted_chunk_count=1,
    ...     empty_chunk_count=0,
    ... )
    >>> classify_execution_outcome(coverage, None).complete
    True
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeAlias, cast

from veridist.engine.errors import FailureCode


def _require_non_negative_integer(name: str, value: int) -> None:
    """Enforce the built-in-integer, non-negative contract shared by all offsets.

    :param name: the field name used in the raised messages.
    :param value: the candidate value.
    :raises TypeError: when ``value`` is not a built-in integer (``bool`` is
        rejected).
    :raises ValueError: when ``value`` is negative.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, slots=True, order=True)
class RowRange:
    """A non-empty, half-open range of stable source-row offsets.

    Represents ``[start, stop)`` over the source's stable row-offset space;
    ``stop > start`` is enforced, so an empty range can never be represented.
    Ordering follows ``(start, stop)``, which makes sorted or merged range
    lists deterministic.

    :raises TypeError: when ``start`` or ``stop`` is not a built-in integer
        (``bool`` is rejected).
    :raises ValueError: when ``start`` or ``stop`` is negative, or ``stop``
        does not exceed ``start``.

    Example::

        >>> from veridist.engine.outcome import RowRange
        >>> RowRange(2, 5).row_count
        3
    """

    start: int
    stop: int

    def __post_init__(self) -> None:
        """Enforce non-negative, strictly non-empty half-open bounds."""

        _require_non_negative_integer("start", self.start)
        _require_non_negative_integer("stop", self.stop)
        if self.stop <= self.start:
            raise ValueError("row range must be non-empty")

    @property
    def row_count(self) -> int:
        """Return the number of rows this range covers (``stop - start``)."""
        return self.stop - self.start


@dataclass(frozen=True, slots=True, order=True)
class KnownExtent:
    """A half-open expected source extent; an empty source is valid.

    Unlike :class:`RowRange`, ``stop >= start`` is allowed: ``KnownExtent(3,
    3)`` is the exact extent of an empty source.

    :raises TypeError: when ``start`` or ``stop`` is not a built-in integer
        (``bool`` is rejected).
    :raises ValueError: when ``start`` or ``stop`` is negative, or ``stop``
        precedes ``start``.

    Example::

        >>> from veridist.engine.outcome import KnownExtent
        >>> KnownExtent(0, 0).row_count
        0
    """

    start: int
    stop: int

    def __post_init__(self) -> None:
        """Enforce non-negative bounds that may be empty (``stop >= start``)."""

        _require_non_negative_integer("start", self.start)
        _require_non_negative_integer("stop", self.stop)
        if self.stop < self.start:
            raise ValueError("known extent stop must not precede start")

    @property
    def row_count(self) -> int:
        """Return the number of rows this extent covers (``stop - start``)."""
        return self.stop - self.start


def _canonical_ranges(ranges: tuple[RowRange, ...]) -> tuple[RowRange, ...]:
    """Canonicalize a processed-range tuple: ordered, disjoint, adjacency-merged.

    The result is the unique canonical form of the input: ranges must arrive
    in non-decreasing ``start`` order and may neither overlap nor repeat;
    ranges that touch (``start == previous.stop``) are merged into one.

    :param ranges: the candidate processed ranges; must be exactly a ``tuple``.
    :returns: the canonical tuple, never empty unless the input was empty.
    :raises TypeError: when ``ranges`` is not a ``tuple`` or an item is not
        exactly a ``RowRange``.
    :raises ValueError: when a range starts before the previous one (out of
        order) or overlaps/repeats it.
    """

    if type(ranges) is not tuple:
        raise TypeError("processed_ranges must be a tuple")
    canonical: list[RowRange] = []
    for item in ranges:
        if type(item) is not RowRange:
            raise TypeError("processed_ranges must contain RowRange values")
        if not canonical:
            canonical.append(item)
            continue
        previous = canonical[-1]
        if item.start < previous.start:
            raise ValueError("processed_ranges must be ordered")
        if item.start < previous.stop:
            raise ValueError("processed_ranges must not overlap or repeat")
        if item.start == previous.stop:
            canonical[-1] = RowRange(previous.start, item.stop)
        else:
            canonical.append(item)
    return tuple(canonical)


def _validate_chunk_counts(accepted_chunk_count: int, empty_chunk_count: int) -> None:
    """Enforce the chunk-count contract shared by both coverage types.

    :param accepted_chunk_count: chunks accepted so far.
    :param empty_chunk_count: accepted chunks that carried no rows.
    :raises TypeError: when either value is not a built-in integer.
    :raises ValueError: when either is negative, or the empty count exceeds
        the accepted count.
    """

    _require_non_negative_integer("accepted_chunk_count", accepted_chunk_count)
    _require_non_negative_integer("empty_chunk_count", empty_chunk_count)
    if empty_chunk_count > accepted_chunk_count:
        raise ValueError("empty_chunk_count cannot exceed accepted_chunk_count")


@dataclass(frozen=True, slots=True)
class KnownCoverage:
    """Exact processed and missing coverage within a known final extent.

    Frozen invariants: ``processed_ranges`` is canonicalized at construction
    (ordered, non-overlapping, adjacency-merged by :func:`_canonical_ranges`)
    and every range must lie inside ``extent``; chunk counts are non-negative
    with ``empty_chunk_count <= accepted_chunk_count``; and any processed
    range requires at least one accepted chunk. :attr:`missing_ranges` is
    derived on access, never stored, so it is always exact with respect to
    the stored facts.

    :raises TypeError: when ``extent`` is not exactly a ``KnownExtent`` or
        ``processed_ranges`` is not a tuple of ``RowRange``.
    :raises ValueError: on out-of-order, overlapping or repeated ranges, a
        range outside the extent, invalid chunk counts, or processed ranges
        without an accepted chunk.

    Example::

        >>> from veridist.engine.outcome import KnownCoverage, KnownExtent, RowRange
        >>> coverage = KnownCoverage(
        ...     extent=KnownExtent(0, 10),
        ...     processed_ranges=(RowRange(0, 4), RowRange(6, 10)),
        ...     accepted_chunk_count=2,
        ...     empty_chunk_count=0,
        ... )
        >>> coverage.missing_ranges
        (RowRange(start=4, stop=6),)
        >>> coverage.missing_row_count
        2
    """

    extent: KnownExtent
    processed_ranges: tuple[RowRange, ...]
    accepted_chunk_count: int
    empty_chunk_count: int

    def __post_init__(self) -> None:
        """Canonicalize the processed ranges and validate extent and chunk counts."""

        if type(self.extent) is not KnownExtent:
            raise TypeError("extent must be a KnownExtent")
        canonical = _canonical_ranges(self.processed_ranges)
        for item in canonical:
            if item.start < self.extent.start or item.stop > self.extent.stop:
                raise ValueError("processed range lies outside the known extent")
        _validate_chunk_counts(self.accepted_chunk_count, self.empty_chunk_count)
        if canonical and self.accepted_chunk_count == 0:
            raise ValueError("processed ranges require an accepted chunk")
        object.__setattr__(self, "processed_ranges", canonical)

    @property
    def processed_row_count(self) -> int:
        """Return the total number of rows covered by the processed ranges."""
        return sum(item.row_count for item in self.processed_ranges)

    @property
    def missing_ranges(self) -> tuple[RowRange, ...]:
        """Return the exact complement of the processed ranges inside the extent.

        The gaps are returned in ascending order and may be empty (when the
        processed ranges tile the whole extent) but never overlap each other
        or the processed ranges.
        """
        missing: list[RowRange] = []
        cursor = self.extent.start
        for item in self.processed_ranges:
            if cursor < item.start:
                missing.append(RowRange(cursor, item.start))
            cursor = item.stop
        if cursor < self.extent.stop:
            missing.append(RowRange(cursor, self.extent.stop))
        return tuple(missing)

    @property
    def missing_row_count(self) -> int:
        """Return the number of extent rows not covered by the processed ranges."""
        return self.extent.row_count - self.processed_row_count


@dataclass(frozen=True, slots=True)
class UnknownMissingRanges:
    """Exact progress when failure prevents learning the source's final extent.

    Used when the failure happened before the source's total extent became
    known: ``processed_ranges`` and the chunk counts are exact facts about
    what was processed, but the missing remainder cannot be enumerated, so
    :attr:`reason` permanently carries ``FailureCode.MISSING_RANGE_UNKNOWN``
    and the missing ranges are *unknown*, not zero. The same canonicalization
    and chunk-count invariants as :class:`KnownCoverage` apply.

    :raises TypeError: when ``processed_ranges`` is not a tuple of
        ``RowRange``.
    :raises ValueError: on out-of-order, overlapping or repeated ranges,
        invalid chunk counts, or processed ranges without an accepted chunk.

    Example::

        >>> from veridist.engine.outcome import RowRange, UnknownMissingRanges
        >>> unknown = UnknownMissingRanges(
        ...     processed_ranges=(RowRange(0, 3),),
        ...     accepted_chunk_count=1,
        ...     empty_chunk_count=0,
        ... )
        >>> unknown.reason.value
        'MISSING_RANGE_UNKNOWN'
        >>> unknown.processed_row_count
        3
    """

    processed_ranges: tuple[RowRange, ...]
    accepted_chunk_count: int
    empty_chunk_count: int
    reason: FailureCode = field(init=False, default=FailureCode.MISSING_RANGE_UNKNOWN)

    def __post_init__(self) -> None:
        """Canonicalize the processed ranges and validate chunk counts."""

        canonical = _canonical_ranges(self.processed_ranges)
        _validate_chunk_counts(self.accepted_chunk_count, self.empty_chunk_count)
        if canonical and self.accepted_chunk_count == 0:
            raise ValueError("processed ranges require an accepted chunk")
        object.__setattr__(self, "processed_ranges", canonical)

    @property
    def processed_row_count(self) -> int:
        """Return the total number of rows covered by the processed ranges."""
        return sum(item.row_count for item in self.processed_ranges)


class FailureStage(StrEnum):
    """Stable stage at which the primary execution failure occurred.

    Each member is the stable string label of one execution stage:
    ``preflight`` (source validation before any read), ``delivery`` (chunk
    identity and buffering), ``reduction`` (accumulator transition),
    ``checkpoint`` (store read/compare-and-swap), ``sink`` (external effect),
    ``finalization`` (report construction) and ``cancellation``.
    """

    PREFLIGHT = "preflight"
    DELIVERY = "delivery"
    REDUCTION = "reduction"
    CHECKPOINT = "checkpoint"
    SINK = "sink"
    FINALIZATION = "finalization"
    CANCELLATION = "cancellation"


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """A context-free public cause retaining only typed, allowlisted facts.

    Deliberately carries no message, path, payload or diagnostic context:
    only the :class:`~veridist.engine.errors.FailureCode` and the
    :class:`FailureStage` at which the failure occurred. That makes a record
    safe to expose publicly and to serialize, while the full context stays
    inside the originating :class:`~veridist.engine.errors.EngineContractError`.

    :raises TypeError: when ``code`` is not a ``FailureCode`` or ``stage`` is
        not a ``FailureStage``.

    Example::

        >>> from veridist.engine.errors import FailureCode
        >>> from veridist.engine.outcome import FailureRecord, FailureStage
        >>> record = FailureRecord(FailureCode.MISSING_CHUNK, FailureStage.DELIVERY)
        >>> (record.code.value, record.stage.value)
        ('MISSING_CHUNK', 'delivery')
    """

    code: FailureCode
    stage: FailureStage

    def __post_init__(self) -> None:
        """Require exact ``FailureCode`` and ``FailureStage`` members."""

        if not isinstance(self.code, FailureCode):
            raise TypeError("code must be a FailureCode")
        if not isinstance(self.stage, FailureStage):
            raise TypeError("stage must be a FailureStage")


class OutcomeStatus(StrEnum):
    """The exhaustive public execution-outcome tags.

    Exactly three tags exist — ``complete``, ``partial`` and ``failed`` — and
    every :data:`ExecutionOutcome` reports one through its :attr:`status`
    property; there is no fourth state and no tag is overloaded.
    """

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class CompleteOutcome:
    """Execution reached a known final extent without a failure.

    Construction is refused unless the coverage is known *and* complete: a
    ``CompleteOutcome`` can never carry missing ranges, so ``complete`` and
    ``status`` are structurally true for every instance.

    :raises TypeError: when ``coverage`` is not exactly a ``KnownCoverage``.
    :raises ValueError: when the coverage still has missing ranges.

    Example::

        >>> from veridist.engine.outcome import (
        ...     CompleteOutcome,
        ...     KnownCoverage,
        ...     KnownExtent,
        ...     RowRange,
        ... )
        >>> outcome = CompleteOutcome(
        ...     KnownCoverage(KnownExtent(0, 4), (RowRange(0, 4),), 1, 0)
        ... )
        >>> (outcome.status.value, outcome.complete)
        ('complete', True)
    """

    coverage: KnownCoverage

    def __post_init__(self) -> None:
        """Refuse non-``KnownCoverage`` or coverage that still has missing ranges."""

        if type(self.coverage) is not KnownCoverage:
            raise TypeError("complete coverage must be known")
        if self.coverage.missing_ranges:
            raise ValueError("complete outcome cannot contain missing ranges")

    @property
    def status(self) -> OutcomeStatus:
        """Return ``OutcomeStatus.COMPLETE``."""
        return OutcomeStatus.COMPLETE

    @property
    def complete(self) -> bool:
        """Return ``True``; a complete outcome is always complete."""
        return True


@dataclass(frozen=True, slots=True)
class PartialOutcome:
    """Known incomplete execution progress, never a scientific fit value.

    Carries the exact known coverage (processed and missing ranges) plus the
    typed public failure record. Construction is refused unless some rows
    were processed *and* some ranges are missing: an outcome with nothing
    processed, or with nothing missing, is not partial and must be reported
    as failed or complete instead.

    :raises TypeError: when ``coverage`` is not exactly a ``KnownCoverage``
        or ``failure`` is not exactly a ``FailureRecord``.
    :raises ValueError: when no rows were processed or no ranges are missing.

    Example::

        >>> from veridist.engine.errors import FailureCode
        >>> from veridist.engine.outcome import (
        ...     FailureRecord,
        ...     FailureStage,
        ...     KnownCoverage,
        ...     KnownExtent,
        ...     PartialOutcome,
        ...     RowRange,
        ... )
        >>> outcome = PartialOutcome(
        ...     KnownCoverage(KnownExtent(0, 10), (RowRange(0, 4),), 1, 0),
        ...     FailureRecord(FailureCode.MISSING_CHUNK, FailureStage.DELIVERY),
        ... )
        >>> (outcome.status.value, outcome.complete)
        ('partial', False)
    """

    coverage: KnownCoverage
    failure: FailureRecord

    def __post_init__(self) -> None:
        """Require known coverage with processed rows and missing ranges."""

        if type(self.coverage) is not KnownCoverage:
            raise TypeError("partial coverage must be known")
        if type(self.failure) is not FailureRecord:
            raise TypeError("failure must be a FailureRecord")
        if self.coverage.processed_row_count == 0:
            raise ValueError("partial outcome requires processed rows")
        if not self.coverage.missing_ranges:
            raise ValueError("partial outcome requires exact missing ranges")

    @property
    def status(self) -> OutcomeStatus:
        """Return ``OutcomeStatus.PARTIAL``."""
        return OutcomeStatus.PARTIAL

    @property
    def complete(self) -> bool:
        """Return ``False``; a partial outcome is never complete."""
        return False


Coverage: TypeAlias = KnownCoverage | UnknownMissingRanges


@dataclass(frozen=True, slots=True)
class FailedOutcome:
    """Execution failed without claiming a partial scientific result.

    Accepts either kind of coverage — exact known coverage or
    :class:`UnknownMissingRanges` — plus the typed public failure record.
    Nothing about the coverage is adjusted by the failure: the coverage is
    whatever was observed, and the record names the cause.

    :raises TypeError: when ``coverage`` is not exactly a ``KnownCoverage``
        or ``UnknownMissingRanges``, or ``failure`` is not exactly a
        ``FailureRecord``.

    Example::

        >>> from veridist.engine.errors import FailureCode
        >>> from veridist.engine.outcome import (
        ...     FailedOutcome,
        ...     FailureRecord,
        ...     FailureStage,
        ...     RowRange,
        ...     UnknownMissingRanges,
        ... )
        >>> outcome = FailedOutcome(
        ...     UnknownMissingRanges((RowRange(0, 2),), 1, 0),
        ...     FailureRecord(FailureCode.SOURCE_OPEN_FAILED, FailureStage.PREFLIGHT),
        ... )
        >>> (outcome.status.value, outcome.complete)
        ('failed', False)
    """

    coverage: Coverage
    failure: FailureRecord

    def __post_init__(self) -> None:
        """Require known or explicitly unknown coverage plus a ``FailureRecord``."""

        if type(self.coverage) not in {KnownCoverage, UnknownMissingRanges}:
            raise TypeError("failed coverage must be known or explicitly unknown")
        if type(self.failure) is not FailureRecord:
            raise TypeError("failure must be a FailureRecord")

    @property
    def status(self) -> OutcomeStatus:
        """Return ``OutcomeStatus.FAILED``."""
        return OutcomeStatus.FAILED

    @property
    def complete(self) -> bool:
        """Return ``False``; a failed outcome is never complete."""
        return False


ExecutionOutcome: TypeAlias = CompleteOutcome | PartialOutcome | FailedOutcome


def classify_execution_outcome(
    coverage: Coverage,
    failure: FailureRecord | None,
) -> ExecutionOutcome:
    """Classify final execution facts without inventing coverage or a fit value.

    The single decision point mapping ``(coverage, failure)`` pairs onto the
    three exhaustive outcome tags:

    - no failure, known coverage without missing ranges ->
      :class:`CompleteOutcome`;
    - a failure with unknown coverage -> :class:`FailedOutcome`;
    - a failure with known coverage that processed rows *and* still misses
      ranges -> :class:`PartialOutcome`;
    - a failure with known coverage that processed nothing (or misses
      nothing) -> :class:`FailedOutcome`.

    The classification never fabricates a failure: incomplete or unknown
    coverage with ``failure=None`` is refused, because the engine cannot know
    whether execution really stopped early.

    :param coverage: the exact coverage facts; must be a ``KnownCoverage`` or
        ``UnknownMissingRanges``.
    :param failure: the typed public failure record, or ``None`` when
        execution completed without failure.
    :returns: one of :class:`CompleteOutcome`, :class:`PartialOutcome` or
        :class:`FailedOutcome`.
    :raises TypeError: when ``coverage`` is not a supported coverage value or
        ``failure`` is neither a ``FailureRecord`` nor ``None``.
    :raises ValueError: when coverage is incomplete or unknown but no failure
        was supplied.

    Example::

        >>> from veridist.engine.errors import FailureCode
        >>> from veridist.engine.outcome import (
        ...     FailureRecord,
        ...     FailureStage,
        ...     KnownCoverage,
        ...     KnownExtent,
        ...     RowRange,
        ...     classify_execution_outcome,
        ... )
        >>> partial_coverage = KnownCoverage(
        ...     extent=KnownExtent(0, 10),
        ...     processed_ranges=(RowRange(0, 4),),
        ...     accepted_chunk_count=1,
        ...     empty_chunk_count=0,
        ... )
        >>> partial = classify_execution_outcome(
        ...     partial_coverage,
        ...     FailureRecord(FailureCode.MISSING_CHUNK, FailureStage.DELIVERY),
        ... )
        >>> partial.status.value
        'partial'
        >>> complete_coverage = KnownCoverage(
        ...     extent=KnownExtent(0, 4),
        ...     processed_ranges=(RowRange(0, 4),),
        ...     accepted_chunk_count=1,
        ...     empty_chunk_count=0,
        ... )
        >>> classify_execution_outcome(complete_coverage, None).status.value
        'complete'
    """

    if type(coverage) not in {KnownCoverage, UnknownMissingRanges}:
        raise TypeError("coverage must be a supported coverage value")
    if failure is not None and type(failure) is not FailureRecord:
        raise TypeError("failure must be a FailureRecord or None")
    if failure is None:
        if type(coverage) is KnownCoverage and not coverage.missing_ranges:
            return CompleteOutcome(coverage)
        raise ValueError("incomplete or unknown coverage requires a typed failure")
    if type(coverage) is UnknownMissingRanges:
        return FailedOutcome(coverage, failure)
    known_coverage = cast(KnownCoverage, coverage)
    if known_coverage.processed_row_count > 0 and known_coverage.missing_ranges:
        return PartialOutcome(known_coverage, failure)
    return FailedOutcome(known_coverage, failure)


__all__ = [
    "CompleteOutcome",
    "Coverage",
    "ExecutionOutcome",
    "FailedOutcome",
    "FailureRecord",
    "FailureStage",
    "KnownCoverage",
    "KnownExtent",
    "OutcomeStatus",
    "PartialOutcome",
    "RowRange",
    "UnknownMissingRanges",
    "classify_execution_outcome",
]