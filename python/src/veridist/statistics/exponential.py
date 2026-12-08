"""Fixed-state reductions for the exponential lifetime vertical.

The exponential lifetime model needs only two sufficient statistics — the
number of observations and the number of events with their total lifetime — so
:func:`reduce_exponential_chunks` folds any ragged chunks of exact and
right-censored observations into an O(1) Neumaier-compensated
:class:`ExponentialReductionState` that retains no raw row.  Left- and
interval-censored observations and truncation windows are refused with the
typed ``DATA_KIND_FIT_UNAVAILABLE`` capability error until the closed form
covers them.  :class:`ExponentialCheckpointReducer` is the durable-checkpoint
adapter: hexadecimal float spellings make its round trips exact.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from veridist.domain._combinations import fit_unavailable
from veridist.domain.lifetimes import (
    ExactLifetime,
    IntervalCensoredLifetime,
    LeftCensoredLifetime,
    LifetimeObservation,
    RightCensoredLifetime,
)
from veridist.engine.retry import PureReducer


class _ReductionOverflow(Exception):
    """Internal overflow signal carrying only derived aggregate counts.

    Raised when a lifetime total would leave binary64 range; it holds the
    observation and event counts that would result, never any raw observation
    value.  :func:`reduce_exponential_chunks` keeps classifying the rest of the
    input and re-raises it at the end of the pass, carrying the counts the
    whole input would have produced.
    """

    def __init__(self, observation_count: int, event_count: int) -> None:
        """Carry the derived aggregate counts of the overflowing reduction."""

        self.observation_count = observation_count
        self.event_count = event_count


def _plain_lifetime(observation: object) -> type:
    """The type of an exact or right-censored lifetime without a truncation window.

    The other lifetime kinds, and any kind with a window, are refused with the typed
    ``CapabilityError`` of the fits (the exponential closed form does not take them yet); any
    other object is a ``TypeError``.

    :param observation: any object; only :class:`~veridist.domain.lifetimes.ExactLifetime`
        and :class:`~veridist.domain.lifetimes.RightCensoredLifetime` with both
        ``truncation_lower`` and ``truncation_upper`` ``None`` pass.
    :returns: the observation's own type, which the caller matches against
        ``ExactLifetime`` to count events.
    :raises CapabilityError: with code ``DATA_KIND_FIT_UNAVAILABLE`` for a
        left- or interval-censored observation, or any observation carrying a
        truncation window.
    :raises TypeError: for an object that is not a lifetime observation.
    """

    kind = type(observation)
    if kind is ExactLifetime or kind is RightCensoredLifetime:
        if observation.truncation_lower is None and observation.truncation_upper is None:  # type: ignore[attr-defined]
            return kind
        raise fit_unavailable()
    if kind is LeftCensoredLifetime or kind is IntervalCensoredLifetime:
        raise fit_unavailable()
    raise TypeError("observation must be an exact or right-censored lifetime")


def _require_count(value: int, name: str) -> None:
    """Refuse a count that is not a non-negative built-in integer.

    :param value: the candidate count.
    :param name: the field name used in the message.
    :raises ValueError: for a ``bool``, a non-``int``, or a negative value.
    """

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ExponentialReductionState:
    """O(1) Neumaier-compensated sufficient statistics, with no raw observations.

    The four fields are the sufficient statistics of the exponential lifetime
    model: the observation count, the event count (exact observations only),
    the total lifetime, and its Neumaier compensation term — the exact rounding
    error of the running total, carried separately so the compensated total
    keeps nearly full precision.  Nothing about any individual observation is
    retained, and every operation returns a new state.

    :raises ValueError: when the fields are not internally consistent (a count
        that is not a non-negative integer, ``event_count`` above
        ``observation_count``, a non-finite or negative total, a compensation
        outside the numerical error envelope, or a nonzero total on an empty
        state).
    """

    observation_count: int
    event_count: int
    total_time: float
    compensation: float

    def __post_init__(self) -> None:
        """Refuse any state that is not a consistent, finite reduction of real data."""

        _require_count(self.observation_count, "observation_count")
        _require_count(self.event_count, "event_count")
        if self.event_count > self.observation_count:
            raise ValueError("event_count cannot exceed observation_count")
        if not isfinite(self.total_time) or not isfinite(self.compensation):
            raise ValueError("reduction state must remain finite")
        if self.total_time < 0.0:
            raise ValueError("reduction state cannot contain negative lifetime totals")
        if self.compensation < -max(1e-12, self.total_time * 1e-12):
            raise ValueError("reduction compensation is outside the numerical error envelope")
        if self.total_time + self.compensation < 0.0:
            raise ValueError("compensated lifetime total cannot be negative")
        if self.observation_count == 0 and (self.total_time != 0.0 or self.compensation != 0.0):
            raise ValueError("empty reduction state must have zero totals")

    @classmethod
    def empty(cls) -> ExponentialReductionState:
        """Return the neutral fixed-state reduction value.

        The identity of the reduction: zero observations, zero events, zero
        compensated total.  Merging or adding onto it returns the other operand's
        statistics (within the Neumaier compensation contract).

        :returns: ``ExponentialReductionState(0, 0, 0.0, 0.0)``.

        Example::

            >>> from veridist.domain.lifetimes import ExactLifetime
            >>> from veridist.statistics.exponential import ExponentialReductionState
            >>> state = ExponentialReductionState.empty().add(ExactLifetime(1.5))
            >>> state.observation_count, state.event_count, state.summed_time
            (1, 1, 1.5)
        """

        return cls(0, 0, 0.0, 0.0)

    @property
    def summed_time(self) -> float:
        """Return the compensated total, failing if the final addition overflows.

        The total plus its Neumaier compensation — the reduction's best estimate
        of the exact lifetime sum.

        :returns: the compensated total as a finite ``float``.
        :raises _ReductionOverflow: (internal signal) when the total plus the
            compensation is not finite; :func:`reduce_exponential_chunks`
            re-raises it carrying the input's aggregate counts.
        """

        value = self.total_time + self.compensation
        if not isfinite(value):
            raise _ReductionOverflow(self.observation_count, self.event_count)
        return value

    def _add_value(
        self, value: float, observation_increment: int, event_increment: int
    ) -> ExponentialReductionState:
        """Add one exact contribution to the total with Neumaier compensation.

        The running total absorbs ``value`` and the exact rounding error of that
        absorption goes into the compensation term (the larger operand drives
        the error term, so no precision is lost when ``value`` is smaller than
        the running total).  The new state is revalidated by ``__post_init__``.

        :raises _ReductionOverflow: (internal signal) when the updated total or
            compensation would leave binary64 range.
        """

        updated_total = self.total_time + value
        if not isfinite(updated_total):
            raise _ReductionOverflow(
                self.observation_count + observation_increment,
                self.event_count + event_increment,
            )
        if abs(self.total_time) >= abs(value):
            updated_compensation = self.compensation + (self.total_time - updated_total + value)
        else:
            updated_compensation = self.compensation + (value - updated_total + self.total_time)
        if not isfinite(updated_compensation):
            raise _ReductionOverflow(
                self.observation_count + observation_increment,
                self.event_count + event_increment,
            )
        return ExponentialReductionState(
            self.observation_count + observation_increment,
            self.event_count + event_increment,
            updated_total,
            updated_compensation,
        )

    def add(self, observation: LifetimeObservation) -> ExponentialReductionState:
        """Return a new state after one validated exact or right-censored observation.

        An exact observation contributes its time and one event; a right-censored
        observation contributes its time and no event.  Left- and interval-censored
        observations, and any observation with a truncation window, are refused.

        :param observation: an :class:`~veridist.domain.lifetimes.ExactLifetime`
            or :class:`~veridist.domain.lifetimes.RightCensoredLifetime` without
            a truncation window.
        :returns: a new state with the observation absorbed; this one is unchanged.
        :raises CapabilityError: with code ``DATA_KIND_FIT_UNAVAILABLE`` for a
            left- or interval-censored observation or one with a window.
        :raises TypeError: for an object that is not a lifetime observation.
        :raises _ReductionOverflow: (internal signal) when the total would leave
            binary64 range.

        Example::

            >>> from veridist.domain.lifetimes import ExactLifetime, RightCensoredLifetime
            >>> from veridist.statistics.exponential import ExponentialReductionState
            >>> state = ExponentialReductionState.empty()
            >>> state = state.add(ExactLifetime(1.0)).add(RightCensoredLifetime(2.0))
            >>> state.observation_count, state.event_count, state.summed_time
            (2, 1, 3.0)
        """

        kind = _plain_lifetime(observation)
        return self._add_value(float(observation.time), 1, 1 if kind is ExactLifetime else 0)

    def merge(self, other: ExponentialReductionState) -> ExponentialReductionState:
        """Merge two compatible states; partition order has a tolerance-only contract.

        The counts add exactly; the two totals and their compensations are
        absorbed one Neumaier step at a time, so the merged compensated total is
        the exact sum up to the compensation's error envelope — independent of
        the partition only to within that tolerance.

        :param other: another state; the fields add, there is no family or
            parameter compatibility to check (one family, one parameter set).
        :returns: a new state; neither operand is changed.
        :raises TypeError: when ``other`` is not an
            :class:`ExponentialReductionState`.
        :raises _ReductionOverflow: (internal signal) when a combined total or
            compensation would leave binary64 range.
        """

        if type(other) is not ExponentialReductionState:
            raise TypeError("other must be an ExponentialReductionState")
        combined = self._add_value(other.total_time, other.observation_count, other.event_count)
        return combined._add_value(other.compensation, 0, 0)


class ExponentialCheckpointReducer(PureReducer[ExponentialReductionState]):
    """Pure reducer adapter for durable checkpointed exponential chunks.

    State uses hexadecimal float spellings so checkpoint round trips preserve
    the exact binary64 sufficient statistics without retaining raw rows.
    Payloads are canonical JSON arrays of ``[time, event_observed]`` pairs.
    """

    reducer_id = "exponential-reduction-v1"
    accumulator_schema = "exponential-reduction-v1"

    def decode_state(self, state: bytes) -> ExponentialReductionState:
        """Rebuild a state from its checkpoint bytes.

        :param state: UTF-8 JSON with the keys ``observation_count``,
            ``event_count``, ``total_time`` and ``compensation``; the two float
            fields are hexadecimal spellings, so the round trip is exact.
        :returns: the revalidated state; equal to the one it was encoded from.
        :raises ValueError: when the payload is not a JSON object, or a field
            is not convertible.
        :raises OverflowError: from ``float.fromhex`` for a malformed spelling.
        """

        value = json.loads(state.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("reduction state must be an object")
        return ExponentialReductionState(
            int(value["observation_count"]),
            int(value["event_count"]),
            float.fromhex(value["total_time"]),
            float.fromhex(value["compensation"]),
        )

    def reduce(
        self,
        accumulator: ExponentialReductionState,
        payload: bytes,
    ) -> ExponentialReductionState:
        """Fold one checkpoint payload's rows into the accumulator state.

        :param accumulator: the state to continue from.
        :param payload: UTF-8 JSON array of ``[time, event_observed]`` pairs;
            a truthy flag makes the row an exact observation, a falsy one a
            right-censored lifetime.
        :returns: a new state with every row absorbed, in payload order.
        :raises ValueError: when the payload is not a JSON array, or a row is
            not a two-element list.
        :raises CapabilityError: never in practice — the encoded kinds are
            exact and right-censored by construction.
        :raises _ReductionOverflow: (internal signal) when a row's time would
            push the total out of binary64 range.

        Example::

            >>> from veridist.domain.lifetimes import ExactLifetime
            >>> from veridist.statistics.exponential import (
            ...     ExponentialCheckpointReducer,
            ...     ExponentialReductionState,
            ... )
            >>> reducer = ExponentialCheckpointReducer()
            >>> state = ExponentialReductionState.empty().add(ExactLifetime(1.0))
            >>> updated = reducer.reduce(state, b'[[1.0, true], [2.0, false]]')
            >>> updated.observation_count, updated.event_count, updated.summed_time
            (3, 2, 4.0)
        """

        rows = json.loads(payload.decode("utf-8"))
        if not isinstance(rows, list):
            raise ValueError("reduction payload must be an array")
        state = accumulator
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("reduction row must contain time and event flag")
            time, event_observed = row
            observation: LifetimeObservation = (
                ExactLifetime(time) if event_observed else RightCensoredLifetime(time)
            )
            state = state.add(observation)
        return state

    def encode_state(self, accumulator: ExponentialReductionState) -> bytes:
        """Serialize a state to checkpoint bytes, exactly and deterministically.

        :param accumulator: the state to encode; must be of this exact type.
        :returns: UTF-8 JSON with sorted keys and compact separators; the float
            fields use hexadecimal spellings, so
            ``decode_state(encode_state(s)) == s`` holds for every state.
        :raises TypeError: when ``accumulator`` is not an
            :class:`ExponentialReductionState`.
        """

        if type(accumulator) is not ExponentialReductionState:
            raise TypeError("accumulator must be ExponentialReductionState")
        return json.dumps(
            {
                "compensation": accumulator.compensation.hex(),
                "event_count": accumulator.event_count,
                "observation_count": accumulator.observation_count,
                "total_time": accumulator.total_time.hex(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")


def reduce_exponential_chunks(
    chunks: Iterable[Iterable[LifetimeObservation]],
) -> ExponentialReductionState:
    """Reduce ragged chunks in their caller-declared canonical input order.

    Every observation is absorbed into the compensated sufficient statistics;
    the input is consumed in the order given, and the result depends on that
    order only through the Neumaier compensation's error envelope.  An overflow
    anywhere does not stop the pass: the remaining rows are still classified,
    and the signal is re-raised at the end carrying the counts the whole input
    would have produced.

    :param chunks: an iterable of iterables of lifetime observations; only
        exact and right-censored observations without a truncation window are
        admitted.
    :returns: the reduced state; ``ExponentialReductionState.empty()`` for an
        empty input.
    :raises TypeError: when ``chunks`` or a chunk is not iterable, or an
        observation is not a lifetime observation.
    :raises CapabilityError: with code ``DATA_KIND_FIT_UNAVAILABLE`` for a
        left- or interval-censored observation or one with a truncation window.
    :raises _ReductionOverflow: (internal signal) when a lifetime total would
        leave binary64 range.

    Example::

        >>> from veridist.domain.lifetimes import ExactLifetime, RightCensoredLifetime
        >>> from veridist.statistics.exponential import reduce_exponential_chunks
        >>> state = reduce_exponential_chunks([[ExactLifetime(1.0), RightCensoredLifetime(2.0)]])
        >>> state.observation_count, state.event_count, state.summed_time
        (2, 1, 3.0)
        >>> round(state.event_count / state.summed_time, 6)
        0.333333
    """

    if not isinstance(chunks, Iterable):
        raise TypeError("chunks must be an iterable of observation iterables")
    state = ExponentialReductionState.empty()
    overflow_counts: tuple[int, int] | None = None
    for chunk in chunks:
        if not isinstance(chunk, Iterable):
            raise TypeError("each chunk must be an iterable of lifetime observations")
        for observation in chunk:
            if overflow_counts is None:
                try:
                    state = state.add(observation)
                    continue
                except _ReductionOverflow as error:
                    overflow_counts = (error.observation_count, error.event_count)
                    continue
            events = 1 if _plain_lifetime(observation) is ExactLifetime else 0
            assert overflow_counts is not None
            overflow_counts = (overflow_counts[0] + 1, overflow_counts[1] + events)
    if overflow_counts is not None:
        raise _ReductionOverflow(*overflow_counts)
    return state


__all__ = ["ExponentialCheckpointReducer", "ExponentialReductionState", "reduce_exponential_chunks"]
