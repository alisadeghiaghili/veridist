"""The mergeable-state contract and its exact-sum base implementation.

A *state* is an immutable value that summarises a multiset of observations.
Updating with a batch or merging with a compatible state returns a new state;
the result depends only on the multiset of observations, never on their order,
their batching or the merge tree. Equal states have equal canonical bytes.

This module supplies the two layers every scale state is built from.
:class:`MergeableState` is the protocol a state type provides: the identity
``empty()``, the pure ``update(batch)`` and ``merge(other)``, the derived
``finalize()``, and the canonical, versioned ``to_bytes()`` / ``from_bytes()``
pair. :class:`ExactSumsState` is the base implementation for the states of the
engine: an observation count and one exact integer sum per term, in units of
``2**-1074``, so every sum is exact and a state depends on the multiset of its
observations only.

The invariance contract. Because every sum is an exact integer and the
canonical bytes encode the exact totals and not how they were accumulated, the
state bytes and their digest are bit-identical for every batch size, every
partitioning, every arrival order and every executor within one numeric
environment; across environments they agree within the reproducibility tolerance
of the estimate. The observation count is capped at ``2**64 - 1``
(``MAX_OBSERVATION_COUNT``); exceeding it is
:class:`~veridist.scale._errors.ScaleStateError` with
``OBSERVATION_LIMIT_EXCEEDED``, never a wraparound.

The bytes. ``to_bytes()`` is a canonical frame — the state tag, the schema
version, the count and each exact sum — and ``from_bytes()`` restores a state of
the same type, refusing an unknown version, another tag, truncated or altered
bytes with ``STATE_TAG_MISMATCH``, ``STATE_VERSION_UNSUPPORTED`` or
``STATE_BYTES_INVALID``; it never migrates a format. A state is an integrity
record, not an authentication.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Protocol, Self, TypeVar, runtime_checkable

from veridist.scale._accumulator import MAX_ELEMENT_UNITS, ExactSum
from veridist.scale._codec import decode_frame, encode_frame
from veridist.scale._errors import ScaleStateError, ScaleStateErrorCode
from veridist.scale._kernels import float64_batch, require_finite
from veridist.statistics.log_likelihood import MAX_OBSERVATION_COUNT

ResultT_co = TypeVar("ResultT_co", covariant=True)


@runtime_checkable
class MergeableState(Protocol[ResultT_co]):
    """What every state type provides.

    * ``empty()`` is the identity: ``merge`` with it returns an equal state.
    * ``update(batch)`` adds one batch; ``merge(other)`` combines two states.
      Both are pure, and ``merge`` is associative and commutative. Updating with
      a concatenation of batches equals merging the updates of any split of them.
    * ``merge`` refuses a state of another type or schema version with
      ``INCOMPATIBLE_STATE``; the count is capped at ``2**64 - 1`` and exceeding
      it is ``OBSERVATION_LIMIT_EXCEEDED``, never a wraparound.
    * ``finalize()`` returns the sufficient statistics derived from the state.
    * ``to_bytes()`` is canonical and versioned; ``from_bytes`` restores a state
      of the same type and refuses unknown versions without migrating them.

    The concrete states of the engine are :class:`~veridist.scale._state.ExactSumsState`
    subclasses and the pilot states of :mod:`veridist.scale._pilot`; the example
    below uses one of the latter to show the identities on a small array.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._pilot import GumbelPilotState
        >>> a = GumbelPilotState.empty().update(np.array([1.0, 2.0]))
        >>> b = GumbelPilotState.empty().update(np.array([3.0, 4.0]))
        >>> a.merge(b) == b.merge(a)  # merge is commutative
        True
        >>> whole = GumbelPilotState.empty().update(np.array([1.0, 2.0, 3.0, 4.0]))
        >>> a.merge(b) == whole  # merging the parts equals the whole
        True
        >>> a.merge(GumbelPilotState.empty()) == a  # empty is the identity
        True
        >>> GumbelPilotState.from_bytes(a.to_bytes()) == a  # canonical bytes round-trip
        True
    """

    STATE_TAG: ClassVar[str]
    SCHEMA_VERSION: ClassVar[int]

    @property
    def count(self) -> int:
        """The number of observations the state holds."""
        ...

    @classmethod
    def empty(cls) -> Self:
        """The identity state: no observation; merging it into another changes nothing."""
        ...

    def update(self, batch: object) -> Self:
        """A new state with one more batch of float64 observations added."""
        ...

    def merge(self, other: Self) -> Self:
        """A new state combining two compatible states exactly."""
        ...

    def finalize(self) -> ResultT_co:
        """The sufficient statistics derived from the state."""
        ...

    def to_bytes(self) -> bytes:
        """The canonical, versioned bytes of the state."""
        ...

    @classmethod
    def from_bytes(cls, data: object) -> Self:
        """Restore a state of this type from :meth:`to_bytes` output."""
        ...


def batch_units(term: Any) -> int:
    """The exact sum of one derived term array in canonical units of ``2**-1074``.

    ``term`` is the per-element value one observation contributes (a float64 array,
    possibly empty); the sum is the exact integer total of its values, so it does not
    depend on their order or on how the array was produced. The unit is the one
    :class:`ExactSumsState` stores its sums in.

    Example::

        >>> from veridist.scale._state import batch_units
        >>> import numpy as np
        >>> batch_units(np.array([0.5, 0.25])) == batch_units(np.array([0.25, 0.5]))
        True
        >>> batch_units(np.array([0.5, 0.5])) == batch_units(np.array([1.0]))
        True
    """

    accumulator = ExactSum()
    accumulator.update(term)
    return accumulator.total_units()


@dataclass(frozen=True, slots=True)
class ExactSumsState(ABC, Generic[ResultT_co]):
    """An observation count and one exact sum per term, in units of ``2**-1074``.

    A subclass names its tag, schema version and number of sums, and supplies
    :meth:`_batch_sums` (the exact integer sums of one validated batch, one per sum)
    and :meth:`finalize`. Every sum is exact, so a state depends on the multiset of
    its observations only. The unit of a sum is ``2**-1074`` unless the subclass
    declares otherwise through :meth:`element_bounds` and its own :meth:`finalize`.
    """

    STATE_TAG: ClassVar[str]
    SCHEMA_VERSION: ClassVar[int]
    SUM_COUNT: ClassVar[int]

    count: int
    sums: tuple[int, ...] = field(repr=False)

    def __post_init__(self) -> None:
        """Guard the constructor: the count, the sums and the bounds they imply.

        ``TypeError`` for a count or a sum that is not a built-in integer, ``ValueError``
        for a count outside ``0 .. MAX_OBSERVATION_COUNT``, a ``sums`` that is not a tuple of
        the declared length, or a sum whose absolute value exceeds ``count`` times its
        element bound.
        """
        if type(self.count) is not int:
            raise TypeError("count must be a built-in integer")
        if not 0 <= self.count <= MAX_OBSERVATION_COUNT:
            raise ValueError("count is outside the unsigned-64 observation bound")
        if type(self.sums) is not tuple or len(self.sums) != self.SUM_COUNT:
            raise ValueError("sums must be a tuple with one entry per sum")
        for value, element_bound in zip(self.sums, self.element_bounds(), strict=True):
            if type(value) is not int:
                raise TypeError("each sum must be a built-in integer")
            if abs(value) > self.count * element_bound:
                raise ValueError("a sum exceeds the bound implied by the count")

    @classmethod
    def empty(cls) -> Self:
        """The identity state: no observation and every sum zero.

        Merging it into a state of the same type returns an equal state; it is the
        starting value of every fold and the neutral element of ``merge``.

        Example::

            >>> import numpy as np
            >>> from veridist.scale._one_pass import ExponentialState
            >>> state = ExponentialState.empty().update(np.array([1.0, 2.0]))
            >>> state.merge(ExponentialState.empty()) == state
            True
        """

        return cls(0, (0,) * cls.SUM_COUNT)

    @classmethod
    def element_bounds(cls) -> tuple[int, ...]:
        """The largest absolute value one observation adds to each sum, in that sum's unit.

        The default is ``MAX_ELEMENT_UNITS`` for every sum (the largest absolute value a
        finite binary64 has in units of ``2**-1074``); a subclass whose term is bounded
        more tightly may override it. The constructor checks every sum against
        ``count * bound`` for these bounds.
        """

        return (MAX_ELEMENT_UNITS,) * cls.SUM_COUNT

    @staticmethod
    @abstractmethod
    def _batch_sums(values: Any) -> tuple[int, ...]:
        """The exact integer sums of a finite batch, one per sum, after domain checks.

        ``values`` is a validated one-dimensional float64 array (finite, and within the
        family's support where the family has one). The result is one exact integer per
        sum, in the unit of that sum; a subclass raises the family's domain error (for
        example ``ScaleStateError`` with ``VALUE_OUT_OF_SUPPORT``) for a value the family
        does not accept.
        """

    @abstractmethod
    def finalize(self) -> ResultT_co:
        """The sufficient statistics of the state.

        A subclass derives its family's statistics from ``count`` and ``sums`` (through
        :func:`~veridist.scale._accumulator.units_to_fraction` or its own rounding), and
        raises the family's estimation failures when the statistics do not determine a
        fit.
        """

    def update(self, batch: object) -> Self:
        """A new state with one more batch of float64 observations.

        ``TypeError`` or ``ValueError`` for a wrong container, dtype or shape;
        ``ScaleStateError`` for a non-finite value, a value outside the family's
        support or a count beyond ``2**64 - 1``. A refused batch leaves nothing
        changed (states are immutable).
        """

        values = float64_batch(batch)
        size = int(values.shape[0])
        if self.count > MAX_OBSERVATION_COUNT - size:
            raise ScaleStateError(ScaleStateErrorCode.OBSERVATION_LIMIT_EXCEEDED)
        require_finite(values)
        added = self._batch_sums(values)
        sums = tuple(total + units for total, units in zip(self.sums, added, strict=True))
        return type(self)(self.count + size, sums)

    def merge(self, other: Self) -> Self:
        """A new state combining two compatible states exactly.

        The sums are added as integers, so the result depends on the two multisets of
        observations only, never on which state was merged into which.

        ``TypeError`` when ``other`` is not a mergeable state;
        :class:`~veridist.scale._errors.ScaleStateError` with ``INCOMPATIBLE_STATE`` for a
        state of another tag or schema version, or with ``OBSERVATION_LIMIT_EXCEEDED`` when
        the combined count would exceed ``2**64 - 1``.
        """

        if not isinstance(other, ExactSumsState):
            raise TypeError("other must be a mergeable state")
        if other.STATE_TAG != self.STATE_TAG or other.SCHEMA_VERSION != self.SCHEMA_VERSION:
            raise ScaleStateError(ScaleStateErrorCode.INCOMPATIBLE_STATE)
        if self.count > MAX_OBSERVATION_COUNT - other.count:
            raise ScaleStateError(ScaleStateErrorCode.OBSERVATION_LIMIT_EXCEEDED)
        sums = tuple(left + right for left, right in zip(self.sums, other.sums, strict=True))
        return type(self)(self.count + other.count, sums)

    def to_bytes(self) -> bytes:
        """Canonical bytes: tag, schema version, count and each exact sum.

        The frame is deterministic: equal states have equal bytes, and the bytes are the
        state record a fit stores and digests. See :mod:`veridist.scale._codec`.

        Example::

            >>> import numpy as np
            >>> from veridist.scale._one_pass import ExponentialState
            >>> a = ExponentialState.empty().update(np.array([1.0, 2.0]))
            >>> b = ExponentialState.empty().update(np.array([2.0, 1.0]))
            >>> a.to_bytes() == b.to_bytes()  # the same multiset, in another order
            True
        """

        return encode_frame(self.STATE_TAG, self.SCHEMA_VERSION, self.count, self.sums)

    @classmethod
    def from_bytes(cls, data: object) -> Self:
        """Restore a state of this type from :meth:`to_bytes` output.

        ``TypeError`` for a non-bytes argument; otherwise ``ScaleStateError`` with
        ``STATE_TAG_MISMATCH`` (another state type), ``STATE_VERSION_UNSUPPORTED``
        or ``STATE_BYTES_INVALID`` (truncated, altered, non-canonical or out of
        range).
        """

        count, sums = decode_frame(
            data, tag=cls.STATE_TAG, version=cls.SCHEMA_VERSION, integer_count=cls.SUM_COUNT
        )
        try:
            return cls(count, sums)
        except (TypeError, ValueError) as error:
            raise ScaleStateError(ScaleStateErrorCode.STATE_BYTES_INVALID) from error
