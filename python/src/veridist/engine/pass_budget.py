"""Lazy, auditable enforcement of data-source pass budgets.

A :class:`PassEnforcer` reserves a pass *before* the source iterator is
acquired, so the declared budget can never be silently overspent: the counter
is incremented under a lock before ``iter(source)`` is called, and the excess
attempt is refused with ``PASS_BUDGET_EXCEEDED`` before any read happens. The
enforcer never reads, buffers or closes the source itself; it only counts
acquisitions. Threading contract: the counter and every snapshot are
protected by a :class:`threading.Lock`, so concurrent acquisitions are
serialized and the budget holds under races; the iterator returned by
:meth:`PassEnforcer.begin_pass` is the plain ``iter(source)`` and is not
itself synchronized.

Example::

    >>> from veridist.engine.pass_budget import PassEnforcer
    >>> enforcer = PassEnforcer(max_passes=1)
    >>> list(enforcer.begin_pass([10, 20]))
    [10, 20]
    >>> enforcer.observation
    PassObservation(max_passes=1, actual_pass_count=1)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType
from typing import TypeVar

from veridist.engine.errors import EngineContractError, FailureCode

Item = TypeVar("Item")


class PassBudgetError(EngineContractError):
    """A stable, localization-independent pass-budget failure.

    Raised with ``PASS_BUDGET_EXCEEDED`` when more passes are acquired than
    declared; the context carries ``max_passes``, ``actual_pass_count`` and
    ``attempted_pass`` so the refusal is auditable without a stack trace.
    """


@dataclass(frozen=True, slots=True)
class PassObservation:
    """A closed immutable snapshot of declared and consumed source passes.

    The snapshot is closed by construction: ``actual_pass_count`` can never
    exceed ``max_passes``, so an observation can only ever describe a run
    that honored its budget.

    :raises ValueError: when ``max_passes`` is not a positive built-in
        integer, when ``actual_pass_count`` is not a non-negative built-in
        integer (``bool`` is rejected for both), or when the actual count
        exceeds the budget.

    Example::

        >>> from veridist.engine.pass_budget import PassObservation
        >>> observation = PassObservation(max_passes=2, actual_pass_count=1)
        >>> (observation.max_passes, observation.actual_pass_count)
        (2, 1)
    """

    max_passes: int
    actual_pass_count: int

    def __post_init__(self) -> None:
        """Validate the positive budget and the non-negative, within-budget count."""

        if (
            isinstance(self.max_passes, bool)
            or not isinstance(self.max_passes, int)
            or self.max_passes < 1
        ):
            raise ValueError("max_passes must be a positive integer")
        if (
            isinstance(self.actual_pass_count, bool)
            or not isinstance(self.actual_pass_count, int)
            or self.actual_pass_count < 0
        ):
            raise ValueError("actual_pass_count must be a non-negative integer")
        if self.actual_pass_count > self.max_passes:
            raise ValueError("actual_pass_count cannot exceed max_passes")


class PassEnforcer:
    """Count source iterator acquisitions and reject excess passes pre-read.

    Guarantees: the declared budget is exact — after ``max_passes``
    successful :meth:`begin_pass` calls, the next call raises
    :class:`PassBudgetError` (``PASS_BUDGET_EXCEEDED``) *before* the source
    is touched; every acquisition is counted exactly once, even under
    concurrent callers, because the reserve-and-count step happens inside one
    :class:`threading.Lock` hold; and the recorded history is immutable once
    snapshotted (:attr:`provenance`, :attr:`observation`).

    The enforcer is lazy: nothing is read or buffered at construction, and
    the source iterable is never iterated, copied or closed by the enforcer.
    """

    __slots__ = ("_actual_pass_count", "_lock", "_max_passes")

    def __init__(self, *, max_passes: int) -> None:
        """Create an enforcer with the declared budget and a zero pass count.

        :param max_passes: the maximum number of source passes allowed; must
            be a built-in integer >= 1.
        :raises ValueError: when ``max_passes`` is not a built-in integer >=
            1 (``bool`` is rejected).
        """

        if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes < 1:
            raise ValueError("max_passes must be a positive integer")
        self._max_passes = max_passes
        self._actual_pass_count = 0
        self._lock = Lock()

    @property
    def max_passes(self) -> int:
        """Return the immutable declared pass budget."""
        return self._max_passes

    @property
    def actual_pass_count(self) -> int:
        """Return the number of source iterator acquisitions reserved so far.

        :returns: the locked, current reserved-pass count.
        """

        with self._lock:
            return self._actual_pass_count

    @property
    def provenance(self) -> Mapping[str, int]:
        """Return an immutable snapshot of declared and actual pass counts.

        :returns: a read-only mapping with the ``max_passes`` and
            ``actual_pass_count`` keys, captured atomically under the lock.
        """

        with self._lock:
            return MappingProxyType(
                {
                    "max_passes": self._max_passes,
                    "actual_pass_count": self._actual_pass_count,
                }
            )

    @property
    def observation(self) -> PassObservation:
        """Return a closed typed snapshot for public execution provenance.

        :returns: a :class:`PassObservation` reflecting the locked, current
            counts; the snapshot never changes afterwards.
        """

        with self._lock:
            return PassObservation(self._max_passes, self._actual_pass_count)

    def begin_pass(self, source: Iterable[Item]) -> Iterator[Item]:
        """Reserve a pass before acquiring and returning the source iterator.

        The reservation happens before ``iter(source)`` is called, so a
        refused pass leaves the source untouched and the counter unchanged;
        an accepted pass counts exactly once even when several threads race.

        :param source: the source iterable to acquire; it is not iterated,
            copied or closed here.
        :returns: the plain iterator ``iter(source)``, not synchronized.
        :raises PassBudgetError: with ``PASS_BUDGET_EXCEEDED`` when the
            attempted pass would exceed ``max_passes``; the context carries
            ``max_passes``, ``actual_pass_count`` and ``attempted_pass``.

        Example::

            >>> from veridist.engine.pass_budget import PassBudgetError, PassEnforcer
            >>> enforcer = PassEnforcer(max_passes=2)
            >>> list(enforcer.begin_pass([1, 2]))
            [1, 2]
            >>> list(enforcer.begin_pass([3]))
            [3]
            >>> try:
            ...     enforcer.begin_pass([4])
            ... except PassBudgetError as exc:
            ...     print(exc.code.value)
            PASS_BUDGET_EXCEEDED
            >>> enforcer.provenance["actual_pass_count"]
            2
        """

        with self._lock:
            attempted_pass = self._actual_pass_count + 1
            if attempted_pass > self._max_passes:
                raise PassBudgetError(
                    FailureCode.PASS_BUDGET_EXCEEDED,
                    {
                        "max_passes": self._max_passes,
                        "actual_pass_count": self._actual_pass_count,
                        "attempted_pass": attempted_pass,
                    },
                )
            self._actual_pass_count = attempted_pass
        return iter(source)


__all__ = ["PassBudgetError", "PassEnforcer", "PassObservation"]