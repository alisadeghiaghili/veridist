"""The combination matrix: which kind of observation, truncation and weight each operation takes.

Every cell of the cross product of a censoring kind (exact, right, left, interval), a
truncation type (none, left, right, two-sided) and a weight kind (none, integer frequency,
analytic) is either supported by an operation or refused with a typed
:class:`~veridist.engine.errors.CapabilityCode`; nothing falls through untyped.  The matrix is
one table, :func:`cell_status`, and the entry points that gate their input consult it.

* ``LOG_LIKELIHOOD``: all sixteen censoring and truncation cells, with no weights or with
  integer frequency weights.
* ``FIT``: exact and right-censored observations without a window, with no weights or
  frequency weights (as before censoring and truncation were modelled); every other cell is
  refused until fitting for that data kind is available.
* Analytic weights are refused by both until they are available.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from typing import Any, Final, cast

from veridist.domain.lifetimes import (
    ExactLifetime,
    IntervalCensoredLifetime,
    LeftCensoredLifetime,
    RightCensoredLifetime,
)
from veridist.domain.values import (
    ExactValue,
    IntervalCensoredValue,
    LeftCensoredValue,
    RightCensoredValue,
)
from veridist.engine.errors import CapabilityCode, CapabilityError


class CensoringKind(StrEnum):
    """What is known about an observation: its value, or a set the value lies in.

    One axis of the combination matrix.  ``EXACT`` names an observed value, ``RIGHT`` a
    censoring point above which the value lies, ``LEFT`` a point below which it lies,
    ``INTERVAL`` a closed-open interval containing it.

    Example::

        >>> from veridist.domain._combinations import CensoringKind
        >>> [kind.value for kind in CensoringKind]
        ['exact', 'right', 'left', 'interval']
    """

    EXACT = "exact"
    RIGHT = "right"
    LEFT = "left"
    INTERVAL = "interval"


class TruncationKind(StrEnum):
    """Which sides of its window an observation is truncated on.

    One axis of the combination matrix: ``NONE`` (no window), ``LEFT`` (only a lower
    end), ``RIGHT`` (only an upper end) or ``TWO_SIDED`` (both ends).  An observation's
    kind is derived from its ``truncation_lower`` / ``truncation_upper`` attributes by
    :func:`observation_cell`.

    Example::

        >>> from veridist.domain._combinations import TruncationKind
        >>> [kind.value for kind in TruncationKind]
        ['none', 'left', 'right', 'two_sided']
    """

    NONE = "none"
    LEFT = "left"
    RIGHT = "right"
    TWO_SIDED = "two_sided"


class WeightKind(StrEnum):
    """The declared kind of the weights of the rows.

    One axis of the combination matrix: ``NONE`` (unweighted), ``FREQUENCY`` (integer
    counts of identical rows) or ``ANALYTIC`` (analytic weights, refused until they
    arrive).

    Example::

        >>> from veridist.domain._combinations import WeightKind
        >>> [kind.value for kind in WeightKind]
        ['none', 'frequency', 'analytic']
    """

    NONE = "none"
    FREQUENCY = "frequency"
    ANALYTIC = "analytic"


class CellOperation(StrEnum):
    """The operations the matrix describes.

    ``LOG_LIKELIHOOD`` (the log-likelihood entry points) and ``FIT`` (the fitting entry
    points); :func:`cell_status` answers for one operation at a time.
    """

    LOG_LIKELIHOOD = "log_likelihood"
    FIT = "fit"


#: The message of the ``DATA_KIND_FIT_UNAVAILABLE`` refusal: fitting for a data kind the
#: matrix does not take yet (left- or interval-censored, or any truncation window).
FIT_UNAVAILABLE_MESSAGE: Final = "not supported until fitting for this data kind is available"
#: The message of the ``ANALYTIC_WEIGHTS_UNSUPPORTED`` refusal.
ANALYTIC_WEIGHTS_MESSAGE: Final = (
    "analytic weights are not supported yet; they arrive in a later release"
)
#: The shared advice behind the keyword refusals: declare the coarsening per observation.
_DECLARE = (
    "declare it per observation with the typed observation classes "
    "(LeftCensoredLifetime, IntervalCensoredLifetime, LeftCensoredValue, "
    "IntervalCensoredValue, or the truncation_lower and truncation_upper attributes) "
    "or with lifetimes_from_columns and values_from_columns"
)
#: The messages the entry points give when a ``censoring`` or ``truncation`` keyword is
#: passed: both kinds must be declared per observation, not as a fit keyword.
KEYWORD_MESSAGES: Final = {
    "censoring": f"the censoring keyword takes only 'right'; {_DECLARE}",
    "truncation": f"the truncation keyword is not supported; {_DECLARE}",
}


@dataclass(frozen=True, slots=True)
class CellStatus:
    """Whether a cell is supported and, when it is not, the typed reason.

    The value :func:`cell_status` returns: ``supported`` says whether the cell may run,
    and a refused cell carries the ``CapabilityCode`` and the message the entry points
    raise, so every refusal is typed — nothing falls through untyped.

    :param supported: ``True`` when the operation takes the cell.
    :param code: the :class:`~veridist.engine.errors.CapabilityCode` of the refusal, or
        ``None`` when supported.
    :param message: the human-readable refusal text, or ``None`` when supported.

    Example::

        >>> from veridist.domain._combinations import CellStatus
        >>> CellStatus(True)
        CellStatus(supported=True, code=None, message=None)
    """

    supported: bool
    code: CapabilityCode | None = None
    message: str | None = None


_SUPPORTED: Final = CellStatus(True)


def cell_status(
    operation: CellOperation,
    censoring: CensoringKind,
    truncation: TruncationKind,
    weights: WeightKind,
) -> CellStatus:
    """The status of one cell of the matrix for ``operation``.

    Answers the single question the matrix exists for: may ``operation`` run over
    observations of this censoring kind, this truncation type and this weight kind?
    The two rules, in priority order: analytic weights are refused by every operation
    until they arrive; then ``FIT`` supports only exact and right-censored observations
    without a window (with no weights or frequency weights), while ``LOG_LIKELIHOOD``
    supports all sixteen censoring and truncation cells.

    :param operation: the operation cell is asked for.
    :param censoring: the censoring kind of the observations.
    :param truncation: the truncation type of the observations.
    :param weights: the declared weight kind of the rows.
    :returns: a :class:`CellStatus` — ``supported`` with no code and message when the
        cell may run, otherwise the refusal's capability code and message.  Supported
        answers share one immutable instance.
    :raises TypeError: when any argument is not exactly one of the four enumerations —
        the check is on the exact type, so a subclass or a plain string is refused too.

    Example::

        >>> from veridist.domain._combinations import (
        ...     CellOperation, CensoringKind, TruncationKind, WeightKind, cell_status,
        ... )
        >>> cell_status(
        ...     CellOperation.LOG_LIKELIHOOD, CensoringKind.EXACT, TruncationKind.NONE,
        ...     WeightKind.NONE,
        ... )
        CellStatus(supported=True, code=None, message=None)
        >>> left = cell_status(
        ...     CellOperation.FIT, CensoringKind.LEFT, TruncationKind.NONE, WeightKind.NONE
        ... )
        >>> left.supported, left.code.value
        (False, 'DATA_KIND_FIT_UNAVAILABLE')
    """

    if (
        type(operation) is not CellOperation
        or type(censoring) is not CensoringKind
        or type(truncation) is not TruncationKind
        or type(weights) is not WeightKind
    ):
        raise TypeError("a cell is an operation, a censoring kind, a truncation and a weight kind")
    if weights is WeightKind.ANALYTIC:
        return CellStatus(
            False, CapabilityCode.ANALYTIC_WEIGHTS_UNSUPPORTED, ANALYTIC_WEIGHTS_MESSAGE
        )
    if operation is CellOperation.FIT and (
        censoring in (CensoringKind.LEFT, CensoringKind.INTERVAL)
        or truncation is not TruncationKind.NONE
    ):
        return CellStatus(False, CapabilityCode.DATA_KIND_FIT_UNAVAILABLE, FIT_UNAVAILABLE_MESSAGE)
    return _SUPPORTED


def all_cells() -> tuple[tuple[CensoringKind, TruncationKind, WeightKind], ...]:
    """The full cross product of the matrix, in a fixed order.

    The 48 cells (four censoring kinds times four truncation types times three weight
    kinds) as ``(censoring, truncation, weights)`` tuples, in ``itertools.product``
    order over the declaration order of the enumerations — stable across runs, so tests
    and reports can iterate a fixed sequence without sorting.

    :returns: a tuple of 48 cells.

    Example::

        >>> from veridist.domain._combinations import all_cells
        >>> len(all_cells())
        48
        >>> all_cells()[0][0].value, all_cells()[0][1].value, all_cells()[0][2].value
        ('exact', 'none', 'none')
    """

    return tuple(product(CensoringKind, TruncationKind, WeightKind))


#: The exact type of each of the eight observation classes and its
#: :class:`CensoringKind`; the lookup :func:`observation_cell` classifies by.
CENSORING_KINDS: Final = {
    ExactLifetime: CensoringKind.EXACT,
    RightCensoredLifetime: CensoringKind.RIGHT,
    LeftCensoredLifetime: CensoringKind.LEFT,
    IntervalCensoredLifetime: CensoringKind.INTERVAL,
    ExactValue: CensoringKind.EXACT,
    RightCensoredValue: CensoringKind.RIGHT,
    LeftCensoredValue: CensoringKind.LEFT,
    IntervalCensoredValue: CensoringKind.INTERVAL,
}


def observation_cell(observation: object) -> tuple[CensoringKind, TruncationKind]:
    """The censoring kind and the truncation type of one observation.

    Classifies a single observation object into its cell on the two observation axes of
    the matrix: the censoring kind comes from its exact class (the
    :data:`CENSORING_KINDS` lookup — the eight typed observation classes and nothing
    else), and the truncation type from which of its ``truncation_lower`` /
    ``truncation_upper`` attributes are present (both set: ``TWO_SIDED``; one set:
    ``LEFT`` or ``RIGHT``; neither: ``NONE``).  Since the attributes are normalised at
    construction, an open infinity is already ``None`` and counts as not truncated.

    :param observation: any object; classified by its exact type, never by duck typing.
    :returns: the ``(censoring, truncation)`` pair of the observation's cell.
    :raises TypeError: when ``observation`` is not one of the eight observation types
        (a lifetime or a real-value observation).

    Example::

        >>> from veridist.domain import ExactLifetime
        >>> from veridist.domain._combinations import observation_cell
        >>> observation_cell(ExactLifetime(5))
        (<CensoringKind.EXACT: 'exact'>, <TruncationKind.NONE: 'none'>)
        >>> observation_cell(ExactLifetime(5, truncation_upper=9))
        (<CensoringKind.EXACT: 'exact'>, <TruncationKind.RIGHT: 'right'>)
    """

    kind = CENSORING_KINDS.get(type(observation))
    if kind is None:
        raise TypeError("observation must be a lifetime or real-value observation")
    window = cast(Any, observation)
    low = window.truncation_lower is not None
    high = window.truncation_upper is not None
    if low and high:
        return kind, TruncationKind.TWO_SIDED
    if low:
        return kind, TruncationKind.LEFT
    if high:
        return kind, TruncationKind.RIGHT
    return kind, TruncationKind.NONE


def fit_unavailable() -> CapabilityError:
    """The typed refusal of an observation kind that fitting does not take yet.

    Builds the :class:`~veridist.engine.errors.CapabilityError` the fit entry points
    raise for a left- or interval-censored observation, or any observation with a
    truncation window: the code is ``DATA_KIND_FIT_UNAVAILABLE`` and the message is
    :data:`FIT_UNAVAILABLE_MESSAGE`.

    :returns: a new ``CapabilityError`` instance for the ``DATA_KIND_FIT_UNAVAILABLE``
        code.

    Example::

        >>> from veridist.domain._combinations import fit_unavailable
        >>> error = fit_unavailable()
        >>> error.code.value
        'DATA_KIND_FIT_UNAVAILABLE'
    """

    return CapabilityError(CapabilityCode.DATA_KIND_FIT_UNAVAILABLE, FIT_UNAVAILABLE_MESSAGE)


def require_fit_supported(observations: Iterable[object]) -> None:
    """Refuse, with the typed code of the matrix, the first observation a fit cannot take.

    Walks the observations in order and asks :func:`cell_status` about the ``FIT`` cell
    of each distinct ``(censoring, truncation)`` pair — each distinct cell is consulted
    once, so the cost is bounded by the number of cells, not the number of rows.  The
    first observation whose cell the matrix refuses ends the walk with the matrix's own
    typed error.

    :param observations: an iterable of observation objects (any of the eight typed
        classes, with or without a truncation window).
    :returns: ``None`` when every observation's cell is supported by ``FIT`` (exact or
        right-censored, without a window).
    :raises CapabilityError: for the first left- or interval-censored observation, or
        one carrying a truncation window — with the ``DATA_KIND_FIT_UNAVAILABLE`` code
        of :func:`fit_unavailable`.
    :raises TypeError: for an object that is not an observation at all (delegated to
        :func:`observation_cell`).

    Example::

        >>> from veridist.domain import ExactLifetime, LeftCensoredLifetime
        >>> from veridist.domain._combinations import require_fit_supported
        >>> require_fit_supported([ExactLifetime(5)])
        >>> try:
        ...     require_fit_supported([ExactLifetime(5), LeftCensoredLifetime(2)])
        ... except Exception as error:
        ...     print(error.code.value)
        ...     print(error)
        DATA_KIND_FIT_UNAVAILABLE
        DATA_KIND_FIT_UNAVAILABLE: not supported until fitting for this data kind is available
    """

    seen: set[tuple[CensoringKind, TruncationKind]] = set()
    for observation in observations:
        cell = observation_cell(observation)
        if cell in seen:
            continue
        status = cell_status(CellOperation.FIT, cell[0], cell[1], WeightKind.NONE)
        if not status.supported:
            raise fit_unavailable()
        seen.add(cell)


__all__ = [
    "ANALYTIC_WEIGHTS_MESSAGE",
    "CENSORING_KINDS",
    "FIT_UNAVAILABLE_MESSAGE",
    "KEYWORD_MESSAGES",
    "CellOperation",
    "CellStatus",
    "CensoringKind",
    "TruncationKind",
    "WeightKind",
    "all_cells",
    "cell_status",
    "fit_unavailable",
    "observation_cell",
    "require_fit_supported",
]
