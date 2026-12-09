"""Typed, locale-neutral lifetime observations for supported fit verticals.

Four kinds of observation of a non-negative duration are described, each a frozen value:

* :class:`ExactLifetime`: the event was observed at ``time``;
* :class:`RightCensoredLifetime`: the unit was still event-free at ``time``;
* :class:`LeftCensoredLifetime`: the event had already happened by ``time`` (a detection
  limit, or a unit found failed at its first inspection);
* :class:`IntervalCensoredLifetime`: the event happened after ``lower`` and by ``upper``
  (a unit found failed between two inspections).  Equal bounds are refused: an exact
  observation contributes a density and an interval a probability, and the two are not on
  one scale, so the exact type must be used.

Each of them may also carry a truncation window through the keyword-only attributes
``truncation_lower`` and ``truncation_upper`` (``None`` for an open side); see
:mod:`veridist.domain._truncation` for the rules.  The censoring and the truncation are
assumed independent of the lifetime (coarsening at random).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite

from veridist.domain._numeric import is_real
from veridist.domain._truncation import (
    check_exact,
    check_interval,
    check_left,
    check_right,
    closed_observation,
    lifetime_window,
)


def _finite_non_negative_time(
    value: float | Decimal | int, name: str = "time", *, positive: bool = False
) -> float:
    """Return a finite non-negative (or positive) time as ``float``.

    The shared time guard of the lifetime types: it accepts ``int``, ``float``, every
    numpy real and ``Decimal``, and rejects everything else — ``bool`` included, because
    ``is_real`` never treats a truth value as a number.  The result is the ``float``
    conversion, so the stored field of every observation is a ``float``.

    "Positive" is enforced strictly: ``0`` (and a nonzero value that would underflow to
    ``0.0`` in ``float``) is refused when ``positive`` is set, so that "positive" survives
    the conversion.  A negative value or a non-finite one (``NaN``, ``±inf``, or a
    ``Decimal`` too large for ``float``) is refused in both modes.

    :param value: the given time; never mutated, only converted.
    :param name: the field name used in error messages ("time", "lower", "upper");
        messages never carry the data value.
    :param positive: when true, ``0`` and values rounding to ``0`` are refused too.
    :returns: ``value`` as a finite ``float``, non-negative (or positive).
    :raises TypeError: when ``value`` is not a numeric real (``bool``, ``str``, ``None``,
        complex, ...).
    :raises ValueError: when ``value`` is negative, non-finite, or — with ``positive`` —
        zero or too small to remain representable.

    Example::

        >>> from veridist.domain.lifetimes import _finite_non_negative_time
        >>> _finite_non_negative_time(3)
        3.0
        >>> _finite_non_negative_time(0)
        0.0
    """

    if not (is_real(value) or isinstance(value, Decimal)):
        raise TypeError(f"{name} must be a finite numeric value")
    sign = "positive" if positive else "non-negative"
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite and {sign}") from error
    if not isfinite(numeric) or numeric < 0.0 or (positive and numeric == 0.0 and value <= 0):
        raise ValueError(f"{name} must be finite and {sign}")
    if value > 0 and numeric == 0.0:
        raise ValueError(f"positive {name} must remain representable")
    return numeric


def _set_window(
    observation: (
        ExactLifetime | RightCensoredLifetime | LeftCensoredLifetime | IntervalCensoredLifetime
    ),
) -> tuple[float | None, float | None]:
    """Store the normal form of the window of ``observation`` and return it.

    Called from ``__post_init__``: :func:`~veridist.domain._truncation.lifetime_window`
    validates the two ends (``0 <= a < b`` with ``b > 0``; open infinities and a lower end
    of ``0`` become ``None``) and the result replaces the given ends in place through
    ``object.__setattr__``, because the classes are frozen with slots.  From then on equal
    windows compare equal, however they were written.

    :param observation: the observation being constructed; its ``truncation_lower`` and
        ``truncation_upper`` are overwritten with the normal form.
    :returns: the normalised ``(low, high)`` window, each end ``float`` or ``None``.
    :raises TypeError: when an end is neither ``None``, a non-bool real nor a ``Decimal``.
    :raises ValueError: when an end is not finite, ``low < 0``, ``high <= 0``, or the
        ends are not in ``low < high`` order.
    """

    low, high = lifetime_window(observation.truncation_lower, observation.truncation_upper)
    object.__setattr__(observation, "truncation_lower", low)
    object.__setattr__(observation, "truncation_upper", high)
    return low, high


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class ExactLifetime:
    """An event observed at ``time``: the exact form of a lifetime observation.

    ``time`` is the duration at which the event was observed, in the unit the data is
    measured in (the library never converts units; it only requires the value to be a
    finite non-negative number).  ``int``, ``float``, numpy reals and ``Decimal`` are
    accepted and stored as a ``float``; ``bool`` and every non-numeric kind is refused.
    The keyword-only ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give
    the window ``(a, b]`` the observation was drawn from — ``None`` means that side is
    not truncated (see :mod:`veridist.domain._truncation`).

    Validation (in ``__post_init__``): ``TypeError`` when ``time`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``time`` is negative or
    non-finite, when a window end is invalid (non-finite, ``a < 0``, ``b <= 0``,
    ``a >= b``), or when the point lies outside the closed window ``a <= time <= b``.
    An observation its own window excludes is refused, never clipped.

    Equality, hash and pickle follow the normalised fields: ``ExactLifetime(5)`` equals
    ``ExactLifetime(5.0)``, and a window-less observation keeps the pickle state, ``repr``
    and hash of the class before truncation existed
    (:func:`~veridist.domain._truncation.closed_observation`).  The censoring and
    truncation are assumed independent of the lifetime (coarsening at random; see
    :class:`~veridist.domain.coarsening.CoarseningAssumption`).

    Example::

        >>> from veridist.domain import ExactLifetime
        >>> ExactLifetime(5)
        ExactLifetime(time=5.0)
        >>> ExactLifetime(5).time
        5.0
        >>> ExactLifetime(True)
        Traceback (most recent call last):
            ...
        TypeError: time must be a finite numeric value
        >>> ExactLifetime(5, truncation_lower=6)
        Traceback (most recent call last):
            ...
        ValueError: truncation_lower must not be after the exact observation
    """

    time: float | Decimal | int
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``time`` and the window, then store the normalised forms in place."""

        object.__setattr__(self, "time", _finite_non_negative_time(self.time))
        low, high = _set_window(self)
        check_exact(float(self.time), low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class RightCensoredLifetime:
    """A right-censoring time: the unit was still event-free at ``time``.

    The observation stands for "the lifetime is greater than ``time``"; the censoring is
    assumed independent of the lifetime (coarsening at random; see
    :class:`~veridist.domain.coarsening.CoarseningAssumption`).  ``time`` is a finite
    non-negative duration in the data's own unit, stored as a ``float``: ``int``,
    ``float``, numpy reals and ``Decimal`` are accepted, ``bool`` and non-numerics are
    refused.  The keyword-only ``truncation_lower`` (``a``) and ``truncation_upper``
    (``b``) give the window ``(a, b]`` the unit was observed under (``None`` for an open
    side); the censoring point must satisfy ``a <= time < b`` — it may equal the lower
    end but must stay strictly below the upper end, or the interval it stands for,
    ``(time, b]``, would be empty (:func:`~veridist.domain._truncation.check_right`).

    Validation (in ``__post_init__``): ``TypeError`` when ``time`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``time`` is negative or
    non-finite, when a window end is invalid (non-finite, ``a < 0``, ``b <= 0``,
    ``a >= b``), or when ``time < a`` or ``time >= b``.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import RightCensoredLifetime
        >>> RightCensoredLifetime(8)
        RightCensoredLifetime(time=8.0)
        >>> RightCensoredLifetime(8, truncation_upper=8)
        Traceback (most recent call last):
            ...
        ValueError: truncation_upper must be after the censoring point
    """

    time: float | Decimal | int
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``time`` and the window, then store the normalised forms in place."""

        object.__setattr__(self, "time", _finite_non_negative_time(self.time))
        low, high = _set_window(self)
        check_right(float(self.time), low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class LeftCensoredLifetime:
    """A left-censoring time: the event happened at or before ``time``, which is positive.

    The observation stands for "the lifetime is at most ``time``" — a detection limit, or
    a unit found failed at its first inspection.  An event at or before time 0 has
    probability zero under every positive-support family, so ``time`` must be strictly
    positive (a positive value that would underflow to ``0.0`` in ``float`` is refused
    too, so "positive" survives the conversion).  ``time`` is stored as a ``float``;
    ``int``, ``float``, numpy reals and ``Decimal`` are accepted, ``bool`` and
    non-numerics are refused.

    The keyword-only ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give
    the window ``(a, b]`` the unit was observed under (``None`` for an open side); the
    censoring point must satisfy ``a < time <= b`` — it may equal the upper end but must
    stay strictly above the lower end, or the interval it stands for, ``(a, time]``,
    would be empty (:func:`~veridist.domain._truncation.check_left`).

    Validation (in ``__post_init__``): ``TypeError`` when ``time`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``time`` is zero,
    negative or non-finite, when a window end is invalid (non-finite, ``a < 0``,
    ``b <= 0``, ``a >= b``), or when ``time <= a`` or ``time > b``.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import LeftCensoredLifetime
        >>> LeftCensoredLifetime(3)
        LeftCensoredLifetime(time=3.0)
        >>> LeftCensoredLifetime(0)
        Traceback (most recent call last):
            ...
        ValueError: time must be finite and positive
    """

    time: float | Decimal | int
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate the positive ``time`` and the window, then store the normal forms."""

        object.__setattr__(self, "time", _finite_non_negative_time(self.time, positive=True))
        low, high = _set_window(self)
        check_left(float(self.time), low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class IntervalCensoredLifetime:
    """An interval-censored lifetime: the event happened in ``(lower, upper]``.

    The unit was found failed at ``upper`` and still alive at ``lower`` (a unit found
    failed between two inspections), so the observation stands for "the lifetime lies in
    ``(lower, upper]``".  Both bounds are finite durations in the data's own unit,
    stored as ``float``: ``lower`` must be non-negative and ``upper`` strictly positive
    (``0 <= lower < upper``); ``int``, ``float``, numpy reals and ``Decimal`` are
    accepted, ``bool`` and non-numerics are refused.  Equal bounds are refused — an
    exact observation contributes a density and an interval a probability, and the two
    are not on one scale, so use :class:`ExactLifetime` for an event observed at a time.
    An open bound is not an interval but a :class:`LeftCensoredLifetime` or a
    :class:`RightCensoredLifetime`.

    The keyword-only ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give
    the window ``(a, b]`` the unit was observed under (``None`` for an open side); the
    interval must lie in the closed window ``a <= lower < upper <= b``
    (:func:`~veridist.domain._truncation.check_interval`).

    Validation (in ``__post_init__``, in this order): ``TypeError`` when a bound or a
    window end is not a non-``bool`` real or ``Decimal``; ``ValueError`` when a bound is
    negative, non-finite or (for ``upper``) zero-or-below, when ``lower == upper``, when
    ``lower > upper``, or when the interval crosses a window end.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import IntervalCensoredLifetime
        >>> IntervalCensoredLifetime(1, 2)
        IntervalCensoredLifetime(lower=1.0, upper=2.0)
        >>> IntervalCensoredLifetime(2, 1)
        Traceback (most recent call last):
            ...
        ValueError: upper must be greater than lower
    """

    lower: float | Decimal | int
    upper: float | Decimal | int
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate both bounds and the window, then store the normalised forms."""

        lower = _finite_non_negative_time(self.lower, "lower")
        upper = _finite_non_negative_time(self.upper, "upper", positive=True)
        if lower == upper:
            raise ValueError(
                "lower and upper must differ: an interval with equal bounds is an exact "
                "observation, use ExactLifetime"
            )
        if not lower < upper:
            raise ValueError("upper must be greater than lower")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        low, high = _set_window(self)
        check_interval(lower, upper, low, high)


LifetimeObservation = ExactLifetime | RightCensoredLifetime
"""The observation kinds the fits take: exact and right-censored, without a window.

The union is the input contract of the fitting entry points for positive-support
families: a left- or interval-censored observation, or any observation carrying a
truncation window, is refused with the typed capability code of
:mod:`veridist.domain._combinations` until fitting for that data kind is available.
"""

AnyLifetimeObservation = (
    ExactLifetime | RightCensoredLifetime | LeftCensoredLifetime | IntervalCensoredLifetime
)
"""Every lifetime observation kind: what the log-likelihood entry points take.

The union covers all four kinds; the log-likelihood path supports every cell of the
combination matrix for these types (with no weights or integer frequency weights),
while fitting supports only :data:`LifetimeObservation` without a window.
"""


__all__ = [
    "AnyLifetimeObservation",
    "ExactLifetime",
    "IntervalCensoredLifetime",
    "LeftCensoredLifetime",
    "LifetimeObservation",
    "RightCensoredLifetime",
]
