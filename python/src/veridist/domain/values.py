"""Typed real-valued observations for families on the whole real line.

The lifetime types in :mod:`veridist.domain.lifetimes` describe a non-negative
duration and belong to the positive-support families (exponential, Weibull,
lognormal, gamma).  The types here describe a finite real measurement and
belong to the families whose support is the whole real line (normal, right
Gumbel).  The two groups are deliberately not interchangeable: every fit
accepts exactly the types valid for its family and raises ``TypeError``
for the other.

There are four kinds, mirroring the lifetime ones: :class:`ExactValue`,
:class:`RightCensoredValue`, :class:`LeftCensoredValue` (the value is at most ``value``,
for example a detection limit) and :class:`IntervalCensoredValue` (the value is in
``(lower, upper]``; equal bounds are refused, use :class:`ExactValue`).  Each may carry a
truncation window through the keyword-only attributes ``truncation_lower`` and
``truncation_upper`` (``None`` for an open side); see :mod:`veridist.domain._truncation`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from numbers import Real

from veridist.domain._truncation import (
    check_exact,
    check_interval,
    check_left,
    check_right,
    closed_observation,
    value_window,
)


def _finite_real(value: object, name: str = "value") -> float:
    """Return a finite real number as ``float``: the shared value guard of the types here.

    Unlike the lifetime guard (:func:`~veridist.domain.lifetimes._finite_non_negative_time`)
    the real line has no sign restriction — negative values are fine — and only finiteness
    is enforced.  ``int``, ``float``, every numpy real and ``Decimal`` are accepted;
    ``bool`` is refused explicitly (a truth value where a measurement is expected is
    always a mistake), and so is every non-numeric kind.  A ``Decimal`` too large for
    ``float`` converts to an infinity, which the finiteness check then refuses.

    :param value: the given measurement; never mutated, only converted.
    :param name: the field name used in error messages ("value", "lower", "upper");
        messages never carry the data value.
    :returns: ``value`` as a finite ``float``.
    :raises TypeError: when ``value`` is ``bool`` or not a real (``str``, ``None``,
        complex, ...).
    :raises ValueError: when ``value`` is not finite (``NaN``, ``±inf``, or a ``Decimal``
        out of the ``float`` range).

    Example::

        >>> from veridist.domain.values import _finite_real
        >>> _finite_real(-2.5)
        -2.5
        >>> _finite_real(3)
        3.0
    """

    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        raise TypeError(f"{name} must be a finite real number")
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _set_window(
    observation: ExactValue | RightCensoredValue | LeftCensoredValue | IntervalCensoredValue,
) -> tuple[float | None, float | None]:
    """Store the normal form of the window of ``observation`` and return it.

    Called from ``__post_init__``: :func:`~veridist.domain._truncation.value_window`
    validates the two ends (``-inf`` and ``+inf`` become ``None``; the remaining ends are
    floats in ``a < b`` order) and the result replaces the given ends in place through
    ``object.__setattr__``, because the classes are frozen with slots.  On the real line a
    lower end of ``0`` stays ``0.0`` — the window ``(0, b]`` really does exclude ``0``.

    :param observation: the observation being constructed; its ``truncation_lower`` and
        ``truncation_upper`` are overwritten with the normal form.
    :returns: the normalised ``(low, high)`` window, each end ``float`` or ``None``.
    :raises TypeError: when an end is neither ``None``, a non-bool real nor a ``Decimal``.
    :raises ValueError: when an end is not finite (or is the infinity of the wrong side),
        or the ends are not in ``low < high`` order.
    """

    low, high = value_window(observation.truncation_lower, observation.truncation_upper)
    object.__setattr__(observation, "truncation_lower", low)
    object.__setattr__(observation, "truncation_upper", high)
    return low, high


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class ExactValue:
    """An exactly observed finite real value (the real-line analogue of an event time).

    ``value`` is the measured quantity, in the unit the data is measured in (the library
    never converts units).  It may be negative — the whole-real-line families have no
    sign restriction.  ``int``, ``float``, numpy reals and ``Decimal`` are accepted and
    stored as a ``float``; ``bool`` and non-numerics are refused.  The keyword-only
    ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give the window
    ``(a, b]`` the observation was drawn from — ``None`` means that side is not truncated
    (see :mod:`veridist.domain._truncation`); a lower end of ``0`` stays ``0.0`` here,
    unlike on the lifetime line.

    Validation (in ``__post_init__``): ``TypeError`` when ``value`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``value`` is not finite,
    when a window end is invalid (non-finite, ``a >= b``, or the infinity of the wrong
    side), or when the value lies outside the closed window ``a <= value <= b``.  An
    observation its own window excludes is refused, never clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import ExactValue
        >>> ExactValue(-2.5)
        ExactValue(value=-2.5)
        >>> ExactValue(3).value
        3.0
        >>> ExactValue(True)
        Traceback (most recent call last):
            ...
        TypeError: value must be a finite real number
    """

    value: float
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``value`` and the window, then store the normalised forms in place."""

        object.__setattr__(self, "value", _finite_real(self.value))
        low, high = _set_window(self)
        check_exact(self.value, low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class RightCensoredValue:
    """A right-censored finite real value: the true value is known to exceed ``value``.

    The measurement only tells us the value is above ``value`` (for example an
    instrument's detection ceiling), and the censoring is assumed independent of the
    measured quantity, as for
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime`.  ``value`` may be
    negative; ``int``, ``float``, numpy reals and ``Decimal`` are accepted and stored as
    a ``float``, while ``bool`` and non-numerics are refused.  The keyword-only
    ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give the window
    ``(a, b]`` the observation was drawn from (``None`` for an open side); the
    censoring point must satisfy ``a <= value < b`` — it may equal the lower end but
    must stay strictly below the upper end, or the interval it stands for,
    ``(value, b]``, would be empty (:func:`~veridist.domain._truncation.check_right`).

    Validation (in ``__post_init__``): ``TypeError`` when ``value`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``value`` is not finite,
    when a window end is invalid (non-finite, ``a >= b``, or the infinity of the wrong
    side), or when ``value < a`` or ``value >= b``.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import RightCensoredValue
        >>> RightCensoredValue(-1.5)
        RightCensoredValue(value=-1.5)
        >>> RightCensoredValue(5, truncation_upper=5)
        Traceback (most recent call last):
            ...
        ValueError: truncation_upper must be after the censoring point
    """

    value: float
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``value`` and the window, then store the normalised forms in place."""

        object.__setattr__(self, "value", _finite_real(self.value))
        low, high = _set_window(self)
        check_right(self.value, low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class LeftCensoredValue:
    """A left-censored finite real value: the true value is known to be at most ``value``.

    The measurement only tells us the value is at or below ``value`` (for example a
    detection limit), and the censoring is assumed independent of the measured quantity,
    as for :class:`~veridist.domain.lifetimes.LeftCensoredLifetime`.  ``value`` may be
    negative; ``int``, ``float``, numpy reals and ``Decimal`` are accepted and stored as
    a ``float``, while ``bool`` and non-numerics are refused.  The keyword-only
    ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give the window
    ``(a, b]`` the observation was drawn from (``None`` for an open side); the censoring
    point must satisfy ``a < value <= b`` — it may equal the upper end but must stay
    strictly above the lower end, or the interval it stands for, ``(a, value]``, would be
    empty (:func:`~veridist.domain._truncation.check_left`).

    Validation (in ``__post_init__``): ``TypeError`` when ``value`` or a window end is
    not a non-``bool`` real or ``Decimal``; ``ValueError`` when ``value`` is not finite,
    when a window end is invalid (non-finite, ``a >= b``, or the infinity of the wrong
    side), or when ``value <= a`` or ``value > b``.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import LeftCensoredValue
        >>> LeftCensoredValue(0.25)
        LeftCensoredValue(value=0.25)
        >>> LeftCensoredValue(5, truncation_lower=5)
        Traceback (most recent call last):
            ...
        ValueError: truncation_lower must be before the censoring point
    """

    value: float
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``value`` and the window, then store the normalised forms in place."""

        object.__setattr__(self, "value", _finite_real(self.value))
        low, high = _set_window(self)
        check_left(self.value, low, high)


@closed_observation
@dataclass(frozen=True, slots=True, repr=False)
class IntervalCensoredValue:
    """An interval-censored finite real value: the true value is in ``(lower, upper]``.

    The measurement localises the value between two bounds (for example a reading that
    falls between two calibration marks), and the censoring is assumed independent of the
    measured quantity.  Both bounds must be finite reals with ``lower < upper``; they may
    be negative, ``int``, ``float``, numpy reals and ``Decimal`` are accepted and stored
    as ``float``, and ``bool`` and non-numerics are refused.  Equal bounds are refused —
    an exact observation contributes a density and an interval a probability, and the two
    are not on one scale, so use :class:`ExactValue` for a value observed exactly.  An
    open bound is not an interval but a :class:`LeftCensoredValue` or a
    :class:`RightCensoredValue`.

    The keyword-only ``truncation_lower`` (``a``) and ``truncation_upper`` (``b``) give
    the window ``(a, b]`` the observation was drawn from (``None`` for an open side); the
    interval must lie in the closed window ``a <= lower < upper <= b``
    (:func:`~veridist.domain._truncation.check_interval`).

    Validation (in ``__post_init__``, in this order): ``TypeError`` when a bound or a
    window end is not a non-``bool`` real or ``Decimal``; ``ValueError`` when a bound is
    not finite, when ``lower == upper``, when ``lower > upper``, or when the interval
    crosses a window end.  Nothing is clipped.

    Equality, hash and pickle follow the normalised fields, and a window-less
    observation keeps the pickle state, ``repr`` and hash of the class before
    truncation existed (:func:`~veridist.domain._truncation.closed_observation`).

    Example::

        >>> from veridist.domain import IntervalCensoredValue
        >>> IntervalCensoredValue(-1.0, 0.5)
        IntervalCensoredValue(lower=-1.0, upper=0.5)
        >>> IntervalCensoredValue(2, 1)
        Traceback (most recent call last):
            ...
        ValueError: upper must be greater than lower
    """

    lower: float
    upper: float
    truncation_lower: float | Decimal | int | None = field(default=None, kw_only=True)
    truncation_upper: float | Decimal | int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate both bounds and the window, then store the normalised forms."""

        lower = _finite_real(self.lower, "lower")
        upper = _finite_real(self.upper, "upper")
        if lower == upper:
            raise ValueError(
                "lower and upper must differ: an interval with equal bounds is an exact "
                "observation, use ExactValue"
            )
        if not lower < upper:
            raise ValueError("upper must be greater than lower")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        low, high = _set_window(self)
        check_interval(lower, upper, low, high)


RealObservation = ExactValue | RightCensoredValue
"""The observation kinds the fits take: exact and right-censored, without a window.

The union is the input contract of the fitting entry points for the whole-real-line
families: a left- or interval-censored observation, or any observation carrying a
truncation window, is refused with the typed capability code of
:mod:`veridist.domain._combinations` until fitting for that data kind is available.
"""

AnyRealObservation = ExactValue | RightCensoredValue | LeftCensoredValue | IntervalCensoredValue
"""Every real-value observation kind: what the log-likelihood entry points take.

The union covers all four kinds; the log-likelihood path supports every cell of the
combination matrix for these types (with no weights or integer frequency weights),
while fitting supports only :data:`RealObservation` without a window.
"""


__all__ = [
    "AnyRealObservation",
    "ExactValue",
    "IntervalCensoredValue",
    "LeftCensoredValue",
    "RealObservation",
    "RightCensoredValue",
]
