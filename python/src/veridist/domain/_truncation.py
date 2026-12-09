"""Truncation windows of observations: their normal form, their consistency and shared semantics.

A truncation window ``(a, b]`` says that an observation was drawn from the distribution
conditioned on the value lying in it.  Every observation type carries the window as two
optional keyword-only attributes, ``truncation_lower`` (``a``) and ``truncation_upper``
(``b``); ``None`` means "not truncated on that side".  A window is stored in one normal form so
that equal windows compare equal: negative infinity as a lower end and positive infinity as an
upper end are ``None``, and for a lifetime a lower end of ``0`` is ``None`` as well (a lifetime
cannot be below ``0``).

The consistency rules refuse, and never clip, an observation that its own window excludes: an
exact value needs ``a <= x <= b``, an interval ``a <= lower < upper <= b``, a right-censoring
point ``a <= c < b`` (it then stands for ``(c, b]``) and a left-censoring point ``a < u <= b``
(it stands for ``(a, u]``).  Messages name the attribute and never carry a data value.

Observations without a window keep the equality, hash, ``repr`` and pickle of the types before
truncation existed: :func:`closed_observation` gives them their own state, ``repr`` and hash.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from decimal import Decimal
from math import inf, isnan
from typing import Any, TypeVar

from veridist.domain._numeric import is_real

_TRUNCATION_FIELDS = ("truncation_lower", "truncation_upper")
_Class = TypeVar("_Class", bound=type)


def _end(value: object, name: str, *, open_end: float) -> float | None:
    """One end of a window as a ``float``, or ``None`` for ``None`` and for the open infinity.

    Normalises one end of a truncation window.  ``None`` stays ``None`` ("not truncated
    on that side"); the open infinity of that side (``open_end``) also becomes ``None``,
    so that ``-inf`` and ``+inf`` written explicitly and the omitted end are one and the
    same normal form.  Any other end must be a finite, representable real: ``int``,
    ``float``, a numpy real or a ``Decimal``.

    :param value: the given end; ``None``, a real scalar or a ``Decimal``.
    :param name: the attribute name used in error messages ("truncation_lower" or
        "truncation_upper"); messages never carry the data value.
    :param open_end: the open infinity of this side: ``-inf`` for a lower end, ``+inf``
        for an upper end.  A value equal to it means "not truncated" (``None``).
    :returns: the end as ``float``, or ``None`` for an open side.
    :raises TypeError: when ``value`` is neither ``None``, a non-bool real scalar, nor a
        ``Decimal`` (a ``bool`` or a string is a wrong kind, not a bad value).
    :raises ValueError: when ``value`` is not finite (``NaN``, or the wrong infinity —
        e.g. ``+inf`` as a lower end, or ``-inf`` as an upper end), or when a nonzero
        value would round to ``0.0`` in ``float`` and lose its nonzero-ness.
    """

    if value is None:
        return None
    if not (is_real(value) or isinstance(value, Decimal)):
        raise TypeError(f"{name} must be a finite real number or None")
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except OverflowError as error:
        raise ValueError(f"{name} must be finite or None") from error
    if numeric == open_end:
        return None
    if isnan(numeric) or numeric in (inf, -inf):
        raise ValueError(f"{name} must be finite or None")
    if value != 0 and numeric == 0.0:
        raise ValueError(f"nonzero {name} must remain representable")
    return numeric


def value_window(lower: object, upper: object) -> tuple[float | None, float | None]:
    """The normal form of a window for a real-line observation, or the refusal.

    Normal form: ``-inf`` as the lower end and ``+inf`` as the upper end become ``None``
    (an open side), and the remaining ends are floats that must satisfy ``a < b``.  The
    real line has no zero point, so unlike :func:`lifetime_window` a lower end of ``0``
    stays ``0.0`` — a window of ``(0, b]`` really does exclude ``0``.

    :param lower: the lower end ``a``; ``None``, a real scalar or a ``Decimal``.
    :param upper: the upper end ``b``; the same kinds.
    :returns: ``(low, high)`` as ``(float | None, float | None)`` in normal form.
    :raises TypeError: when an end is neither ``None``, a non-bool real scalar nor a
        ``Decimal``.
    :raises ValueError: when an end is not finite (``NaN``, or the infinity of the wrong
        side), when a nonzero end would round to ``0.0``, or when both ends are present
        and ``low >= high``.

    Example::

        >>> from math import inf
        >>> from veridist.domain._truncation import value_window
        >>> value_window(-inf, inf)
        (None, None)
        >>> value_window(0, 10)
        (0.0, 10.0)
    """

    low = _end(lower, "truncation_lower", open_end=-inf)
    high = _end(upper, "truncation_upper", open_end=inf)
    _ordered(low, high)
    return low, high


def lifetime_window(lower: object, upper: object) -> tuple[float | None, float | None]:
    """The normal form of a window for a lifetime: ``0 <= a < b`` with ``b > 0``.

    As for :func:`value_window`, the open infinities become ``None``; in addition a
    lifetime cannot be below ``0``, so a negative lower end is refused and a lower end of
    ``0`` normalises to ``None`` (the window then starts at the support's own edge).  An
    upper end of ``0`` or below is refused: a lifetime window must have positive length.

    :param lower: the lower end ``a``; ``None``, a real scalar or a ``Decimal``.
    :param upper: the upper end ``b``; the same kinds.
    :returns: ``(low, high)`` as ``(float | None, float | None)`` in normal form, with
        ``low`` ``None`` for ``None``, ``-inf`` or ``0``.
    :raises TypeError: when an end is neither ``None``, a non-bool real scalar nor a
        ``Decimal``.
    :raises ValueError: when an end is not finite, when ``low < 0``, when ``high <= 0``,
        or when both ends are present and ``low >= high``.

    Example::

        >>> from veridist.domain._truncation import lifetime_window
        >>> lifetime_window(0, 10)
        (None, 10.0)
        >>> lifetime_window(2, 10)
        (2.0, 10.0)
    """

    low = _end(lower, "truncation_lower", open_end=-inf)
    high = _end(upper, "truncation_upper", open_end=inf)
    if low is not None and low < 0.0:
        raise ValueError("truncation_lower must be non-negative")
    if high is not None and high <= 0.0:
        raise ValueError("truncation_upper must be positive")
    _ordered(low, high)
    return (None if low == 0.0 else low), high


def _ordered(low: float | None, high: float | None) -> None:
    """Refuse a window whose ends are present but not in ``low < high`` order."""

    if low is not None and high is not None and not low < high:
        raise ValueError("truncation_lower must be less than truncation_upper")


def check_exact(point: float, low: float | None, high: float | None) -> None:
    """An exact observation must lie in the closed window.

    The contract is ``a <= x <= b``: an exact observation contributes a density and the
    window conditions the distribution on the value lying in it, so the point may touch
    either end but never cross one.  The observation is refused, never clipped.

    :param point: the exact value or time, as a ``float``.
    :param low: the normalised lower end ``a``, or ``None`` for an open side.
    :param high: the normalised upper end ``b``, or ``None`` for an open side.
    :returns: ``None`` when the point lies in the window.
    :raises ValueError: when ``low is not None and point < low``, or when
        ``high is not None and point > high``.  Messages name the attribute, never the
        data value.

    Example::

        >>> from veridist.domain._truncation import check_exact
        >>> check_exact(5.0, 1.0, 10.0)
        >>> check_exact(5.0, 6.0, 10.0)
        Traceback (most recent call last):
            ...
        ValueError: truncation_lower must not be after the exact observation
    """

    if low is not None and point < low:
        raise ValueError("truncation_lower must not be after the exact observation")
    if high is not None and point > high:
        raise ValueError("truncation_upper must not be before the exact observation")


def check_right(point: float, low: float | None, high: float | None) -> None:
    """A right-censoring point needs ``a <= c < b``.

    The point ``c`` stands for the interval ``(c, b]`` — the unit was event-free at ``c``
    — so ``c`` may equal the lower end but must stay strictly below the upper end, or the
    interval it stands for would be empty.

    :param point: the censoring point, as a ``float``.
    :param low: the normalised lower end ``a``, or ``None`` for an open side.
    :param high: the normalised upper end ``b``, or ``None`` for an open side.
    :returns: ``None`` when the point satisfies ``a <= c < b``.
    :raises ValueError: when ``low is not None and point < low``, or when
        ``high is not None and point >= high``.

    Example::

        >>> from veridist.domain._truncation import check_right
        >>> check_right(5.0, None, 10.0)
        >>> check_right(5.0, None, 5.0)
        Traceback (most recent call last):
            ...
        ValueError: truncation_upper must be after the censoring point
    """

    if low is not None and point < low:
        raise ValueError("truncation_lower must not be after the censoring point")
    if high is not None and point >= high:
        raise ValueError("truncation_upper must be after the censoring point")


def check_left(point: float, low: float | None, high: float | None) -> None:
    """A left-censoring point needs ``a < u <= b``.

    The point ``u`` stands for the interval ``(a, u]`` — the event had happened by ``u`` —
    so ``u`` may equal the upper end but must stay strictly above the lower end, or the
    interval it stands for would be empty.

    :param point: the censoring point, as a ``float``.
    :param low: the normalised lower end ``a``, or ``None`` for an open side.
    :param high: the normalised upper end ``b``, or ``None`` for an open side.
    :returns: ``None`` when the point satisfies ``a < u <= b``.
    :raises ValueError: when ``low is not None and point <= low``, or when
        ``high is not None and point > high``.

    Example::

        >>> from veridist.domain._truncation import check_left
        >>> check_left(5.0, 1.0, None)
        >>> check_left(5.0, 5.0, None)
        Traceback (most recent call last):
            ...
        ValueError: truncation_lower must be before the censoring point
    """

    if low is not None and point <= low:
        raise ValueError("truncation_lower must be before the censoring point")
    if high is not None and point > high:
        raise ValueError("truncation_upper must not be before the censoring point")


def check_interval(lower: float, upper: float, low: float | None, high: float | None) -> None:
    """An interval needs ``a <= lower < upper <= b``.

    The observed interval ``(lower, upper]`` may touch either end of the truncation
    window but never cross one; ``lower < upper`` itself is checked by the caller before
    this runs.

    :param lower: the observed interval's lower bound, as a ``float``.
    :param upper: the observed interval's upper bound, as a ``float``.
    :param low: the normalised lower end ``a``, or ``None`` for an open side.
    :param high: the normalised upper end ``b``, or ``None`` for an open side.
    :returns: ``None`` when the interval lies in the window.
    :raises ValueError: when ``low is not None and lower < low``, or when
        ``high is not None and upper > high``.

    Example::

        >>> from veridist.domain._truncation import check_interval
        >>> check_interval(1.0, 2.0, 0.0, 10.0)
        >>> check_interval(1.0, 20.0, 0.0, 10.0)
        Traceback (most recent call last):
            ...
        ValueError: truncation_upper must not be before the upper bound
    """

    if low is not None and lower < low:
        raise ValueError("truncation_lower must not be after the lower bound")
    if high is not None and upper > high:
        raise ValueError("truncation_upper must not be before the upper bound")


def _state(self: Any) -> list[object]:
    """The pickle state of an observation: its field values, without an all-``None`` window.

    The truncation attributes are the last two fields, so when both are ``None`` they are
    dropped: the state of a window-less observation is exactly the field list of the class
    before truncation existed, and an old pickle loads into the new class.

    :param self: an observation instance (bound through ``closed_observation``).
    :returns: a list of the field values, truncated to the non-window fields when both
        window ends are ``None``.
    """

    values = [getattr(self, member.name) for member in fields(self)]
    if values[-1] is None and values[-2] is None:
        del values[-2:]
    return values


def _set_state(self: Any, state: object) -> None:
    """Restore an observation from its pickle state, padding a missing window with ``None``.

    The inverse of :func:`_state`: a state that omits the trailing window fields (an old
    pickle, or a window-less observation) is padded with ``None`` ends, then every field is
    assigned through ``object.__setattr__`` because the classes are frozen with slots.
    The stored values are taken as given — ``__post_init__`` validation does not run
    again, which is what makes an old pickle load unchanged.

    :param self: an observation instance (bound through ``closed_observation``).
    :param state: the field values from :func:`_state`, window fields optional.
    :returns: ``None``; sets the fields in place.
    """

    members = fields(self)
    given = list(state)  # type: ignore[call-overload]
    padded = given + [None] * (len(members) - len(given))
    for member, value in zip(members, padded, strict=True):
        object.__setattr__(self, member.name, value)


def _repr(self: Any) -> str:
    """The ``repr`` of an observation: every field except ``None`` truncation ends.

    A window-less observation prints exactly as the class before truncation existed
    (``ExactLifetime(time=5.0)``); with a window the non-``None`` ends are listed as well
    (``ExactLifetime(time=5.0, truncation_upper=10.0)``).  The text evaluates back to an
    equal observation.

    :param self: an observation instance (bound through ``closed_observation``).
    :returns: ``ClassName(field=value, ...)`` with ``repr``-ed values.
    """

    shown = [
        f"{member.name}={getattr(self, member.name)!r}"
        for member in fields(self)
        if member.name not in _TRUNCATION_FIELDS or getattr(self, member.name) is not None
    ]
    return f"{type(self).__qualname__}({', '.join(shown)})"


def _hash(self: Any) -> int:
    """The hash of an observation: the hash of its normalised pickle state.

    Equal observations hash equal: the state drops an all-``None`` window, so a window-less
    observation and one whose window normalises away (a lifetime lower end of ``0`` or an
    open infinity) share the same hash.

    :param self: an observation instance (bound through ``closed_observation``).
    :returns: ``hash`` of the tuple from :func:`_state`.
    """

    return hash(tuple(_state(self)))


def closed_observation(cls: _Class) -> _Class:
    """Give a frozen slotted observation class the state, ``repr`` and hash of its untruncated form.

    The class decorator installs :func:`_state`, :func:`_set_state`, :func:`_repr` and
    :func:`_hash` as ``__getstate__``, ``__setstate__``, ``__repr__`` and ``__hash__``.
    The truncation attributes must be the last two fields.  Without a window the pickled
    state, the ``repr`` and the hash are exactly those of the class without them (an old
    pickle loads into the new class); with a window they list the window as well.  The
    dataclass-generated ``__eq__`` compares the normalised fields, so observations with
    equal normalised windows compare and hash equal.

    :param cls: a frozen, slotted dataclass whose last two fields are the truncation ends.
    :returns: the same class, with the four methods installed.

    Example::

        >>> from veridist.domain import ExactLifetime
        >>> ExactLifetime(5, truncation_upper=float("inf")) == ExactLifetime(5)
        True
        >>> hash(ExactLifetime(5, truncation_upper=float("inf"))) == hash(ExactLifetime(5))
        True
    """

    setters: dict[str, Callable[..., Any]] = {
        "__getstate__": _state,
        "__setstate__": _set_state,
        "__repr__": _repr,
        "__hash__": _hash,
    }
    for name, function in setters.items():
        setattr(cls, name, function)
    return cls


__all__ = [
    "check_exact",
    "check_interval",
    "check_left",
    "check_right",
    "closed_observation",
    "lifetime_window",
    "value_window",
]
