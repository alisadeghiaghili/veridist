"""Shared acceptance rules for real-number arguments of the public entry points.

Python and numpy scalars are accepted alike: ``numbers.Real`` covers ``int``,
``float`` and every ``numpy.integer`` and ``numpy.floating`` type, and
``numbers.Integral`` covers ``int`` and every ``numpy.integer`` type.  ``bool`` and
``numpy.bool_`` are never numbers here, because a truth value passed where a
number is expected is almost always a mistake.  The checks use only the
standard library, so a program that never touches an array never imports numpy.
"""

from __future__ import annotations

from numbers import Integral, Real


def is_real(value: object) -> bool:
    """Return whether ``value`` is a real scalar: ``int``, ``float`` or a numpy real, not a bool.

    ``numbers.Real`` covers ``int``, ``float``, every ``numpy.integer`` and every
    ``numpy.floating`` type, so all of them are accepted alike.  ``bool`` and
    ``numpy.bool_`` are excluded — a truth value passed where a number is expected is
    almost always a mistake — and so is ``decimal.Decimal``, which is not registered as
    a ``numbers.Real``; the observation constructors accept ``Decimal`` separately, with
    an explicit ``isinstance`` check.

    :param value: any object; tested, never coerced.
    :returns: ``True`` exactly for non-bool real scalars (including numpy reals),
        ``False`` for ``bool``, ``numpy.bool_``, ``Decimal``, strings and everything else.
    :raises TypeError: never — the predicate answers for any object.

    Example::

        >>> from veridist.domain._numeric import is_real
        >>> is_real(3), is_real(2.5), is_real(-1)
        (True, True, True)
        >>> is_real(True), is_real("3"), is_real(None)
        (False, False, False)
    """

    return isinstance(value, Real) and not isinstance(value, bool)


def is_integer(value: object) -> bool:
    """Return whether ``value`` is an integer scalar (``int`` or ``numpy.integer``), not a bool.

    ``numbers.Integral`` covers ``int`` and every ``numpy.integer`` type.  A ``float`` or
    ``numpy.floating`` scalar is not an integer even when its value is whole
    (``is_integer(3.0)`` is ``False``): the predicate classifies the type, not the value.
    ``bool`` and ``numpy.bool_`` are excluded.

    :param value: any object; tested, never coerced.
    :returns: ``True`` exactly for non-bool integer scalars.
    :raises TypeError: never — the predicate answers for any object.

    Example::

        >>> from veridist.domain._numeric import is_integer
        >>> is_integer(3), is_integer(3.0), is_integer(True)
        (True, False, False)
    """

    return isinstance(value, Integral) and not isinstance(value, bool)


def is_float(value: object) -> bool:
    """Return whether ``value`` is a non-integer real scalar (``float`` or ``numpy.floating``).

    Used where an argument must be a real number and an integer is a mistake, as
    it was when only built-in floats were accepted.  The classification is by type:
    a whole-valued ``float`` still counts (``is_float(2.0)`` is ``True``), and an
    ``int`` never does.  ``bool``, ``numpy.bool_`` and ``Decimal`` are excluded.

    :param value: any object; tested, never coerced.
    :returns: ``True`` exactly for non-bool, non-integer real scalars.
    :raises TypeError: never — the predicate answers for any object.

    Example::

        >>> from veridist.domain._numeric import is_float
        >>> is_float(2.5), is_float(2.0), is_float(2), is_float(True)
        (True, True, False, False)
    """

    return is_real(value) and not is_integer(value)


__all__ = ["is_float", "is_integer", "is_real"]
