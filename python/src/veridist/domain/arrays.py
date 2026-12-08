"""Build tuples of observations from parallel arrays.

``lifetimes_from_arrays(time, event)`` and ``values_from_arrays(value, event)``
turn two equal-length one-dimensional array-likes into the observation tuples the
fits take, validating the whole input vectorially first so that the error names the
first bad row instead of failing somewhere inside a Python loop.
``lifetimes_from_columns`` and ``values_from_columns`` are the multi-column form: an
explicit status column says what each row is (exact, right-, left- or interval-censored),
and optional columns give the upper bound of an interval and the truncation window of each
row.  numpy is imported only when one of them is called.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from veridist.domain.lifetimes import (
    AnyLifetimeObservation,
    ExactLifetime,
    IntervalCensoredLifetime,
    LeftCensoredLifetime,
    LifetimeObservation,
    RightCensoredLifetime,
)
from veridist.domain.values import (
    AnyRealObservation,
    ExactValue,
    IntervalCensoredValue,
    LeftCensoredValue,
    RealObservation,
    RightCensoredValue,
)

#: The status codes of the column constructors (those of ``survival::Surv``).
STATUS_RIGHT, STATUS_EXACT, STATUS_LEFT, STATUS_INTERVAL = 0, 1, 2, 3


def _numpy() -> Any:
    """Return the numpy module, importing it only when one of the constructors is called."""

    return import_module("numpy")


def _first(mask: Any) -> int:
    """Return the index of the first true entry of a boolean mask (``argmax``).

    Used to name the first bad row of a column in an error message; the caller only
    calls it when at least one row is bad, so the mask is never empty.
    """

    return int(mask.argmax())


def _numeric_column(data: object, name: str) -> Any:
    """Return ``data`` as a one-dimensional float64 array.

    Only integer and floating dtypes of at most 64 bits are accepted: a ``bool``
    column is not a numeric one, and a wider float cannot be checked to keep a
    positive value representable.  ``TypeError`` for the wrong kind of data,
    ``ValueError`` for a wrong shape.

    :param data: an array-like of real numbers (list, tuple, numpy array, ...);
        anything ``np.asarray`` accepts, then filtered by dtype and shape.
    :param name: the column name used in error messages ("time", "value", "upper",
        "truncation_lower", "truncation_upper").
    :returns: ``data`` as a one-dimensional ``float64`` numpy array.
    :raises TypeError: when the dtype kind is not integer, unsigned or float
        (``bool``, complex, object, string ...), or the item size exceeds 64 bits
        (``float128``).
    :raises ValueError: when the array is not one-dimensional.
    """

    np = _numpy()
    array = np.asarray(data)
    if array.dtype.kind not in "iuf" or array.dtype.itemsize > 8:
        raise TypeError(f"{name} must be an array of real numbers of at most 64 bits")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array.astype(np.float64)


def _event_column(data: object, length: int) -> Any:
    """Return ``data`` as a boolean array: booleans, or integers that are all 0 or 1.

    An empty column defaults to float64 and is read as all-``False`` (there is no value
    that could be misread); any other float kind is refused — a float event flag is
    always a mistake.

    :param data: an array-like of booleans or of integers 0 and 1.
    :param length: the number of rows the parallel value column has.
    :returns: the flags as a one-dimensional boolean numpy array of length ``length``.
    :raises TypeError: when the dtype is not boolean or integer.
    :raises ValueError: when an integer flag is neither 0 nor 1 (the message names the
        first bad row), when the array is not one-dimensional, or when its length differs
        from ``length``.
    """

    np = _numpy()
    array = np.asarray(data)
    if array.size == 0 and array.dtype.kind == "f":
        array = array.astype(bool)  # ``[]`` defaults to float64 but has no value to misread
    if array.dtype.kind == "b":
        flags = array
    elif array.dtype.kind in "iu":
        bad = (array != 0) & (array != 1)
        if bad.any():
            raise ValueError(f"event must be boolean or 0/1 (first bad row {_first(bad)})")
        flags = array.astype(bool)
    else:
        raise TypeError("event must be a boolean array or an integer array of 0 and 1")
    if flags.ndim != 1:
        raise ValueError("event must be one-dimensional")
    if len(flags) != length:
        raise ValueError("the columns must have the same length")
    return flags


def _checked(column: Any, *, name: str, non_negative: bool) -> Any:
    """Return ``column`` as a list after checking every row; the error names the first bad one.

    :param column: a one-dimensional float64 column from :func:`_numeric_column`.
    :param name: the column name used in the error message.
    :param non_negative: when true, negative rows are bad too (lifetimes); when false,
        any finite value passes (real-line values may be negative).
    :returns: the column as a plain Python list of floats.
    :raises ValueError: when a row is not finite, or — with ``non_negative`` — negative;
        the message names the first bad row.
    """

    np = _numpy()
    bad = ~np.isfinite(column)
    if non_negative:
        bad |= column < 0.0
    if bad.any():
        what = "finite and non-negative" if non_negative else "finite"
        raise ValueError(f"{name} must be {what} (first bad row {_first(bad)})")
    return column.tolist()


def lifetimes_from_arrays(time: object, event: object, /) -> tuple[LifetimeObservation, ...]:
    """Build the lifetime observations of two parallel columns.

    Row ``i`` is an :class:`~veridist.domain.lifetimes.ExactLifetime` when
    ``event[i]`` is true (the event was observed at ``time[i]``) and a
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime` when it is false
    (the unit was still event-free at ``time[i]``).  The whole input is validated
    vectorially first, so an error names the first bad row instead of failing inside a
    Python loop, and the result equals building the tuple row by row with the lifetime
    constructors.  No observation carries a truncation window; use
    :func:`lifetimes_from_columns` for left- or interval-censored rows or windows.

    :param time: a one-dimensional array-like of finite, non-negative real numbers
        (integers or floats of at most 64 bits; ``bool`` is refused).
    :param event: a boolean array-like, or an integer array-like whose values are all
        0 or 1, of the same length as ``time``; both columns may be empty.
    :returns: a tuple of :data:`~veridist.domain.lifetimes.LifetimeObservation`, one per
        row, in row order.
    :raises TypeError: when ``time`` is not real (``bool``, string, complex, wider than
        64 bits) or ``event`` is neither boolean nor integer.
    :raises ValueError: when a column is not one-dimensional, the lengths differ, a time
        is not finite or is negative, or an event flag is neither 0 nor 1 — each message
        names the first bad row where one exists.

    Example::

        >>> from veridist.domain import lifetimes_from_arrays
        >>> lifetimes_from_arrays([1.0, 2.0], [1, 0])
        (ExactLifetime(time=1.0), RightCensoredLifetime(time=2.0))
        >>> lifetimes_from_arrays([], [])
        ()
    """

    column = _numeric_column(time, "time")
    flags = _event_column(event, len(column))
    times = _checked(column, name="time", non_negative=True)
    return tuple(
        ExactLifetime(value) if observed else RightCensoredLifetime(value)
        for value, observed in zip(times, flags.tolist(), strict=True)
    )


def values_from_arrays(value: object, event: object, /) -> tuple[RealObservation, ...]:
    """Build the real-valued observations of two parallel columns.

    The real-line analogue of :func:`lifetimes_from_arrays`: row ``i`` is an
    :class:`~veridist.domain.values.ExactValue` when ``event[i]`` is true and a
    :class:`~veridist.domain.values.RightCensoredValue` when it is false.  Every
    value must be finite; it may be negative.  No observation carries a truncation
    window; use :func:`values_from_columns` for left- or interval-censored rows or
    windows.

    :param value: a one-dimensional array-like of finite real numbers (integers or
        floats of at most 64 bits; ``bool`` is refused); values may be negative.
    :param event: a boolean array-like, or an integer array-like whose values are all
        0 or 1, of the same length as ``value``; both columns may be empty.
    :returns: a tuple of :data:`~veridist.domain.values.RealObservation`, one per row,
        in row order.
    :raises TypeError: when ``value`` is not real or ``event`` is neither boolean nor
        integer.
    :raises ValueError: when a column is not one-dimensional, the lengths differ, or a
        value is not finite — each message names the first bad row where one exists.

    Example::

        >>> from veridist.domain import values_from_arrays
        >>> values_from_arrays([-1.0, 2.5], [True, False])
        (ExactValue(value=-1.0), RightCensoredValue(value=2.5))
    """

    column = _numeric_column(value, "value")
    flags = _event_column(event, len(column))
    values = _checked(column, name="value", non_negative=False)
    return tuple(
        ExactValue(item) if observed else RightCensoredValue(item)
        for item, observed in zip(values, flags.tolist(), strict=True)
    )


def _status_column(data: object, length: int) -> Any:
    """Return ``data`` as an int8 array of status codes: booleans, or integers 0, 1, 2 or 3.

    The status codes are those of ``survival::Surv``: ``0`` right-censored, ``1`` exact,
    ``2`` left-censored, ``3`` interval-censored (see :data:`STATUS_RIGHT` and friends).
    An empty column defaults to float64 and is read as no rows; any other float kind is
    refused — a float status is always a mistake.

    :param data: an array-like of booleans or of integers 0, 1, 2 or 3.
    :param length: the number of rows the parallel value column has.
    :returns: the status as a one-dimensional ``int8`` numpy array of length ``length``.
    :raises TypeError: when the dtype is not boolean or integer.
    :raises ValueError: when a status is outside 0..3 (the message names the first bad
        row), when the array is not one-dimensional, or when its length differs from
        ``length``.
    """

    np = _numpy()
    array = np.asarray(data)
    if array.size == 0 and array.dtype.kind == "f":
        array = array.astype(np.int8)  # ``[]`` defaults to float64 but has no value to misread
    if array.dtype.kind == "b":
        codes = array.astype(np.int8)
    elif array.dtype.kind in "iu":
        bad = (array < STATUS_RIGHT) | (array > STATUS_INTERVAL)
        if bad.any():
            raise ValueError(
                f"status must be boolean or 0, 1, 2 or 3 (first bad row {_first(bad)})"
            )
        codes = array.astype(np.int8)
    else:
        raise TypeError("status must be a boolean array or an integer array of 0, 1, 2 and 3")
    if codes.ndim != 1:
        raise ValueError("status must be one-dimensional")
    if len(codes) != length:
        raise ValueError("the columns must have the same length")
    return codes


def _optional_column(data: object, name: str, length: int) -> Any:
    """Return an optional numeric column as float64 (``None`` stays ``None``), length checked.

    :param data: ``None`` (the column was omitted) or an array-like; see
        :func:`_numeric_column` for what is accepted.
    :param name: the column name used in error messages.
    :param length: the number of rows the value column has.
    :returns: the column as a one-dimensional float64 array, or ``None``.
    :raises TypeError: when the data is the wrong kind (delegated to
        :func:`_numeric_column`).
    :raises ValueError: when the column is not one-dimensional or its length differs
        from ``length``.
    """

    if data is None:
        return None
    column = _numeric_column(data, name)
    if len(column) != length:
        raise ValueError("the columns must have the same length")
    return column


def _upper_column(upper: Any, codes: Any) -> Any:
    """Check ``upper``: finite on interval rows, NaN on every other row.

    The status column, and never a missing value, says what a row means: an interval row
    (status 3) must carry a finite upper bound, and every other row must carry ``NaN``,
    which is the only "no value here" this column may hold.

    :param upper: ``None`` (the column was omitted) or a one-dimensional float64 column.
    :param codes: the status codes from :func:`_status_column`, same length.
    :returns: the validated ``upper`` column, or ``None`` when omitted.
    :raises ValueError: when the column is omitted but an interval row exists (the
        message names the first such row), when an interval row's bound is not finite,
        or when a non-interval row's entry is not ``NaN`` — each naming the first bad
        row.
    """

    np = _numpy()
    interval = codes == STATUS_INTERVAL
    if upper is None:
        if interval.any():
            raise ValueError(
                f"upper is required for interval-censored rows (first bad row {_first(interval)})"
            )
        return upper
    bad = interval & ~np.isfinite(upper)
    if bad.any():
        raise ValueError(
            f"upper must be finite on interval-censored rows (first bad row {_first(bad)})"
        )
    bad = ~interval & ~np.isnan(upper)
    if bad.any():
        raise ValueError(
            "upper must be NaN on rows that are not interval-censored "
            f"(first bad row {_first(bad)})"
        )
    return upper


def _window_column(column: Any, name: str, *, lower_end: bool, lifetime: bool) -> Any:
    """Check a truncation column: finite or the open infinity of its side, never NaN.

    A window end is either a finite number or the open infinity of its side
    (``-inf`` for ``truncation_lower``, ``+inf`` for ``truncation_upper``), which means
    "not truncated" on that side.  ``NaN`` and the wrong infinity are refused; for a
    lifetime a finite lower end must be non-negative and a finite upper end positive.

    :param column: ``None`` (the column was omitted) or a one-dimensional float64 column.
    :param name: the column name used in error messages.
    :param lower_end: true for ``truncation_lower`` (open end ``-inf``), false for
        ``truncation_upper`` (open end ``+inf``).
    :param lifetime: true for the lifetime constructors, which add the sign rules.
    :returns: the validated column, or ``None`` when omitted.
    :raises ValueError: when a row is ``NaN`` or carries the wrong infinity, or — for a
        lifetime — a finite end of the wrong sign; each message names the first bad row.
    """

    np = _numpy()
    if column is None:
        return None
    open_end = -np.inf if lower_end else np.inf
    bad = np.isnan(column) | (np.isinf(column) & (column != open_end))
    if bad.any():
        infinity = "negative infinity" if lower_end else "positive infinity"
        raise ValueError(f"{name} must be finite or {infinity} (first bad row {_first(bad)})")
    if lifetime:
        bad = np.isfinite(column) & ((column < 0.0) if lower_end else (column <= 0.0))
        if bad.any():
            sign = "non-negative" if lower_end else "positive"
            raise ValueError(f"{name} must be {sign} (first bad row {_first(bad)})")
    return column


def _from_columns(
    value: object,
    status: object,
    upper: object,
    truncation_lower: object,
    truncation_upper: object,
    *,
    lifetime: bool,
) -> tuple[Any, ...]:
    """Build observation tuples from parallel columns; shared body of ``*_from_columns``.

    The columns are validated in a fixed order — value, status, upper bound, then the
    two window ends — before any row is constructed, so every column error names the
    first bad row.  Each row is then built with its observation constructor according to
    its status code; a ``ValueError`` from a constructor (a row its own truncation
    window excludes, for instance) is re-raised with ``(first bad row i)`` appended.

    :param value: the value column: the observation, censoring point or lower bound of
        every row, according to its status.
    :param status: the status column (codes 0..3, or booleans meaning right-censored or
        exact); see :func:`_status_column`.
    :param upper: the interval upper-bound column, or ``None`` when omitted.
    :param truncation_lower: the per-row window lower end, or ``None`` when omitted.
    :param truncation_upper: the per-row window upper end, or ``None`` when omitted.
    :param lifetime: true for the lifetime types (non-negative values, sign rules on the
        window ends), false for the real-line types.
    :returns: a tuple of observations, one per row, in row order.
    :raises TypeError: when a column has the wrong kind of data.
    :raises ValueError: for every bad row or shape problem the column validators and
        the observation constructors refuse; each message names the first bad row.
    """

    np = _numpy()
    column = _numeric_column(value, "value")
    codes = _status_column(status, len(column))
    ends = _upper_column(_optional_column(upper, "upper", len(column)), codes)
    lowest = _window_column(
        _optional_column(truncation_lower, "truncation_lower", len(column)),
        "truncation_lower",
        lower_end=True,
        lifetime=lifetime,
    )
    highest = _window_column(
        _optional_column(truncation_upper, "truncation_upper", len(column)),
        "truncation_upper",
        lower_end=False,
        lifetime=lifetime,
    )
    bad = ~np.isfinite(column)
    if lifetime:
        bad |= column < 0.0
    if bad.any():
        what = "finite and non-negative" if lifetime else "finite"
        raise ValueError(f"value must be {what} (first bad row {_first(bad)})")
    simple = (
        (RightCensoredLifetime, ExactLifetime, LeftCensoredLifetime)
        if lifetime
        else (RightCensoredValue, ExactValue, LeftCensoredValue)
    )
    interval = IntervalCensoredLifetime if lifetime else IntervalCensoredValue
    points = column.tolist()
    flags = codes.tolist()
    bounds = None if ends is None else ends.tolist()
    first = None if lowest is None else lowest.tolist()
    last = None if highest is None else highest.tolist()
    rows: list[Any] = []
    for index, point in enumerate(points):
        window = {
            "truncation_lower": None if first is None else first[index],
            "truncation_upper": None if last is None else last[index],
        }
        try:
            if flags[index] == STATUS_INTERVAL:
                assert bounds is not None
                rows.append(interval(point, bounds[index], **window))
            else:
                rows.append(simple[flags[index]](point, **window))
        except ValueError as error:
            raise ValueError(f"{error} (first bad row {index})") from None
    return tuple(rows)


def lifetimes_from_columns(
    value: object,
    status: object,
    /,
    *,
    upper: object = None,
    truncation_lower: object = None,
    truncation_upper: object = None,
) -> tuple[AnyLifetimeObservation, ...]:
    """Build the lifetime observations of parallel columns, one status per row.

    ``status`` is a boolean array or an integer array with the codes of ``survival::Surv``:
    ``1`` an :class:`~veridist.domain.lifetimes.ExactLifetime` (as ``event=1`` of
    :func:`lifetimes_from_arrays`), ``0`` a
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime`, ``2`` a
    :class:`~veridist.domain.lifetimes.LeftCensoredLifetime` and ``3`` an
    :class:`~veridist.domain.lifetimes.IntervalCensoredLifetime`; any other value is refused.
    Row ``i`` uses ``value[i]`` as the observation, the censoring point or the lower bound
    according to its status.

    ``upper`` is the upper bound of the interval rows: it must be finite and greater than
    ``value`` on every status-3 row and NaN on every other row (so that the status column, and
    never a missing value, says what a row means); it may be omitted when no row has status 3.
    ``truncation_lower`` and ``truncation_upper`` hold one number per row, finite or the open
    infinity (negative infinity for the lower end and positive infinity for the upper end),
    which means "not truncated" on that side; for a lifetime a lower end of ``0`` means the
    same.  Omitted, no row is truncated.  NaN and nulls are refused in every column.

    Every error names the first bad row.  The result equals building the tuple row by row with
    the observation constructors (``TypeError`` for the wrong kind of data, ``ValueError`` for
    a bad value, a wrong shape, columns of different length, or a row that its truncation window
    excludes); the columns may be empty.

    :param value: the value column: the observation time, the censoring point or the lower
        bound of every row, according to its status; finite and non-negative.
    :param status: the status column: booleans or integers 0, 1, 2 or 3 (the
        ``survival::Surv`` codes), one per row, same length as ``value``.
    :param upper: the interval upper bound of every row — finite and greater than the
        row's value on status-3 rows, ``NaN`` on every other row; may be omitted when no
        row has status 3.
    :param truncation_lower: one window lower end per row — finite, non-negative, or
        ``-inf`` ("not truncated"); may be omitted, in which case no row is truncated.
    :param truncation_upper: one window upper end per row — finite, positive, or
        ``+inf`` ("not truncated"); may be omitted.
    :returns: a tuple of :data:`~veridist.domain.lifetimes.AnyLifetimeObservation`, one
        per row, in row order.
    :raises TypeError: when a column is not real, or the status column is neither boolean
        nor integer.
    :raises ValueError: for a bad value, status, bound or window end, a wrong shape,
        columns of different length, or a row that its own truncation window excludes;
        every message names the first bad row.

    Example::

        >>> from veridist.domain import lifetimes_from_columns
        >>> lifetimes_from_columns([1.0, 2.0], [1, 0])
        (ExactLifetime(time=1.0), RightCensoredLifetime(time=2.0))
        >>> lifetimes_from_columns([4.0], [3], upper=[5.0])
        (IntervalCensoredLifetime(lower=4.0, upper=5.0),)
    """

    rows: tuple[AnyLifetimeObservation, ...] = _from_columns(
        value, status, upper, truncation_lower, truncation_upper, lifetime=True
    )
    return rows


def values_from_columns(
    value: object,
    status: object,
    /,
    *,
    upper: object = None,
    truncation_lower: object = None,
    truncation_upper: object = None,
) -> tuple[AnyRealObservation, ...]:
    """Build the real-valued observations of parallel columns, one status per row.

    The real-line analogue of :func:`lifetimes_from_columns`, with the types of
    :mod:`veridist.domain.values`: ``status`` 0, 1, 2 or 3 selects
    :class:`~veridist.domain.values.RightCensoredValue`,
    :class:`~veridist.domain.values.ExactValue`,
    :class:`~veridist.domain.values.LeftCensoredValue` or
    :class:`~veridist.domain.values.IntervalCensoredValue`; every value must be finite
    and may be negative, and the window ends carry no sign rule (a lower end may be
    negative).  The same column contracts, error messages and first-bad-row naming
    apply.

    :param value: the value column: the measurement, the censoring point or the lower
        bound of every row, according to its status; finite, may be negative.
    :param status: the status column: booleans or integers 0, 1, 2 or 3 (the
        ``survival::Surv`` codes), one per row, same length as ``value``.
    :param upper: the interval upper bound of every row — finite and greater than the
        row's value on status-3 rows, ``NaN`` on every other row; may be omitted when no
        row has status 3.
    :param truncation_lower: one window lower end per row — finite, or ``-inf`` ("not
        truncated"); may be omitted, in which case no row is truncated.
    :param truncation_upper: one window upper end per row — finite, or ``+inf`` ("not
        truncated"); may be omitted.
    :returns: a tuple of :data:`~veridist.domain.values.AnyRealObservation`, one per
        row, in row order.
    :raises TypeError: when a column is not real, or the status column is neither boolean
        nor integer.
    :raises ValueError: for a bad value, status, bound or window end, a wrong shape,
        columns of different length, or a row that its own truncation window excludes;
        every message names the first bad row.

    Example::

        >>> from veridist.domain import values_from_columns
        >>> values_from_columns([1.0, 2.0, 3.0], [0, 1, 2])
        (RightCensoredValue(value=1.0), ExactValue(value=2.0), LeftCensoredValue(value=3.0))
        >>> values_from_columns([5.0], [1], truncation_lower=[-2.0], truncation_upper=[9.0])
        (ExactValue(value=5.0, truncation_lower=-2.0, truncation_upper=9.0),)
    """

    rows: tuple[AnyRealObservation, ...] = _from_columns(
        value, status, upper, truncation_lower, truncation_upper, lifetime=False
    )
    return rows


__all__ = [
    "lifetimes_from_arrays",
    "lifetimes_from_columns",
    "values_from_arrays",
    "values_from_columns",
]
