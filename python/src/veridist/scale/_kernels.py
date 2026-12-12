"""Batch validation and per-element term kernels shared by the exact states.

Every transcendental term is computed with one formula for the whole batch:
``numpy.log`` for logarithms, never ``numpy.power`` (which special-cases some
exponents). A kernel returns a new contiguous float64 array and its result for an
element does not depend on the element's position in the batch. Squares are not a
kernel: they are summed exactly by :mod:`veridist.scale._squares`.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from veridist.scale._errors import ScaleStateError, ScaleStateErrorCode


def numpy_module() -> Any:
    """Load numpy on first use so that importing the package stays stdlib-only.

    :returns: the imported ``numpy`` module.
    :raises ImportError: when numpy is not installed (it is a hard dependency;
        the lazy import only keeps the package importable without it).

    Example::

        >>> from veridist.scale._kernels import numpy_module
        >>> numpy_module().__name__
        'numpy'
    """

    return import_module("numpy")


def float64_batch(values: object) -> Any:
    """Return ``values`` as a C-contiguous one-dimensional float64 array, unchanged.

    No value is inspected and nothing is converted: a wider or narrower dtype is
    never cast. The result is a new contiguous array (a view when ``values`` is
    already contiguous); the caller owns the batch from then on.

    :param values: the object to check — a plain ``numpy.ndarray``, never a masked
        array (its mask would be silently ignored).
    :returns: a C-contiguous one-dimensional float64 ``numpy.ndarray``.
    :raises TypeError: when ``values`` is not a plain ``numpy.ndarray`` (a masked
        array is refused) or its dtype is not ``float64``.
    :raises ValueError: when ``values`` is not one-dimensional.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import float64_batch
        >>> batch = float64_batch(np.array([1.0, 2.0]))
        >>> batch.dtype == np.float64 and batch.flags["C_CONTIGUOUS"]
        True
        >>> float64_batch(np.array([1.0, 2.0], dtype=np.float32))
        Traceback (most recent call last):
            ...
        TypeError: values must have dtype float64
    """

    np = numpy_module()
    if not isinstance(values, np.ndarray) or isinstance(values, np.ma.MaskedArray):
        raise TypeError("values must be a numpy.ndarray")
    if values.dtype != np.float64:
        raise TypeError("values must have dtype float64")
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    return np.ascontiguousarray(values)


def require_finite(values: Any) -> None:
    """Refuse NaN and both infinities with ``NON_FINITE_VALUE``.

    The state input gate: every exact state update (the one-pass families and the
    pilot states of the multi-pass families) requires finite values, so nothing
    transcendental is ever evaluated on a NaN or an infinity. ``values`` is a
    float64 array the caller has already checked (see :func:`float64_batch`).

    :param values: float64 array — the values to check; none is inspected twice.
    :returns: ``None`` when every element is finite.
    :raises ScaleStateError: with ``NON_FINITE_VALUE`` when any element is NaN or
        either infinity.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import require_finite
        >>> require_finite(np.array([1.0, 2.0])) is None
        True
        >>> require_finite(np.array([1.0, np.nan]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: NON_FINITE_VALUE
    """

    if not numpy_module().isfinite(values).all():
        raise ScaleStateError(ScaleStateErrorCode.NON_FINITE_VALUE)


def require_non_negative(values: Any) -> None:
    """Refuse a value below zero (``-0.0`` is zero) with ``VALUE_OUT_OF_SUPPORT``.

    The support gate of the families whose support is ``[0, inf)``: zero itself
    is admitted. The exponential state is the user; a non-negative time is
    required before its exact sums are formed. ``values`` is a float64 array the
    caller has already checked.

    :param values: float64 array — the values to check.
    :returns: ``None`` when every element is at least zero.
    :raises ScaleStateError: with ``VALUE_OUT_OF_SUPPORT`` when any element is
        below zero. The exponential fit propagates this refusal as it is; the
        ``INVALID_SUPPORT`` failure belongs to ``gamma``, ``lognormal`` and
        ``weibull_min``, whose states refuse with :func:`require_positive`.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import require_non_negative
        >>> require_non_negative(np.array([0.0, 1.5])) is None
        True
        >>> require_non_negative(np.array([-1.0]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: VALUE_OUT_OF_SUPPORT
    """

    if not (values >= 0.0).all():
        raise ScaleStateError(ScaleStateErrorCode.VALUE_OUT_OF_SUPPORT)


def require_positive(values: Any) -> None:
    """Refuse zero and negative values with ``VALUE_OUT_OF_SUPPORT``.

    The support gate of the families whose support is ``(0, inf)``: the gamma and
    lognormal states refuse a value that is not strictly positive before their
    logarithms and exact sums are formed. ``values`` is a float64 array the
    caller has already checked.

    :param values: float64 array — the values to check.
    :returns: ``None`` when every element is strictly positive.
    :raises ScaleStateError: with ``VALUE_OUT_OF_SUPPORT`` when any element is
        zero or below. A fit of ``gamma`` or ``lognormal`` turns this refusal
        into the ``INVALID_SUPPORT`` failure, reported with the row count,
        instead of propagating it.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import require_positive
        >>> require_positive(np.array([1e-300, 1.5])) is None
        True
        >>> require_positive(np.array([0.0]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: VALUE_OUT_OF_SUPPORT
    """

    if not (values > 0.0).all():
        raise ScaleStateError(ScaleStateErrorCode.VALUE_OUT_OF_SUPPORT)


def require_status_values(status: Any) -> None:
    """Refuse a status value outside ``{0, 1}`` with ``STATUS_VALUE_INVALID``.

    The censored-batch gate: a status of 0 is an independent right censoring and
    1 an exact event; left censoring (2), interval censoring (3) and any other
    value are refused at scale until their fits exist. ``status`` is a float64
    array the caller has already checked (see :func:`float64_batch` and
    :func:`require_finite`).

    :param status: float64 array — the status values to check.
    :returns: ``None`` when every element is 0 or 1.
    :raises ScaleStateError: with ``STATUS_VALUE_INVALID`` when any element is
        neither 0 nor 1.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import require_status_values
        >>> require_status_values(np.array([0.0, 1.0])) is None
        True
        >>> require_status_values(np.array([2.0]))
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: STATUS_VALUE_INVALID
    """

    if not ((status == 0.0) | (status == 1.0)).all():
        raise ScaleStateError(ScaleStateErrorCode.STATUS_VALUE_INVALID)


def logarithms(values: Any) -> Any:
    """Per-element ``numpy.log`` of finite strictly positive values (always finite).

    One formula serves the whole batch, so an element's result does not depend on
    its position in it. The caller has already checked that every value is finite
    and strictly positive (the support gates), so the logarithms are finite too.

    :param values: float64 array — the strictly positive values to take the
        logarithm of.
    :returns: a new float64 array of the same length, the logarithms elementwise.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._kernels import logarithms
        >>> logarithms(np.array([1.0, np.e])).tolist()
        [0.0, 1.0]
    """

    return numpy_module().log(values)
