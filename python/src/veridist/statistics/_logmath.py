"""Small log-domain helpers shared by the log-probability kernels (numpy arrays in and out)."""

from __future__ import annotations

from importlib import import_module
from math import frexp, log
from typing import Any, Final

np: Any = import_module("numpy")

_LOG_TWO: Final = log(2.0)
#: ``|(x - scale) / scale|`` up to which ``log1p`` of that relative difference is used.
_NEAR_SCALE: Final = 0.5


def log1mexp(value: Any) -> Any:
    """``log(1 - exp(value))`` for ``value <= 0``, to 4e-16 relative on both branches.

    The log-domain complement ``log(1 - p)`` of a probability given as a logarithm:
    ``log1mexp(0) = -inf`` and ``log1mexp(-inf) = -0.0`` (zero), and a positive
    ``value`` gives NaN, which has no real logarithm.  It is ``log(-expm1(value))``
    for ``value > -log 2`` and ``log1p(-exp(value))`` below, so neither form loses
    digits near either end of the range.  Pinned against 50-digit ``mpmath`` at a
    relative error of at most ``4e-16`` on both branches
    (``tests/unit/test_log_probability_kernels.py``).

    :param value: numpy float64 array (or scalar) of logarithms; ``inf`` passes
        through as ``inf`` and NaN as NaN, positive values give NaN.
    :returns: numpy float64 array of ``log(1 - exp(value))`` with the input's shape.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._logmath import log1mexp
        >>> np.round(log1mexp(np.array([-0.5, -1.0])), 6).tolist()
        [-0.932752, -0.458675]
        >>> log1mexp(np.array([0.0, -np.inf])).tolist()
        [-inf, -0.0]
    """

    with np.errstate(all="ignore"):
        return np.where(value > -_LOG_TWO, np.log(-np.expm1(value)), np.log1p(-np.exp(value)))


def log_ratio(x: Any, scale: float) -> Any:
    """``log(x / scale)`` for ``x >= 0``, exact in both the near-scale and extreme ranges.

    ``-inf`` at zero and ``+inf`` at infinity, array in and out.  Near the scale
    (``scale / 2 <= x <= 2 scale``) it is ``log1p`` of the exactly subtracted
    relative difference — the subtraction is exact there by Sterbenz' lemma.
    Elsewhere the binary exponents are split off first (``frexp``), so no
    ``log(x) - log(scale)`` cancellation of two large logarithms is left and a
    subnormal ``x`` keeps its exact mantissa; ``x / scale`` is never formed there.
    The same split is what lets a density far below the smallest binary64 keep a
    finite logarithm.

    :param x: numpy float64 array (or scalar) of non-negative points; NaN passes
        through as NaN, and negative values are the caller's domain error.
    :param scale: positive reference value of the same units as ``x``.
    :returns: numpy float64 array of ``log(x / scale)`` with the input's shape.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._logmath import log_ratio
        >>> np.round(log_ratio(np.array([2.0, 1.0, 0.0]), 1.0), 6).tolist()
        [0.693147, 0.0, -inf]
    """

    with np.errstate(all="ignore"):
        delta = (x - scale) / scale
        x_mantissa, x_exponent = np.frexp(x)
        scale_mantissa, scale_exponent = frexp(scale)
        far = np.log(x_mantissa / scale_mantissa) + (x_exponent - scale_exponent) * _LOG_TWO
        return np.where(np.abs(delta) <= _NEAR_SCALE, np.log1p(delta), far)


__all__ = ["log1mexp", "log_ratio"]
