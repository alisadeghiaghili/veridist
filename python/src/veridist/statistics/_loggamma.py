"""Vectorised log-domain regularised incomplete gamma ratios.

``log_regularized_gamma(shape, y, log_y)`` returns ``(log P(shape, y), log Q(shape, y))`` for
one scalar shape and an array of arguments.  The upper ratio ``Q`` is never formed as a
probability and then logged: the prefactor ``exp(-y) y**shape / Gamma(shape)`` is carried as a
logarithm, so a ratio far below the smallest binary64 keeps a finite logarithm.

* ``y < shape + 1``: the power series ``sum y**n / (shape (shape + 1) ... (shape + n))``.  Its
  prefactor is the saddle-point (deviance) form for ``shape >= 8``, where the direct form
  cancels, and ``shape * log(y) - y - lgamma(shape)`` below.  Below shape ``0.01`` the upper
  ratio comes from the small-shape expansion, where ``1 - P`` would cancel.
* ``y >= shape + 1``: the modified Lentz continued fraction for ``Q``.

Every element is iterated on its own and a converged element leaves the working set (lane
compaction), so the result for an element never depends on its neighbours or on its position.
Every loop is bounded by ``GAMMA_MAX_ITERATIONS``; an element that has not converged by then
raises a typed :class:`LogProbabilityError` naming the shape region, never a NaN, and a shape
above ``GAMMA_MAX_SHAPE``, where the series needs more than the bound, is refused before any
work.
"""

from __future__ import annotations

from importlib import import_module
from math import lgamma, log, pi
from typing import Any, Final

from veridist.statistics._logerrors import LogProbabilityError, LogProbabilityErrorCode
from veridist.statistics._logmath import log1mexp
from veridist.statistics.distributions import (
    _SMALL_SHAPE,
    _SMALL_SHAPE_TERMS,
    _lgamma_one_plus_small,
)
from veridist.statistics.log_density import _stirling_error

np: Any = import_module("numpy")

#: Iteration bound of the power series and of the continued fraction (fixed by measurement:
#: the series needs about ``8.4 * sqrt(shape)`` iterations at its worst argument).
GAMMA_MAX_ITERATIONS: Final = 512
#: Shapes above this are refused.  The series needs 509 of its 512 iterations at its worst
#: argument (just below ``shape + 1``) for shape 3900 and 516 for shape 4000.
GAMMA_MAX_SHAPE: Final = 3900.0
#: Shapes from here on use the saddle-point form of the prefactor.
SADDLE_POINT_SHAPE: Final = 8.0
#: Shapes below this use the small-shape expansion for the upper ratio.
SMALL_SHAPE: Final = _SMALL_SHAPE
#: ``|ratio - 1|`` up to which ``log1p(delta) - delta`` is summed as a series.
_NEAR_ONE: Final = 0.03
#: Terms of that series (``delta**n / n`` for ``n = 2 .. _NEAR_ONE_LAST``).
_NEAR_ONE_LAST: Final = 15
#: Relative convergence tolerance and smallest magnitude of the Lentz recurrence.
_EPSILON: Final = 2e-16
_FPMIN: Final = 1e-300
#: From this argument on the continued fraction is ``1 / y`` to binary64 precision (its first
#: correction is ``(1 - shape) / y``), and its reciprocals would be subnormal near ``1e308``.
_HUGE_ARGUMENT: Final = 1e100
_REGION_BOUNDS: Final = (SMALL_SHAPE, SADDLE_POINT_SHAPE, 1000.0, GAMMA_MAX_SHAPE)


def shape_region(shape: float) -> str:
    """Name the range of shapes that ``shape`` lies in (the region a refusal reports).

    The five regions are the branch boundaries of the kernel: below ``SMALL_SHAPE``
    the small-shape expansion takes over, from ``SADDLE_POINT_SHAPE`` the
    saddle-point prefactor, up to ``GAMMA_MAX_SHAPE``; the names are closed and
    locale-neutral, and a refusal message embeds one of them.

    :param shape: the gamma shape argument (any positive float).
    :returns: str — a region name such as ``"shape above 3900"``.

    Example::

        >>> from veridist.statistics._loggamma import shape_region
        >>> shape_region(0.005)
        'shape below 0.01'
        >>> shape_region(4000.0)
        'shape above 3900'
    """

    low, saddle, large, limit = _REGION_BOUNDS
    if shape < low:
        return f"shape below {low:g}"
    if shape < saddle:
        return f"shape {low:g} to {saddle:g}"
    if shape < large:
        return f"shape {saddle:g} to {large:g}"
    if shape <= limit:
        return f"shape {large:g} to {limit:g}"
    return f"shape above {limit:g}"


def _nonconvergence(shape: float) -> LogProbabilityError:
    """The typed non-convergence refusal for ``shape``, naming its region."""
    return LogProbabilityError(LogProbabilityErrorCode.GAMMA_NONCONVERGENCE, shape_region(shape))


def _log1pmx(delta: Any, log_ratio: Any) -> Any:
    """``log1p(delta) - delta`` for ``delta = ratio - 1``, where ``log_ratio = log(ratio)``.

    Near zero a power series (no cancellation); for ``delta <= -0.5`` the form
    ``log(ratio) - ratio + 1`` from the logarithm itself, because ``delta`` rounded to
    binary64 holds no information about a ratio near zero; ``log1p`` between.  This is
    what keeps the gamma deviance exact down to ratios of ``1e-300``.

    :param delta: float64 array of ``ratio - 1``.
    :param log_ratio: float64 array of ``log(ratio)`` for the same elements.
    :returns: float64 array of ``log1p(delta) - delta``, element-wise.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._loggamma import _log1pmx
        >>> delta = np.array([0.0, -0.5])
        >>> log_ratio = np.array([-np.inf, np.log(0.5)])
        >>> np.round(_log1pmx(delta, log_ratio), 6).tolist()
        [0.0, -0.193147]
    """

    result = np.empty_like(delta)
    near = np.abs(delta) <= _NEAR_ONE
    if near.any():
        base = delta[near]
        power = base * base
        total = np.zeros_like(base)
        for index in range(2, _NEAR_ONE_LAST + 1):
            term = power / index
            total += -term if index % 2 == 0 else term
            power = power * base
        result[near] = total
    far = ~near
    if far.any():
        outer = delta[far]
        with np.errstate(all="ignore"):
            result[far] = np.where(outer > -0.5, np.log1p(outer) - outer, log_ratio[far] - outer)
    return result


def log_prefactor(shape: float, y: Any, log_y: Any) -> Any:
    """``-y + shape * log(y) - lgamma(shape)``; the saddle-point form for ``shape >= 8``.

    The logarithm of the gamma density prefactor ``exp(-y) y**shape / Gamma(shape)``
    at ``y``, carried as a logarithm so a ratio far below the smallest binary64 keeps
    a finite value.  For ``shape < SADDLE_POINT_SHAPE`` (8) the direct form; from
    shape 8 the deviance form ``shape * log1p(delta) - delta``-style saddle expansion
    around ``y = shape``, which cancels no larger term.  The design-record bound for
    the kernels built on it is a scaled error of at most ``1e-12`` against 50-digit
    ``mpmath`` (``tests/reference/test_log_probability_reference.py``).

    :param shape: float — the gamma shape (any positive value; the form switches at 8).
    :param y: float64 array — the argument ``y > 0`` (may itself have underflowed).
    :param log_y: float64 array — the logarithm of the mathematical ``y``, which is
        finite even where ``y`` has underflowed to zero.
    :returns: float64 array — ``log`` of the prefactor, element-wise.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._loggamma import log_prefactor
        >>> np.round(log_prefactor(1.0, np.array([1.0]), np.array([0.0])), 6).tolist()
        [-1.0]
        >>> np.round(log_prefactor(10.0, np.array([10.0]), np.log(np.array([10.0]))), 6).tolist()
        [0.224023]
    """

    if shape < SADDLE_POINT_SHAPE:
        return shape * log_y - y - lgamma(shape)
    log_shape = log(shape)
    ratio = y / shape
    deviance = _log1pmx(ratio - 1.0, log_y - log_shape)
    return shape * deviance + (0.5 * log(shape / (2.0 * pi)) - _stirling_error(shape))


def _series_sum(shape: float, y: Any, max_iterations: int) -> tuple[Any, int]:
    """``sum_{n>=0} y**n / (shape (shape + 1) ... (shape + n))`` per element, and the count.

    The power-series half of the regularised lower ratio ``P(shape, y)`` for
    ``y < shape + 1``.  Converged elements leave the working set (lane compaction),
    so one element never depends on another.

    :param shape: the gamma shape (``0 < shape <= GAMMA_MAX_SHAPE``).
    :param y: one-dimensional float64 array of arguments.
    :param max_iterations: the iteration bound (``GAMMA_MAX_ITERATIONS``).
    :returns: the pair ``(sum, iterations)`` — the per-element series sums and the
        iteration count of the last active round.
    :raises LogProbabilityError: ``GAMMA_NONCONVERGENCE`` when an element has not
        converged in ``max_iterations`` iterations.
    """

    count = y.shape[0]
    result = np.empty(count)
    if count == 0:
        return result, 0
    index = np.arange(count)
    active = y
    term = np.full(count, 1.0 / shape)
    total = term.copy()
    for iteration in range(1, max_iterations + 1):
        term = term * (active / (shape + iteration))
        total = total + term
        done = term <= total * _EPSILON
        if done.any():
            result[index[done]] = total[done]
            keep = ~done
            index, active, term, total = index[keep], active[keep], term[keep], total[keep]
            if index.size == 0:
                return result, iteration
    raise _nonconvergence(shape)


def _fraction_value(shape: float, y: Any, max_iterations: int) -> tuple[Any, int]:
    """``h`` with ``Q = exp(prefactor) * h`` by the modified Lentz fraction, per element.

    The continued-fraction half of the regularised upper ratio ``Q(shape, y)`` for
    ``y >= shape + 1``.  Converged elements leave the working set, so one element
    never depends on another.

    :param shape: the gamma shape (``0 < shape <= GAMMA_MAX_SHAPE``).
    :param y: one-dimensional float64 array of arguments below ``_HUGE_ARGUMENT``.
    :param max_iterations: the iteration bound (``GAMMA_MAX_ITERATIONS``).
    :returns: the pair ``(h, iterations)`` — the per-element fraction values and the
        iteration count of the last active round.
    :raises LogProbabilityError: ``GAMMA_NONCONVERGENCE`` when an element has not
        converged in ``max_iterations`` iterations.
    """

    count = y.shape[0]
    result = np.empty(count)
    if count == 0:
        return result, 0
    index = np.arange(count)
    active = y
    b = active + 1.0 - shape
    c = np.full(count, 1.0 / _FPMIN)
    d = 1.0 / b
    h = d.copy()
    for iteration in range(1, max_iterations + 1):
        coefficient = -iteration * (iteration - shape)
        b = b + 2.0
        d = coefficient * d + b
        d = np.where(np.abs(d) < _FPMIN, np.copysign(_FPMIN, d), d)
        c = b + coefficient / c
        c = np.where(np.abs(c) < _FPMIN, np.copysign(_FPMIN, c), c)
        d = 1.0 / d
        delta = d * c
        h = h * delta
        done = np.abs(delta - 1.0) <= _EPSILON
        if done.any():
            result[index[done]] = h[done]
            keep = ~done
            index, b, c, d, h = index[keep], b[keep], c[keep], d[keep], h[keep]
            if index.size == 0:
                return result, iteration
    raise _nonconvergence(shape)


def _sum_three(first: Any, second: Any, third: Any) -> Any:
    """The three-term sum with its rounding errors carried (error-free transformations).

    ``first + second + third`` as if summed exactly: the TwoSum residuals of both
    additions are added at the end, so the small-shape upper ratio keeps full
    relative accuracy even where the terms span many orders of magnitude.
    """

    partial = first + second
    virtual = partial - first
    error_one = (first - (partial - virtual)) + (second - virtual)
    total = partial + third
    virtual = total - partial
    error_two = (partial - (total - virtual)) + (third - virtual)
    return total + (error_one + error_two)


def _log_upper_small_shape(shape: float, y: Any, log_y: Any) -> Any:
    """``log Q(shape, y)`` for ``shape < 0.01`` and ``y < shape + 1``.

    With ``g = y**shape / Gamma(shape + 1)`` and
    ``T = shape * sum((-y)**n / (n! (shape + n)))`` the lower ratio is ``g (1 + T)`` and
    ``Q = -(u + T + u T)`` for ``u = g - 1``, the second form from ``expm1`` so that a ``Q``
    far below machine epsilon keeps its relative accuracy.  ``1 - P`` would cancel
    entirely at these shapes; this expansion does not.

    :param shape: the gamma shape below ``SMALL_SHAPE`` (0.01).
    :param y: one-dimensional float64 array of arguments below ``shape + 1``.
    :param log_y: the logarithm of the mathematical ``y``.
    :returns: float64 array — ``log Q(shape, y)``.
    """

    exponent = shape * log_y - _lgamma_one_plus_small(shape)
    term = np.ones_like(y)
    total = np.zeros_like(y)
    for order in range(1, _SMALL_SHAPE_TERMS + 1):
        term = term * (-y / order)
        total = total + term / (shape + order)
    correction = shape * total
    lower = np.exp(exponent) * (1.0 + correction)
    unit = np.expm1(exponent)
    upper = -_sum_three(unit, correction, unit * correction)
    return np.where(lower <= 0.5, np.log1p(-lower), np.log(upper))


def log_regularized_gamma(shape: float, y: Any, log_y: Any) -> tuple[Any, Any]:
    """``(log P(shape, y), log Q(shape, y))`` for ``0 < shape <= GAMMA_MAX_SHAPE``.

    ``P`` and ``Q`` are the regularised lower and upper incomplete gamma ratios,
    ``P + Q = 1``.  ``y`` and ``log_y`` are one-dimensional float64 arrays with
    ``log_y`` the logarithm of the mathematical ``y`` (``y`` itself may have
    underflowed to zero or be infinite while ``log_y`` is finite).  ``log_y = -inf``
    is the point zero (``log P = -inf``, ``log Q = 0``) and ``log_y = +inf`` the point
    at infinity (``log P = 0``, ``log Q = -inf``).

    Below ``shape + 1`` the power series; at or above it the modified Lentz continued
    fraction for ``Q``; below ``SMALL_SHAPE`` the upper ratio comes from the
    small-shape expansion.  Every element is iterated on its own and a converged
    element leaves the working set, so an element's result never depends on its
    neighbours or position.  The reference bound is a scaled error of at most
    ``1e-12`` against 50-digit ``mpmath``
    (``tests/reference/test_log_probability_reference.py``); the exactness pins live
    in ``tests/unit/test_log_probability_kernels.py``.

    :param shape: float — the gamma shape; ``0 < shape <= GAMMA_MAX_SHAPE``.
    :param y: one-dimensional float64 array of arguments (``y >= 0`` as a
        mathematical value; ``y`` itself may be ``0`` or ``inf``).
    :param log_y: one-dimensional float64 array of ``log(y)``, finite where ``y``
        has underflowed; ``-inf``/``+inf`` mark the point zero / infinity.
    :returns: the pair ``(log P, log Q)`` as float64 arrays of ``y``'s shape.
    :raises LogProbabilityError: ``GAMMA_SHAPE_REFUSED`` when ``shape`` is above
        ``GAMMA_MAX_SHAPE`` (before any work), ``GAMMA_NONCONVERGENCE`` when an
        element does not converge within ``GAMMA_MAX_ITERATIONS`` iterations.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._loggamma import log_regularized_gamma
        >>> lower, upper = log_regularized_gamma(1.0, np.array([1.0]), np.array([0.0]))
        >>> np.round(lower, 6).tolist(), np.round(upper, 6).tolist()
        ([-0.458675], [-1.0])
        >>> log_regularized_gamma(4000.0, np.array([1.0]), np.array([0.0]))
        Traceback (most recent call last):
            ...
        veridist.statistics._logerrors.LogProbabilityError: gamma_shape_refused (shape above 3900)
    """

    if shape > GAMMA_MAX_SHAPE:
        raise LogProbabilityError(LogProbabilityErrorCode.GAMMA_SHAPE_REFUSED, shape_region(shape))
    count = y.shape[0]
    lower = np.empty(count)
    upper = np.empty(count)
    with np.errstate(all="ignore"):
        bottom = log_y == -np.inf
        top = (log_y == np.inf) | ~np.isfinite(y)
        lower[bottom], upper[bottom] = -np.inf, 0.0
        lower[top], upper[top] = 0.0, -np.inf
        inner = ~(bottom | top)
        series = np.flatnonzero(inner & (y < shape + 1.0))
        fraction = np.flatnonzero(inner & ~(y < shape + 1.0))
        if series.size:
            argument, log_argument = y[series], log_y[series]
            total, _ = _series_sum(shape, argument, GAMMA_MAX_ITERATIONS)
            log_lower = np.log(total) + log_prefactor(shape, argument, log_argument)
            lower[series] = log_lower
            if shape < SMALL_SHAPE:
                upper[series] = _log_upper_small_shape(shape, argument, log_argument)
            else:
                upper[series] = log1mexp(log_lower)
        if fraction.size:
            argument, log_argument = y[fraction], log_y[fraction]
            log_value = -log_argument
            regular = np.flatnonzero(argument < _HUGE_ARGUMENT)
            value, _ = _fraction_value(shape, argument[regular], GAMMA_MAX_ITERATIONS)
            log_value[regular] = np.log(value)
            log_upper = log_prefactor(shape, argument, log_argument) + log_value
            upper[fraction] = log_upper
            lower[fraction] = log1mexp(log_upper)
    return lower, upper


__all__ = [
    "GAMMA_MAX_ITERATIONS",
    "GAMMA_MAX_SHAPE",
    "SADDLE_POINT_SHAPE",
    "SMALL_SHAPE",
    "log_prefactor",
    "log_regularized_gamma",
    "shape_region",
]
