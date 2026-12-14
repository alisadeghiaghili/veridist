"""Scalar log-density, CDF, survival, quantile and sampling for the registry families.

Every operation has one calling convention: the family (a
:class:`~veridist.families.registry.FamilyId` or its string value) and the
point are positional, and the canonical parameters are keywords::

    logpdf("weibull_min", 2.0, shape=1.5, scale=3.0)
    cdf(FamilyId.GAMMA, 2.0, shape=2.0, scale=1.0)
    ppf("normal", 0.975, mu=0.0, sigma=1.0)
    sample("exponential", 100, rng=generator, rate=0.5)

``logpdf``, ``cdf``, ``sf`` and ``ppf`` also take numpy arrays (or any array-like) for
the point and for every parameter, broadcast against each other.  With only
scalar operands (Python or numpy real scalars, or 0-d arrays) the result is a
Python ``float``; otherwise it is a ``float64`` ndarray of the broadcast shape.
The exponential, Weibull and right-Gumbel families are evaluated by numpy-native
kernels for every operation.  The normal, lognormal and gamma families have
numpy-native ``cdf``, ``sf`` and ``ppf`` kernels (ADR-0025) that mirror the
verified scalar algorithms and call the same C math functions, so their array
results match the scalar result bit for bit; their ``logpdf`` still wraps the
scalar kernel element by element, so it matches the scalar result exactly but
is not fast.

The earlier forms that passed the parameters as a mapping
(``cdf(family, x, {"rate": 1.0})`` and
``sample(family, size, parameters, rng)``) still work and return the identical
result, but emit a :class:`DeprecationWarning`; they will be removed in 3.0.

Example::

    >>> from veridist.statistics.distributions import logpdf
    >>> round(logpdf("weibull_min", 2.0, shape=1.5, scale=3.0), 6)
    -1.440211
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from importlib import import_module
from math import copysign, erfc, exp, expm1, fsum, inf, isfinite, lgamma, log, log1p, nan, pi, sqrt
from types import MappingProxyType
from typing import Any, Final, TypeAlias, overload

from veridist.domain._numeric import is_integer
from veridist.families.registry import (
    FAMILY_REGISTRY,
    FamilyId,
    FamilySpec,
    Operation,
)
from veridist.statistics import _vectorized as _vec
from veridist.statistics.log_density import (
    LogDensityErrorCode,
    LogDensitySuccess,
    _evaluate_validated_log_density,
    _log1pmx,
    _stirling_error,
)

_SQRT_TWO = sqrt(2.0)
_SQRT_TWO_PI = sqrt(2.0 * 3.141592653589793)

_Parameters: TypeAlias = Mapping[str, float]
_Kernel: TypeAlias = Callable[[float, _Parameters], float]
_Sampler: TypeAlias = Callable[[Any, int, _Parameters], Any]
_MISSING: Final = object()


_PROBABILITY_MESSAGE: Final = "probability must be a finite real strictly between zero and one"


def _probability(value: object) -> Any:
    """Return a scalar probability as ``float`` or an array validated element-wise.

    Every element must lie strictly inside ``(0, 1)``.  Any other kind of value is a
    ``ValueError`` too, as it always was for a probability.

    :raises ValueError: when the value (or any element) is not strictly inside
        ``(0, 1)`` — NaN and the infinities included — or is not numeric at all.
    """

    try:
        probability = _vec.coerce(value, "probability")
    except TypeError:
        raise ValueError(_PROBABILITY_MESSAGE) from None
    if isinstance(probability, float):
        if not 0.0 < probability < 1.0:  # NaN and the infinities fail this too
            raise ValueError(_PROBABILITY_MESSAGE)
        return probability
    _vec.require_probability(probability, "q")
    return probability


def _finite_point(value: object) -> Any:
    """Return a finite scalar point as ``float`` or an array validated element-wise.

    :raises ValueError: for a non-finite point (any element of an array).
    :raises TypeError: for a non-real point (a ``bool`` included).
    """

    point = _vec.coerce(value, "value")
    if isinstance(point, float):
        if not isfinite(point):
            raise ValueError("value must be finite")
        return point
    _vec.require_finite(point, "x")
    return point


def _call_parameters(
    operation: str, args: tuple[object, ...], keywords: Mapping[str, object]
) -> tuple[Mapping[str, object], bool]:
    """Return the parameter mapping and whether the deprecated mapping form was used.

    The deprecated form passes the parameters as one mapping, positionally or as
    ``parameters=``.  It is detected by shape alone (no canonical parameter is
    named ``parameters``), warns, and is otherwise handled exactly like the
    keyword form.
    """

    if args:
        if len(args) != 1 or keywords:
            raise TypeError(f"{operation}() takes the parameters as keyword arguments")
        legacy: object = args[0]
    elif set(keywords) == {"parameters"} and isinstance(keywords["parameters"], Mapping):
        legacy = keywords["parameters"]
    else:
        return keywords, False
    warnings.warn(
        f"{operation}(): passing the parameters as a mapping is deprecated and will be "
        "removed in 3.0; pass them as keyword arguments instead",
        DeprecationWarning,
        stacklevel=3,
    )
    if not isinstance(legacy, Mapping):
        raise TypeError("parameters must be a mapping")
    return legacy, True


def _validated_parameters(
    spec: FamilySpec, parameters: Mapping[str, object], legacy: bool
) -> Mapping[str, Any]:
    """Registry-validate the parameters, keeping the legacy form's ValueError quirk.

    The deprecated mapping form reported a non-numeric exponential ``rate`` as
    a ``ValueError``; callers that still use it keep that behaviour, every
    other caller sees the registry's ``TypeError``.
    """

    try:
        return _vec.validated_parameters(spec, parameters)
    except TypeError:
        # The deprecated form reported a non-numeric exponential ``rate`` as a
        # ValueError; keep that for the callers that still use it.
        if legacy and spec.id is FamilyId.EXPONENTIAL and set(parameters) == {"rate"}:
            raise ValueError("rate must be finite and positive") from None
        raise


_GAMMA_FPMIN = 1e-300
_GAMMA_EPS = 2e-16
_GAMMA_MAXIT = 512


#: Shapes from here on use the deviance form of the incomplete-gamma prefactor.  The direct
#: form's cancellation error grows like ``shape * log(shape)`` (about 6e-13 at 512, 7e-12 at
#: 5000, as relative error of ``P`` and ``Q``), so below this it stays bit-for-bit as it was.
_STABLE_PREFACTOR_SHAPE = 512.0


def _log_gamma_prefactor_terms(shape: float, value: float, log_value: float) -> tuple[float, ...]:
    """Return terms summing to ``-value + shape*log(value) - lgamma(shape)``.

    The three terms are each of order ``shape*log(shape)`` and cancel to the much smaller
    log-density scale, losing about ``shape * log(shape)`` units of the last place (relative
    error near ``1e-11`` in ``P`` and ``Q`` at shape ``1e4``).  From
    ``_STABLE_PREFACTOR_SHAPE`` on the equivalent deviance form
    ``shape*(log(y) - y + 1) + log(shape/(2*pi))/2 - stirling(shape)`` with
    ``y = value/shape`` is used instead, which has no such cancellation.  ``log_value`` is the
    natural logarithm of ``value``.
    """

    if shape < _STABLE_PREFACTOR_SHAPE:
        return (-value, shape * log_value, -lgamma(shape))
    delta = (value - shape) / shape
    if abs(delta) <= 0.5:
        # ``value - shape`` is exact for ``shape/2 <= value <= 2*shape`` (Sterbenz).
        deviance = shape * _log1pmx(delta)
    else:
        deviance = shape * fsum((log_value - log(shape), -value / shape, 1.0))
    return (deviance, 0.5 * log(shape / (2.0 * pi)), -_stirling_error(shape))


def _log_gamma_prefactor(shape: float, value: float, log_value: float) -> float:
    """Return ``-value + shape*log(value) - lgamma(shape)`` without large-shape cancellation.

    The terms come from :func:`_log_gamma_prefactor_terms`, which switches to
    the equivalent deviance form at ``_STABLE_PREFACTOR_SHAPE``; below it the
    three terms are summed directly, and from there on with :func:`math.fsum`,
    so the prefactor keeps full relative accuracy even where the direct form
    would lose about ``shape * log(shape)`` units of the last place.
    """

    terms = _log_gamma_prefactor_terms(shape, value, log_value)
    if shape < _STABLE_PREFACTOR_SHAPE:
        return terms[0] + terms[1] + terms[2]
    return fsum(terms)


def _upper_gamma_continued_fraction(shape: float, value: float) -> float:
    """Return ``h`` with ``Q(shape, value) = exp(-value + shape*log(value) - lgamma(shape)) * h``.

    Modified Lentz evaluation of the upper incomplete gamma continued
    fraction, valid for ``value >= shape + 1``. Raises ``ArithmeticError`` if
    it does not converge within the iteration budget.
    """

    b = value + 1.0 - shape
    c = 1.0 / _GAMMA_FPMIN
    d = 1.0 / b
    h = d
    for index in range(1, _GAMMA_MAXIT + 1):
        coefficient = -index * (index - shape)
        b += 2.0
        d = coefficient * d + b
        if abs(d) < _GAMMA_FPMIN:
            d = copysign(_GAMMA_FPMIN, d)
        c = b + coefficient / c
        if abs(c) < _GAMMA_FPMIN:
            c = copysign(_GAMMA_FPMIN, c)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _GAMMA_EPS:
            break
    else:
        raise ArithmeticError("gamma continued fraction failed to converge")
    return h


def _regularized_gamma_pq(shape: float, value: float) -> tuple[float, float]:
    """Return the regularized lower and upper incomplete gamma ratios ``(P, Q)``.

    Uses the convergent power series for ``value < shape + 1`` and the
    modified Lentz continued fraction otherwise. The continued fraction
    evaluates ``Q`` directly and derives ``P = 1 - Q`` from it, which keeps
    the right tail accurate where ``P`` alone would underflow to zero.  Its
    intermediate terms ``c``/``d`` keep their natural sign when clamped away
    from zero (clamping only the magnitude, as an earlier version did,
    silently flips the sign of later terms and makes the result wrong).
    """

    if value <= 0.0:
        return 0.0, 1.0
    if value < shape + 1.0:
        term = 1.0 / shape
        total = term
        current = shape
        for _ in range(_GAMMA_MAXIT):
            current += 1.0
            term *= value / current
            total += term
            if abs(term) <= abs(total) * _GAMMA_EPS:
                break
        else:
            raise ArithmeticError("gamma series expansion failed to converge")
        lower = min(1.0, total * exp(_log_gamma_prefactor(shape, value, log(value))))
        return lower, 1.0 - lower
    h = _upper_gamma_continued_fraction(shape, value)
    upper = max(0.0, min(1.0, exp(_log_gamma_prefactor(shape, value, log(value))) * h))
    return 1.0 - upper, upper


_EULER_GAMMA = 0.5772156649015329
#: ``zeta(2) .. zeta(9)``, rounded from a 50-digit evaluation.
_ZETA_2_TO_9 = (
    1.6449340668482264,
    1.2020569031595942,
    1.0823232337111381,
    1.03692775514337,
    1.0173430619844492,
    1.008349277381923,
    1.0040773561979444,
    1.0020083928260821,
)
#: Shapes below this use the small-shape upper-tail identity, where ``1 - P``
#: would cancel catastrophically.
_SMALL_SHAPE = 0.01
_SMALL_SHAPE_TERMS = 40


def _lgamma_one_plus_small(shape: float) -> float:
    """Return ``lgamma(1 + shape)`` for ``0 < shape < 0.01`` without forming ``1 + shape``.

    ``1.0 + shape`` rounds away the low bits of a tiny shape, so ``lgamma``
    of it loses all relative accuracy; the Taylor series
    ``-gamma*s + sum((-1)**k * zeta(k) * s**k / k)`` does not.
    """

    total = -_EULER_GAMMA * shape
    power = shape
    for order, zeta in enumerate(_ZETA_2_TO_9, start=2):
        power *= shape
        term = zeta * power / order
        total += term if order % 2 == 0 else -term
    return total


def _log_upper_gamma_small_shape(shape: float, value: float, log_value: float) -> float:
    """Return ``log Q(shape, value)`` for ``0 < shape < 0.01`` and ``value < shape + 1``.

    With ``g = value**shape / Gamma(shape + 1)`` and
    ``T = shape * sum((-value)**n / (n! * (shape + n)))``, the lower ratio is
    ``P = g * (1 + T)`` and ``Q = -(u + T + u*T)`` for ``u = g - 1``. The
    second form is evaluated with ``expm1`` so that a ``Q`` far below
    machine epsilon (which ``1 - P`` rounds to zero) keeps full relative
    accuracy.
    """

    exponent = shape * log_value - _lgamma_one_plus_small(shape)
    term = 1.0
    total = 0.0
    for order in range(1, _SMALL_SHAPE_TERMS + 1):
        term *= -value / order
        total += term / (shape + order)
    correction = shape * total
    lower = exp(exponent) * (1.0 + correction)
    if lower <= 0.5:
        return log1p(-lower)
    u = expm1(exponent)
    return log(-fsum((u, correction, u * correction)))


def _log_regularized_gamma_q(shape: float, value: float, log_value: float) -> float:
    """Return ``log Q(shape, value)`` for positive finite ``shape`` and ``value >= 0``.

    ``log_value`` must be the finite natural logarithm of the mathematical
    ``value``; ``value`` itself may have underflowed to ``0.0`` or a
    subnormal, which is why the logarithm is supplied separately.

    ``Q`` itself is never formed in the upper tail: the continued fraction's
    prefactor ``exp(-value + shape*log(value) - lgamma(shape))`` is kept as a
    sum of logarithms, so a ``Q`` far below the smallest binary64 (where
    ``log(Q)`` of a rounded ``Q`` would be ``-inf``) is still returned as a
    finite number, and no asymptotic fallback is needed. Every outcome is
    either a finite float or an exception: ``ArithmeticError`` when an
    expansion does not converge in its iteration budget (very large
    ``shape``), ``OverflowError`` or ``ValueError`` when a required
    intermediate or the result is not representable.
    """

    if value >= shape + 1.0:
        h = _upper_gamma_continued_fraction(shape, value)
        return fsum((*_log_gamma_prefactor_terms(shape, value, log_value), log(h)))
    if shape < _SMALL_SHAPE:
        return _log_upper_gamma_small_shape(shape, value, log_value)
    if value < _GAMMA_FPMIN:
        lower = exp(shape * log_value - lgamma(shape + 1.0))
    else:
        lower = _regularized_gamma_pq(shape, value)[0]
    return log1p(-lower)




def _exponential_cdf(point: float, parameter: _Parameters) -> float:
    """Exponential CDF: ``1 - exp(-rate * x)`` for ``x >= 0``, ``0`` below.

    ``expm1`` keeps the small-``x`` tail accurate; the support gate is the
    ``point < 0`` branch.
    """

    return 0.0 if point < 0.0 else -expm1(-parameter["rate"] * point)


def _normal_cdf(point: float, parameter: _Parameters) -> float:
    """Normal CDF: ``0.5 * erfc(-(x - mu) / (sigma * sqrt(2)))``.

    The ``erfc`` form stays accurate in both tails, where ``1 - Phi`` would
    cancel.
    """

    return 0.5 * erfc(-(point - parameter["mu"]) / (parameter["sigma"] * _SQRT_TWO))


def _gamma_cdf(point: float, parameter: _Parameters) -> float:
    """Gamma CDF: the regularized lower incomplete ratio ``P(shape, x/scale)``.

    From :func:`_regularized_gamma_pq`, which picks the convergent series or the
    continued fraction by ``x`` against ``shape + 1``.
    """

    lower, _ = _regularized_gamma_pq(parameter["shape"], point / parameter["scale"])
    return lower


def _exp_or_inf(value: float) -> float:
    """Return ``exp(value)``, saturating to ``inf`` instead of raising on overflow.

    The array kernels prefer a saturating ``inf`` over an ``OverflowError``: a
    quantile beyond binary64 range is the correctly rounded answer.
    """

    try:
        return exp(value)
    except OverflowError:
        return inf


def _pow_or_inf(base: float, exponent: float) -> float:
    """Return ``base ** exponent`` for ``base >= 0``, saturating to ``inf`` on overflow.

    The array kernels prefer a saturating ``inf`` over an ``OverflowError``, as
    in :func:`_exp_or_inf`.
    """

    try:
        return float(base**exponent)
    except OverflowError:
        return inf


def _weibull_min_cdf(point: float, parameter: _Parameters) -> float:
    """Weibull-minimum CDF: ``1 - exp(-(x/scale)**shape)`` for ``x > 0``, ``0`` at

    or below zero; ``expm1`` keeps the small-``x`` tail accurate.
    """

    if point <= 0.0:
        return 0.0
    return -expm1(-_pow_or_inf(point / parameter["scale"], parameter["shape"]))


def _lognormal_cdf(point: float, parameter: _Parameters) -> float:
    """Lognormal CDF: the normal CDF at ``log(x)``, ``0`` at or below zero."""

    if point <= 0.0:
        return 0.0
    return 0.5 * erfc(-(log(point) - parameter["mu_log"]) / (parameter["sigma_log"] * _SQRT_TWO))


def _gumbel_right_cdf(point: float, parameter: _Parameters) -> float:
    """Right-Gumbel CDF: ``exp(-exp(-(x - location)/scale))``."""

    return exp(-_exp_or_inf(-(point - parameter["location"]) / parameter["scale"]))


def _exponential_sf(point: float, parameter: _Parameters) -> float:
    """Exponential survival: ``exp(-rate * x)`` for ``x >= 0``, ``1`` below."""

    return 1.0 if point < 0.0 else exp(-parameter["rate"] * point)


def _normal_sf(point: float, parameter: _Parameters) -> float:
    """Normal survival: ``0.5 * erfc((x - mu) / (sigma * sqrt(2)))``.

    The ``erfc`` form stays accurate in the upper tail, where ``1 - cdf`` would
    cancel.
    """

    return 0.5 * erfc((point - parameter["mu"]) / (parameter["sigma"] * _SQRT_TWO))


def _gamma_sf(point: float, parameter: _Parameters) -> float:
    """Gamma survival: the regularized upper incomplete ratio ``Q(shape, x/scale)``.

    Evaluated directly by the continued fraction in the upper tail, so it stays
    accurate where ``1 - P`` would underflow.
    """

    _, upper = _regularized_gamma_pq(parameter["shape"], point / parameter["scale"])
    return upper


def _weibull_min_sf(point: float, parameter: _Parameters) -> float:
    """Weibull-minimum survival: ``exp(-(x/scale)**shape)`` for ``x > 0``, ``1`` at

    or below zero.
    """

    if point <= 0.0:
        return 1.0
    return exp(-_pow_or_inf(point / parameter["scale"], parameter["shape"]))


def _lognormal_sf(point: float, parameter: _Parameters) -> float:
    """Lognormal survival: the normal survival at ``log(x)``, ``1`` at or below zero."""

    if point <= 0.0:
        return 1.0
    return 0.5 * erfc((log(point) - parameter["mu_log"]) / (parameter["sigma_log"] * _SQRT_TWO))


def _gumbel_right_sf(point: float, parameter: _Parameters) -> float:
    """Right-Gumbel survival: ``1 - exp(-exp(-(x - location)/scale))``, via

    ``-expm1`` so the upper tail stays accurate.
    """

    return -expm1(-_exp_or_inf(-(point - parameter["location"]) / parameter["scale"]))


#: Acklam's inverse-normal rational-approximation coefficients (central branch,
#: lower tail, upper tail).  The vectorized normal quantile kernel in
#: ``_vectorized`` mirrors them; a unit test pins the two copies equal.
_ACKLAM_A: Final[tuple[float, ...]] = (
    -39.69683028665376,
    220.9460984245205,
    -275.9285104469687,
    138.357751867269,
    -30.66479806614716,
    2.506628277459239,
)
_ACKLAM_B: Final[tuple[float, ...]] = (
    -54.47609879822406,
    161.5858368580409,
    -155.6989798598866,
    66.80131188771972,
    -13.28068155288572,
)
_ACKLAM_C: Final[tuple[float, ...]] = (
    -0.007784894002430293,
    -0.3223964580411365,
    -2.400758277161838,
    -2.549732539343734,
    4.374664141464968,
    2.938163982698783,
)
_ACKLAM_D: Final[tuple[float, ...]] = (
    0.007784695709041462,
    0.3224671290700398,
    2.445134137142996,
    3.754408661907416,
)


def _normal_ppf(probability: float) -> float:
    """Acklam's rational inverse-normal approximation, refined by Newton steps.

    Two Newton steps on ``0.5 * erfc(-x / sqrt(2)) - probability`` drive the
    residual to binary64 accuracy; a zero density (a subnormal tail) stops the
    refinement early, where the approximation is already as good as representable.
    """

    lower = 0.02425
    upper = 1.0 - lower
    a = _ACKLAM_A
    b = _ACKLAM_B
    c = _ACKLAM_C
    d = _ACKLAM_D
    if probability < lower:
        q = sqrt(-2.0 * log(probability))
        numerator = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        result = numerator / denominator
    elif probability > upper:
        q = sqrt(-2.0 * log1p(-probability))
        numerator = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        result = -numerator / denominator
    else:
        q = probability - 0.5
        r = q * q
        numerator = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        denominator = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        result = numerator * q / denominator
    for _ in range(2):
        error = 0.5 * erfc(-result / _SQRT_TWO) - probability
        density = exp(-result * result / 2.0) / _SQRT_TWO_PI
        if density == 0.0:  # pragma: no branch - subnormal-tail guard
            break
        result -= error / density
    return result


_TINY_POSITIVE = 5e-324  # smallest positive (subnormal) built-in float


def _inverse_by_bisection(
    cdf_kernel: _Kernel, sf_kernel: _Kernel, probability: float, parameters: _Parameters
) -> float:
    """Locate a quantile by bisection for families without a closed-form inverse.

    The sole current caller is the gamma family, whose support is strictly
    positive and whose CDF can climb from zero to its plateau across many
    decades of ``x`` when the shape parameter is small. A fixed count of
    equal-width (additive) halvings cannot resolve a root that may sit dozens
    of orders of magnitude below one, so the bracket is refined multiplicatively
    (bisecting the logarithm of ``x``, a relative-tolerance stop) instead.
    """

    if cdf_kernel(_TINY_POSITIVE, parameters) >= probability:
        # No representable positive value is small enough to be closer to the
        # true (unrepresentable) root than zero is; zero is the correctly
        # rounded answer.
        return 0.0
    upper = 1.0
    for _ in range(2048):
        if cdf_kernel(upper, parameters) >= probability:
            break
        upper *= 2.0
    else:  # pragma: no cover - finite distribution support guarantees a bracket
        raise ArithmeticError("unable to bracket distribution quantile")
    lower = _TINY_POSITIVE
    # A fixed count of log-domain halvings, rather than an early relative-
    # tolerance exit, reaches binary64 precision deterministically: the
    # widest possible log-ratio between ``lower`` and ``upper`` here is a few
    # thousand, and each step halves it, so 200 steps leave a residual
    # log-width far below the ulp of any representable quantile.
    if probability > 0.5:
        # Bisecting on the survival function keeps upper-tail precision: the
        # complementary probability stays representable in binary64 long
        # after ``1 - cdf(midpoint)`` would have already underflowed to zero.
        complement = 1.0 - probability
        for _ in range(200):
            midpoint = exp(0.5 * (log(lower) + log(upper)))
            if sf_kernel(midpoint, parameters) > complement:
                lower = midpoint
            else:
                upper = midpoint
    else:
        for _ in range(200):
            midpoint = exp(0.5 * (log(lower) + log(upper)))
            if cdf_kernel(midpoint, parameters) < probability:
                lower = midpoint
            else:
                upper = midpoint
    return (lower + upper) / 2.0


def _exponential_ppf(probability: float, parameter: _Parameters) -> float:
    """Exponential quantile: ``-log1p(-q) / rate``."""

    return -log1p(-probability) / parameter["rate"]


def _normal_quantile(probability: float, parameter: _Parameters) -> float:
    """Normal quantile: ``mu + sigma * Phi^{-1}(q)`` from :func:`_normal_ppf`."""

    return parameter["mu"] + parameter["sigma"] * _normal_ppf(probability)


def _gamma_ppf(probability: float, parameter: _Parameters) -> float:
    """Gamma quantile: bisection on the CDF/survival pair (:func:`_inverse_by_bisection`).

    The gamma family has no closed-form inverse, and its CDF can climb from zero
    across many decades of ``x`` when the shape is small.
    """

    return _inverse_by_bisection(_gamma_cdf, _gamma_sf, probability, parameter)


def _weibull_min_ppf(probability: float, parameter: _Parameters) -> float:
    """Weibull-minimum quantile: ``scale * (-log1p(-q)) ** (1/shape)``.

    The power saturates to ``inf`` when it overflows binary64.
    """

    return parameter["scale"] * _pow_or_inf(-log1p(-probability), 1.0 / parameter["shape"])


def _lognormal_ppf(probability: float, parameter: _Parameters) -> float:
    """Lognormal quantile: ``exp(mu_log + sigma_log * Phi^{-1}(q))``.

    The exponential saturates to ``inf`` on overflow.
    """

    return _exp_or_inf(parameter["mu_log"] + parameter["sigma_log"] * _normal_ppf(probability))


def _gumbel_right_ppf(probability: float, parameter: _Parameters) -> float:
    """Right-Gumbel quantile: ``location - scale * log(-log(q))``."""

    return parameter["location"] - parameter["scale"] * log(-log(probability))


def _exponential_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Exponential draws: ``rng.exponential(1/rate, size=size)``."""

    return rng.exponential(1.0 / parameter["rate"], size=size)


def _normal_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Normal draws: ``rng.normal(mu, sigma, size=size)``."""

    return rng.normal(parameter["mu"], parameter["sigma"], size=size)


def _gamma_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Gamma draws: ``rng.gamma(shape, scale, size=size)``."""

    return rng.gamma(parameter["shape"], parameter["scale"], size=size)


def _weibull_min_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Weibull-minimum draws: ``scale * rng.weibull(shape, size=size)``."""

    return parameter["scale"] * rng.weibull(parameter["shape"], size=size)


def _lognormal_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Lognormal draws: ``rng.lognormal(mu_log, sigma_log, size=size)``."""

    return rng.lognormal(parameter["mu_log"], parameter["sigma_log"], size=size)


def _gumbel_right_sample(rng: Any, size: int, parameter: _Parameters) -> Any:
    """Right-Gumbel draws: ``rng.gumbel(location, scale, size=size)``."""

    return rng.gumbel(parameter["location"], parameter["scale"], size=size)


_CDF: Final[Mapping[FamilyId, _Kernel]] = MappingProxyType(
    {
        FamilyId.NORMAL: _normal_cdf,
        FamilyId.GAMMA: _gamma_cdf,
        FamilyId.WEIBULL_MIN: _weibull_min_cdf,
        FamilyId.LOGNORMAL: _lognormal_cdf,
        FamilyId.GUMBEL_RIGHT: _gumbel_right_cdf,
        FamilyId.EXPONENTIAL: _exponential_cdf,
    }
)
_SF: Final[Mapping[FamilyId, _Kernel]] = MappingProxyType(
    {
        FamilyId.NORMAL: _normal_sf,
        FamilyId.GAMMA: _gamma_sf,
        FamilyId.WEIBULL_MIN: _weibull_min_sf,
        FamilyId.LOGNORMAL: _lognormal_sf,
        FamilyId.GUMBEL_RIGHT: _gumbel_right_sf,
        FamilyId.EXPONENTIAL: _exponential_sf,
    }
)
_PPF: Final[Mapping[FamilyId, _Kernel]] = MappingProxyType(
    {
        FamilyId.NORMAL: _normal_quantile,
        FamilyId.GAMMA: _gamma_ppf,
        FamilyId.WEIBULL_MIN: _weibull_min_ppf,
        FamilyId.LOGNORMAL: _lognormal_ppf,
        FamilyId.GUMBEL_RIGHT: _gumbel_right_ppf,
        FamilyId.EXPONENTIAL: _exponential_ppf,
    }
)
_SAMPLE: Final[Mapping[FamilyId, _Sampler]] = MappingProxyType(
    {
        FamilyId.NORMAL: _normal_sample,
        FamilyId.GAMMA: _gamma_sample,
        FamilyId.WEIBULL_MIN: _weibull_min_sample,
        FamilyId.LOGNORMAL: _lognormal_sample,
        FamilyId.GUMBEL_RIGHT: _gumbel_right_sample,
        FamilyId.EXPONENTIAL: _exponential_sample,
    }
)
_TABLES: Final[Mapping[Operation, Mapping[FamilyId, Any]]] = MappingProxyType(
    {
        Operation.CDF: _CDF,
        Operation.SF: _SF,
        Operation.PPF: _PPF,
        Operation.SAMPLE: _SAMPLE,
    }
)


def _verify_operation_tables(
    registry: Mapping[FamilyId, FamilySpec], tables: Mapping[Operation, Mapping[FamilyId, Any]]
) -> None:
    """Fail at import if an advertised operation lacks a kernel, or the reverse.

    :raises RuntimeError: when a table's family set differs from the families
        the registry advertises for that operation.
    """

    for operation, table in tables.items():
        advertised = {family for family, spec in registry.items() if spec.supports(operation)}
        if set(table) != advertised:
            raise RuntimeError(f"{operation.value} kernels must exactly match the family registry")


_verify_operation_tables(FAMILY_REGISTRY.families, _TABLES)


def _logpdf_kernel(family: FamilyId) -> _vec.ScalarKernel:
    """Return the scalar log-density as a kernel.

    The kernel gives the finite value, ``-inf`` outside the support and NaN for
    a value that binary64 cannot represent.
    """

    def kernel(point: float, parameters: _Parameters) -> float:
        """The scalar log-density: the finite value, ``-inf`` off support, or NaN

        when binary64 cannot represent the value.
        """

        evaluated = _evaluate_validated_log_density(family, parameters, point)
        if isinstance(evaluated, LogDensitySuccess):
            return evaluated.log_density
        if evaluated.code is LogDensityErrorCode.SUPPORT_VIOLATION:
            return -inf
        return nan

    return kernel


def _array_table(
    native: Mapping[FamilyId, _vec.ArrayKernel], scalar: Mapping[FamilyId, _vec.ScalarKernel]
) -> Mapping[FamilyId, _vec.ArrayKernel]:
    """Use the numpy-native kernel where there is one, else wrap the scalar kernel.

    The exponential, Weibull and right-Gumbel families have numpy-native array
    kernels for every operation.  Under ADR-0025 (issue #132) the normal,
    lognormal and gamma families have native ``cdf``/``sf``/``ppf`` kernels
    that call the scalar kernels' own C math functions, so they match the
    scalar reference bit for bit; their ``logpdf`` still wraps the scalar
    kernel element by element, matching it exactly but not fast.

    :returns: a read-only mapping from family to array kernel.
    """

    table: dict[FamilyId, _vec.ArrayKernel] = {}
    for family, kernel in scalar.items():
        names = tuple(parameter.name for parameter in FAMILY_REGISTRY.families[family].parameters)
        table[family] = native[family] if family in native else _vec.wrap_scalar(kernel, names)
    return MappingProxyType(table)


_ARRAY: Final[Mapping[Operation, Mapping[FamilyId, _vec.ArrayKernel]]] = MappingProxyType(
    {
        Operation.LOGPDF: _array_table(
            _vec.NATIVE_LOGPDF, {family: _logpdf_kernel(family) for family in FamilyId}
        ),
        Operation.CDF: _array_table(_vec.NATIVE_CDF, _CDF),
        Operation.SF: _array_table(_vec.NATIVE_SF, _SF),
        Operation.PPF: _array_table(_vec.NATIVE_PPF, _PPF),
    }
)
_verify_operation_tables(FAMILY_REGISTRY.families, _ARRAY)


def _evaluate_array(
    operation: Operation,
    spec: FamilySpec,
    point: Any,
    parameters: Mapping[str, Any],
) -> tuple[Any, Any]:
    """Broadcast the operands and evaluate ``operation``: ``(broadcast point, float64 values)``.

    :returns: the broadcast point and the ``float64`` result array of the
        broadcast shape.
    """

    broadcast_point, broadcast_parameters = _vec.broadcast(point, parameters)
    kernel = _ARRAY[operation][spec.id]
    if spec.id in _vec.NATIVE_FAMILIES:
        return broadcast_point, _vec.evaluate_native(kernel, broadcast_point, broadcast_parameters)
    return broadcast_point, kernel(broadcast_point, broadcast_parameters)


def logpdf(family: FamilyId | str, x: object, /, **parameters: object) -> Any:
    """Return the log-density of ``family`` at the finite point ``x``.

    ``x`` and every parameter may be a real scalar (Python or numpy; a ``bool`` is
    rejected) or an array-like, broadcast against each other.  Scalar operands
    give a Python ``float``; otherwise the result is a ``float64`` array of the
    broadcast shape.

    The result is ``-inf`` outside the family's support (element-wise for
    arrays): ``x <= 0`` for ``gamma``, ``weibull_min`` and ``lognormal``,
    ``x < 0`` for ``exponential`` (whose log-density at zero is ``log(rate)``),
    see :attr:`~veridist.families.registry.FamilySpec.support`.  A non-finite
    ``x`` (any element) raises ``ValueError``, and a non-real or ``bool`` ``x``
    raises ``TypeError``.  Invalid parameters raise ``ValueError``; for an array
    parameter the message names the parameter and its first invalid flat index.
    A value that binary64 cannot represent (an overflowing intermediate) raises
    ``ArithmeticError``.  Use
    :func:`veridist.statistics.log_density.evaluate_log_density` for the typed,
    non-raising scalar result.

    :param family: a :class:`~veridist.families.registry.FamilyId` or its string
        value.
    :param x: the point; a finite real or array-like.
    :param parameters: the canonical parameters as keyword arguments.
    :returns: the log-density as a ``float`` (scalar operands) or a ``float64``
        array of the broadcast shape.

    Example::

        >>> from veridist.statistics.distributions import logpdf
        >>> round(logpdf("normal", 0.0, mu=0.0, sigma=1.0), 6)
        -0.918939
        >>> logpdf("exponential", -1.0, rate=1.0)
        -inf
        >>> [round(float(v), 6) for v in logpdf("normal", [0.0, 1.0], mu=0.0, sigma=1.0)]
        [-0.918939, -1.418939]
    """

    point = _finite_point(x)
    spec = FAMILY_REGISTRY.lookup(family)
    validated = _vec.validated_parameters(spec, parameters)
    if not _vec.is_scalar_call(point, validated):
        broadcast_point, raw = _evaluate_array(Operation.LOGPDF, spec, point, validated)
        return _vec.finish_logpdf(spec, broadcast_point, raw)
    evaluated = _evaluate_validated_log_density(spec.id, validated, point)
    if isinstance(evaluated, LogDensitySuccess):
        return evaluated.log_density
    if evaluated.code is LogDensityErrorCode.SUPPORT_VIOLATION:
        return -inf
    raise ArithmeticError(
        f"the {spec.id.value} log-density is not representable ({evaluated.code.value})"
    )


def _evaluate(
    operation: Operation,
    tables: Mapping[FamilyId, _Kernel],
    family: FamilyId | str,
    point: Any,
    mapping: Mapping[str, object],
    legacy: bool,
) -> Any:
    """Resolve the family, validate the parameters and run the scalar or array kernel.

    Shared by :func:`cdf`, :func:`sf` and :func:`ppf` once the point and the
    parameter mapping are settled; the deprecated mapping form's validation
    quirk is preserved through ``legacy``.
    """

    spec = FAMILY_REGISTRY.lookup(family)
    validated = _validated_parameters(spec, mapping, legacy)
    if _vec.is_scalar_call(point, validated):
        return tables[spec.id](point, validated)
    return _evaluate_array(operation, spec, point, validated)[1]


@overload
def cdf(family: FamilyId | str, x: object, /, **parameters: object) -> Any:
    """Keyword-form cumulative probability; see the implementation below."""
    ...


@overload
def cdf(family: str, value: object, parameters: Mapping[str, object], /) -> Any:
    """Deprecated mapping-form cumulative probability; see the implementation below."""
    ...


def cdf(family: FamilyId | str, x: object, /, *args: object, **parameters: object) -> Any:
    """Return the cumulative probability ``P(X <= x)``.

    ``cdf(family, x, **parameters)``; the mapping form
    ``cdf(family, x, {...})`` is deprecated.  ``x`` and the parameters follow
    the scalar and array rules of :func:`logpdf`: scalar operands give a Python
    ``float``, otherwise a ``float64`` array of the broadcast shape.

    :param family: a :class:`~veridist.families.registry.FamilyId` or its string
        value.
    :param x: the point; a finite real or array-like.
    :param parameters: the canonical parameters as keyword arguments (or, in
        the deprecated form, as one mapping).
    :returns: ``P(X <= x)`` as a ``float`` or a ``float64`` array.
    :raises TypeError: for a non-real ``x``, a ``bool``, an unknown family or
        unknown parameter names.
    :raises ValueError: for a non-finite ``x`` or invalid parameters.

    Example::

        >>> from veridist.statistics.distributions import cdf
        >>> round(cdf("normal", 0.0, mu=0.0, sigma=1.0), 6)
        0.5
        >>> round(cdf("weibull_min", 1.0, shape=2.0, scale=1.0), 6)
        0.632121
    """

    point = _finite_point(x)
    mapping, legacy = _call_parameters("cdf", args, parameters)
    return _evaluate(Operation.CDF, _CDF, family, point, mapping, legacy)


@overload
def sf(family: FamilyId | str, x: object, /, **parameters: object) -> Any:
    """Keyword-form survival probability; see the implementation below."""
    ...


@overload
def sf(family: str, value: object, parameters: Mapping[str, object], /) -> Any:
    """Deprecated mapping-form survival probability; see the implementation below."""
    ...


def sf(family: FamilyId | str, x: object, /, *args: object, **parameters: object) -> Any:
    """Return the stable survival probability ``P(X > x)``.

    ``sf(family, x, **parameters)``; the mapping form ``sf(family, x, {...})`` is
    deprecated.  ``x`` and the parameters follow the scalar and array rules of
    :func:`logpdf`.  The kernels evaluate the tail directly (``erfc``, ``Q``,
    ``expm1``), so the result stays accurate where ``1 - cdf`` would cancel or
    underflow.

    :param family: a :class:`~veridist.families.registry.FamilyId` or its string
        value.
    :param x: the point; a finite real or array-like.
    :param parameters: the canonical parameters as keyword arguments (or, in
        the deprecated form, as one mapping).
    :returns: ``P(X > x)`` as a ``float`` or a ``float64`` array.
    :raises TypeError: for a non-real ``x``, a ``bool``, an unknown family or
        unknown parameter names.
    :raises ValueError: for a non-finite ``x`` or invalid parameters.

    Example::

        >>> from veridist.statistics.distributions import sf
        >>> round(sf("normal", 0.0, mu=0.0, sigma=1.0), 6)
        0.5
        >>> round(sf("exponential", 2.0, rate=0.5), 6)
        0.367879
    """

    point = _finite_point(x)
    mapping, legacy = _call_parameters("sf", args, parameters)
    return _evaluate(Operation.SF, _SF, family, point, mapping, legacy)


@overload
def ppf(family: FamilyId | str, q: object, /, **parameters: object) -> Any:
    """Keyword-form quantile; see the implementation below."""
    ...


@overload
def ppf(family: str, probability: object, parameters: Mapping[str, object], /) -> Any:
    """Deprecated mapping-form quantile; see the implementation below."""
    ...


def ppf(family: FamilyId | str, q: object, /, *args: object, **parameters: object) -> Any:
    """Return the quantile for a strictly interior probability ``q``.

    ``ppf(family, q, **parameters)``; the mapping form ``ppf(family, q, {...})``
    is deprecated.  ``q`` may be an array: every element must lie strictly
    inside ``(0, 1)``, otherwise ``ValueError`` names the first invalid flat
    index.  The parameters follow the scalar and array rules of :func:`logpdf`.

    :param family: a :class:`~veridist.families.registry.FamilyId` or its string
        value.
    :param q: the probability; strictly inside ``(0, 1)``, or array-like.
    :param parameters: the canonical parameters as keyword arguments (or, in
        the deprecated form, as one mapping).
    :returns: the quantile as a ``float`` or a ``float64`` array.
    :raises TypeError: for a non-real ``q``, a ``bool``, an unknown family or
        unknown parameter names.
    :raises ValueError: when ``q`` (or any element) is not strictly inside
        ``(0, 1)``, or a parameter is invalid.

    Example::

        >>> from veridist.statistics.distributions import ppf
        >>> round(ppf("normal", 0.975, mu=0.0, sigma=1.0), 6)
        1.959964
        >>> round(ppf("gamma", 0.5, shape=1.0, scale=1.0), 6)
        0.693147
    """

    probability = _probability(q)
    mapping, legacy = _call_parameters("ppf", args, parameters)
    return _evaluate(Operation.PPF, _PPF, family, probability, mapping, legacy)


@overload
def sample(family: FamilyId | str, size: int, /, *, rng: object, **parameters: object) -> Any:
    """Keyword-form sample; see the implementation below."""
    ...


@overload
def sample(
    family: str, size: int, parameters: Mapping[str, object], rng: object, /
) -> Any:
    """Deprecated mapping-form sample; see the implementation below."""
    ...


def sample(
    family: FamilyId | str,
    size: int,
    /,
    *args: object,
    rng: object = _MISSING,
    **parameters: object,
) -> Any:
    """Draw ``size`` values using only the caller-owned ``numpy.random.Generator`` ``rng``.

    ``sample(family, size, rng=generator, **parameters)``; the form
    ``sample(family, size, parameters, rng)`` is deprecated.  ``size`` may be a
    Python or numpy integer and the parameters may be Python or numpy scalars
    (never arrays).  The module-level RNG is never touched: every draw goes
    through ``rng``.

    :param family: a :class:`~veridist.families.registry.FamilyId` or its string
        value.
    :param size: a non-negative integer (Python or numpy).
    :param rng: the caller-owned :class:`numpy.random.Generator`.
    :param parameters: the canonical parameters as keyword arguments (or, in
        the deprecated form, as one mapping).
    :returns: a ``float64`` array of ``size`` draws.
    :raises ValueError: when ``size`` is negative or a parameter is invalid.
    :raises TypeError: when ``rng`` is missing, not a ``Generator``, given
        twice, or a parameter is not a scalar.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics.distributions import sample
        >>> rng = np.random.default_rng(0)
        >>> values = sample("exponential", 3, rng=rng, rate=1.0)
        >>> [round(float(v), 6) for v in values]
        [0.679932, 1.019597, 0.019807]
    """

    np = import_module("numpy")

    if not is_integer(size) or int(size) < 0:
        raise ValueError("size must be a non-negative integer")
    if len(args) == 2:
        if rng is not _MISSING:
            raise TypeError("sample() got the generator twice")
        rng = args[1]
        args = args[:1]
    mapping, legacy = _call_parameters("sample", args, parameters)
    if rng is _MISSING:
        raise TypeError("sample() requires the keyword argument rng")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    spec = FAMILY_REGISTRY.lookup(family)
    scalars = _validated_parameters(spec, mapping, legacy)
    if not all(isinstance(value, float) for value in scalars.values()):
        raise TypeError("sample() takes scalar parameters")
    return _SAMPLE[spec.id](rng, int(size), scalars)


__all__ = ["cdf", "logpdf", "ppf", "sample", "sf"]
