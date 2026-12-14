"""Array argument handling and numpy-native kernels for the scalar distribution operations.

numpy is imported only when an array argument is actually seen, so the scalar
paths (and ``import veridist``) stay free of it.

Three families (exponential, Weibull, right Gumbel) have kernels written
directly in numpy for every operation that mirror the formulas of the verified
scalar kernels (``expm1``/``log1p`` wherever the scalar code uses them).
Under ADR-0025 (issue #132) the normal, lognormal and gamma families gained
native numpy kernels for ``cdf``, ``sf`` and ``ppf``: they implement the same
algorithms as the scalar kernels — the same series and continued-fraction
recurrences, iteration budgets and convergence criteria — and every
transcendental they call (``erfc``, ``lgamma``, ``log``, ``exp``, ``log1p``)
is the scalar kernel's own C library function, mapped element by element, so
the array results are bit for bit identical to the scalar kernels on every
platform (numpy's ufuncs may differ from the C library's in the last bit
between platforms, and the quantile bisection's comparisons amplify a
last-bit difference).  ``logpdf`` for
the normal, lognormal and gamma families still wraps the scalar kernel with
``numpy.frompyfunc``: numpy has no incomplete gamma ufunc for the density and
scipy is not a runtime dependency, so those results equal the scalar path
exactly and are correct, but not fast.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any, Final, TypeAlias

from veridist.domain._numeric import is_real
from veridist.families.registry import FamilyId, FamilySpec, ParameterRole, Support

#: A scalar kernel evaluated element by element: ``(point, {name: value}) -> value``.
ScalarKernel: TypeAlias = Callable[[float, Mapping[str, float]], float]
#: An array kernel: broadcast float64 arrays in, one float64 array out.
ArrayKernel: TypeAlias = Callable[[Any, Mapping[str, Any]], Any]


def _numpy() -> Any:
    """Import numpy, and only numpy: called only when an array argument is actually seen."""
    return import_module("numpy")


def coerce(value: object, name: str) -> Any:
    """Return a Python ``float`` for a real scalar or a 0-d array, else a float64 ndarray.

    Only the numeric kind is checked here (integers and floats); booleans,
    complex numbers, strings and objects raise ``TypeError``.  Finiteness and
    range are the caller's concern.  An ``OverflowError`` from an oversized real
    becomes ``inf`` rather than an exception.

    :param value: the operand — a real scalar, a 0-d array, or an array of reals.
    :param name: the operand's name, used verbatim in the ``TypeError`` message.
    :returns: a Python ``float`` for scalar-like input, else a float64 ndarray
        (the input itself when it is already float64).
    :raises TypeError: when ``value`` is a bool, a complex, a string, an object,
        or any array whose dtype kind is not integer/unsigned/float.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._vectorized import coerce
        >>> coerce(1, "x")
        1.0
        >>> coerce(np.array([1.5]), "x").tolist()
        [1.5]
        >>> coerce(True, "x")
        Traceback (most recent call last):
            ...
        TypeError: x must be a real number or an array of real numbers
    """

    if is_real(value):
        try:
            return float(value)  # type: ignore[arg-type]
        except OverflowError:
            return float("inf")
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number or an array of real numbers")
    np = _numpy()
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real number or an array of real numbers")
    if array.ndim == 0:
        return float(array)
    return array.astype(np.float64, copy=False)


def _first_true(mask: Any) -> int:
    """The flat index of the first ``True`` of a boolean mask (``argmax`` of its flatten)."""
    return int(mask.reshape(-1).argmax())


def require_finite(array: Any, name: str) -> None:
    """Raise ``ValueError`` naming the first non-finite element of ``array``.

    :param array: a float64 ndarray of operands.
    :param name: the operand's name, used verbatim in the message.
    :returns: ``None`` when every element is finite.
    :raises ValueError: when any element is NaN or an infinity; the message names
        the first invalid flat index.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._vectorized import require_finite
        >>> require_finite(np.array([1.0, 2.0]), "x")
        >>> require_finite(np.array([1.0, np.inf]), "x")
        Traceback (most recent call last):
            ...
        ValueError: x must be finite (first invalid element at flat index 1)
    """

    np = _numpy()
    bad = ~np.isfinite(array)
    if bad.any():
        raise ValueError(
            f"{name} must be finite (first invalid element at flat index {_first_true(bad)})"
        )


def require_probability(array: Any, name: str) -> None:
    """Raise ``ValueError`` naming the first element outside the open interval (0, 1).

    :param array: a float64 ndarray of probabilities.
    :param name: the operand's name, used verbatim in the message.
    :returns: ``None`` when every element lies strictly between zero and one.
    :raises ValueError: when any element is ``<= 0`` or ``>= 1`` (or NaN); the
        message names the first invalid flat index.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._vectorized import require_probability
        >>> try:
        ...     require_probability(np.array([0.5, 1.5]), "q")
        ... except ValueError as error:
        ...     print(str(error).split(" (")[0])
        q must be strictly between zero and one
    """

    bad = ~((array > 0.0) & (array < 1.0))
    if bad.any():
        raise ValueError(
            f"{name} must be strictly between zero and one "
            f"(first invalid element at flat index {_first_true(bad)})"
        )


def validated_parameters(spec: FamilySpec, parameters: Mapping[str, object]) -> dict[str, Any]:
    """Validate the exact canonical parameter set; values are floats or float64 arrays.

    A scalar parameter is validated exactly as in the scalar operations.  An
    array parameter is validated element-wise, and the error names the
    parameter and the first invalid flat index of that array.

    :param spec: the family's :class:`~veridist.families.registry.FamilySpec`.
    :param parameters: the operand mapping; its keys must equal the canonical
        parameter tuple exactly (no extras, no omissions).
    :returns: dict mapping each canonical name to a validated ``float`` or
        float64 ndarray (arrays are checked finite, and positive where the
        parameter's role is ``ParameterRole.POSITIVE``).
    :raises TypeError: when the keys differ from the canonical tuple, or a scalar
        value is not a real number.
    :raises ValueError: when a scalar value fails its role (finite, positive) or
        an array element is non-finite or out of role; the message names the
        first invalid flat index.

    Example::

        >>> import numpy as np
        >>> from veridist.families.registry import FAMILY_REGISTRY, FamilyId
        >>> from veridist.statistics._vectorized import validated_parameters
        >>> spec = FAMILY_REGISTRY.lookup(FamilyId.EXPONENTIAL)
        >>> validated_parameters(spec, {"rate": 2.0})
        {'rate': 2.0}
        >>> validated_parameters(spec, {"rate": -1.0})
        Traceback (most recent call last):
            ...
        ValueError: rate must be positive
    """

    names = tuple(parameter.name for parameter in spec.parameters)
    if set(parameters) != set(names):
        raise TypeError("parameter keys must equal the canonical parameter tuple")
    validated: dict[str, Any] = {}
    for parameter in spec.parameters:
        value = coerce(parameters[parameter.name], parameter.name)
        if isinstance(value, float):
            validated[parameter.name] = parameter.validate(value)
            continue
        np = _numpy()
        bad = ~np.isfinite(value)
        if bad.any():
            raise ValueError(
                f"{parameter.name} must be finite "
                f"(first invalid element at flat index {_first_true(bad)})"
            )
        if parameter.role is ParameterRole.POSITIVE:
            bad = ~(value > 0.0)
            if bad.any():
                raise ValueError(
                    f"{parameter.name} must be positive "
                    f"(first invalid element at flat index {_first_true(bad)})"
                )
        validated[parameter.name] = value
    return validated


def is_scalar_call(point: object, parameters: Mapping[str, object]) -> bool:
    """Return whether every operand is a Python float (so the scalar path applies).

    :param point: the evaluation point operand.
    :param parameters: the canonical parameter mapping.
    :returns: ``True`` only when ``point`` and every parameter value is a Python
        ``float``; ints, numpy scalars and arrays all take the array path.

    Example::

        >>> from veridist.statistics._vectorized import is_scalar_call
        >>> is_scalar_call(1.0, {"rate": 2.0})
        True
        >>> is_scalar_call(1, {"rate": 2.0})
        False
    """

    return isinstance(point, float) and all(isinstance(v, float) for v in parameters.values())


def broadcast(point: Any, parameters: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Broadcast ``point`` and every parameter to one common shape (read-only views).

    :param point: the evaluation point operand (array-like).
    :param parameters: the canonical parameter mapping of array-like values.
    :returns: the pair ``(point, parameters)`` — the broadcast views, with every
        operand at the same shape and the parameter names preserved.
    :raises ValueError: when the operands cannot be broadcast together.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._vectorized import broadcast
        >>> point, params = broadcast(np.array([1.0, 2.0]), {"rate": 2.0})
        >>> point.tolist(), params["rate"].tolist()
        ([1.0, 2.0], [2.0, 2.0])
    """

    np = _numpy()
    names = tuple(parameters)
    try:
        arrays = np.broadcast_arrays(point, *(parameters[name] for name in names))
    except ValueError as error:
        raise ValueError("the point and the parameters cannot be broadcast together") from error
    return arrays[0], dict(zip(names, arrays[1:], strict=True))


def inside_support(support: Support, point: Any) -> Any:
    """Return the boolean mask of points inside ``support`` (mirrors ``FamilySpec.contains``).

    :param support: the family's support convention.
    :param point: a float64 ndarray of points.
    :returns: boolean ndarray — ``True`` where ``x`` lies in the support: every
        finite real for ``REAL_LINE``, ``x >= 0`` for ``NON_NEGATIVE``, ``x > 0``
        for ``POSITIVE``.

    Example::

        >>> import numpy as np
        >>> from veridist.families.registry import Support
        >>> from veridist.statistics._vectorized import inside_support
        >>> inside_support(Support.NON_NEGATIVE, np.array([-1.0, 0.0, 2.0])).tolist()
        [False, True, True]
    """

    np = _numpy()
    if support is Support.REAL_LINE:
        return np.ones(point.shape, dtype=bool)
    if support is Support.NON_NEGATIVE:
        return point >= 0.0
    return point > 0.0


def wrap_scalar(kernel: ScalarKernel, names: tuple[str, ...]) -> ArrayKernel:
    """Evaluate a scalar kernel over broadcast arrays; the results equal the scalar path exactly.

    The family kernels without a numpy-native form (normal, lognormal, gamma) are
    wrapped this way: ``numpy.frompyfunc`` maps the scalar kernel element by
    element, so every result is bit-for-bit the scalar kernel's value.

    :param kernel: the scalar kernel ``(point, {name: value}) -> value``.
    :param names: the canonical parameter names, in the order the wrapper feeds
        them positionally to the kernel.
    :returns: an :data:`ArrayKernel` over broadcast arrays.

    Example::

        >>> import numpy as np
        >>> from veridist.statistics._vectorized import wrap_scalar
        >>> kernel = wrap_scalar(lambda point, p: p["rate"] * point, ("rate",))
        >>> kernel(np.array([1.0, 2.0]), {"rate": np.array([2.0, 3.0])}).tolist()
        [2.0, 6.0]
    """

    def apply(point: Any, parameters: Mapping[str, Any]) -> Any:
        """Evaluate ``kernel`` element-wise over the broadcast operands."""
        np = _numpy()

        def element(value: float, *values: float) -> float:
            """One scalar element: ``kernel`` at the point and its parameters."""
            return kernel(value, dict(zip(names, values, strict=True)))

        ufunc = np.frompyfunc(element, 1 + len(names), 1)
        # The scalar kernels report an unrepresentable value themselves; the hardware
        # overflow flag their float arithmetic leaves behind is not a warning here.
        with np.errstate(all="ignore"):
            return ufunc(point, *(parameters[name] for name in names)).astype(np.float64)

    return apply


def finish_logpdf(spec: FamilySpec, point: Any, raw: Any) -> Any:
    """Apply the support convention to raw log-density values and reject unrepresentable ones.

    Points outside the support give ``-inf``.  A point inside the support whose
    value is not finite (an overflowing intermediate) raises ``ArithmeticError``
    naming the first such flat index, like the scalar operation.

    :param spec: the family's :class:`~veridist.families.registry.FamilySpec`.
    :param point: the (already broadcast) points.
    :param raw: the raw log-density values at those points.
    :returns: float64 ndarray — ``raw`` inside the support, ``-inf`` outside.
    :raises ArithmeticError: when a point inside the support has a non-finite raw
        value; the message names the family and the first such flat index.

    Example::

        >>> import numpy as np
        >>> from veridist.families.registry import FAMILY_REGISTRY, FamilyId
        >>> from veridist.statistics._vectorized import finish_logpdf
        >>> spec = FAMILY_REGISTRY.lookup(FamilyId.EXPONENTIAL)
        >>> finish_logpdf(spec, np.array([-1.0, 1.0]), np.array([-0.5, -2.0])).tolist()
        [-inf, -2.0]
    """

    np = _numpy()
    inside = inside_support(spec.support, point)
    bad = inside & ~np.isfinite(raw)
    if bad.any():
        raise ArithmeticError(
            f"the {spec.id.value} log-density is not representable "
            f"(first such element at flat index {_first_true(bad)})"
        )
    return np.where(inside, raw, -np.inf)


# --- numpy-native kernels -------------------------------------------------
# Each mirrors the formula of the scalar kernel of the same name in
# ``distributions`` / ``log_density``; they are evaluated under
# ``numpy.errstate(all="ignore")`` by ``evaluate_native``.


_LOG_TWO: Final = math.log(2.0)


def _exponential_logpdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The exponential log-density ``log(rate) - rate * x`` (support handled by the caller)."""
    np = _numpy()
    return np.log(p["rate"]) - p["rate"] * x


def _weibull_min_logpdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The Weibull-minimum log-density of ``x`` at ``(shape, scale)``.

    ``log(shape / scale) + (shape - 1) log(x / scale) - (x / scale) ** shape``, with
    ``log(x / scale)`` the exact near-scale difference where it is exact
    (Sterbenz) and the ``frexp`` split elsewhere; ``expm1``/``log1p`` carry the
    terms near the mode and the direct form far from it, mirroring the scalar
    kernel bit for bit.
    """
    np = _numpy()
    shape, scale = p["shape"], p["scale"]
    # ``(x - scale) / scale`` is exact in the numerator for ``scale/2 <= x <= 2*scale``
    # (Sterbenz), which covers the ``|delta| <= 0.5`` branch that uses it.
    delta = (x - scale) / scale
    # Far from one the binary exponents are split off first (like the scalar kernel), so no
    # ``log(x) - log(scale)`` cancellation of two large logarithms is left and a subnormal
    # ``x`` keeps its exact mantissa.
    x_mantissa, x_exponent = np.frexp(x)
    scale_mantissa, scale_exponent = np.frexp(scale)
    far_ratio = np.log(x_mantissa / scale_mantissa) + (x_exponent - scale_exponent) * _LOG_TWO
    log_ratio = np.where(np.abs(delta) <= 0.5, np.log1p(delta), far_ratio)
    exponent = shape * log_ratio
    near = np.log(shape) - np.log(scale) - 1.0 - log_ratio - (np.expm1(exponent) - exponent)
    far = np.log(shape) - np.log(scale) + (shape - 1.0) * log_ratio - np.exp(exponent)
    return np.where(np.abs(exponent) <= 0.5, near, far)


_SPLITTER: Final = 134217729.0  # 2**27 + 1, Veltkamp's splitter for binary64


def _two_product(a: Any, b: Any) -> tuple[Any, Any]:
    """Return ``(p, e)`` with ``p = fl(a * b)`` and ``a * b = p + e`` exactly (Dekker)."""

    p = a * b
    c = _SPLITTER * a
    a_high = c - (c - a)
    a_low = a - a_high
    c = _SPLITTER * b
    b_high = c - (c - b)
    b_low = b - b_high
    return p, ((a_high * b_high - p) + a_high * b_low + a_low * b_high) + a_low * b_low


def _scaled_difference(x: Any, location: Any, scale: Any) -> Any:
    """Return ``(x - location) / scale`` rounded once, like the scalar kernel's exact quotient.

    ``x - location`` and the quotient's remainder are carried through error-free
    transforms, so the result is the correctly rounded quotient of the exact
    difference rather than the twice-rounded ``(x - location) / scale``; the
    right tail of the Gumbel log-density is sensitive to that last bit.  Where an
    intermediate overflows the correction is dropped and the plain quotient stays.
    """

    np = _numpy()
    difference = x - location
    virtual = difference - x
    error = (x - (difference - virtual)) + (-location - virtual)
    quotient = difference / scale
    product, product_error = _two_product(quotient, scale)
    correction = (((difference - product) - product_error) + error) / scale
    return quotient + np.where(np.isfinite(correction), correction, 0.0)


def _gumbel_right_logpdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The right-Gumbel log-density ``-log(scale) - z - exp(-z)`` at ``z = (x - location) / scale``.

    ``z`` is the correctly rounded scaled difference (:func:`_scaled_difference`),
    which the right tail is sensitive to in its last bit; ``expm1`` carries the
    terms near ``z = 0`` and the direct form far from it.
    """
    np = _numpy()
    scale = p["scale"]
    z = _scaled_difference(x, p["location"], scale)
    near = -np.log(scale) - 1.0 - (z + np.expm1(-z))
    far = -np.log(scale) - z - np.exp(-z)
    return np.where(np.abs(z) <= 0.5, near, far)


def _exponential_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The exponential cdf ``1 - exp(-rate * x)``, as ``-expm1(-rate * x)`` and clipped to
    zero below the support."""
    np = _numpy()
    return np.where(x < 0.0, 0.0, -np.expm1(-p["rate"] * x))


def _exponential_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The exponential survival ``exp(-rate * x)``, clipped to one below the support."""
    np = _numpy()
    return np.where(x < 0.0, 1.0, np.exp(-p["rate"] * x))


def _weibull_min_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The Weibull-minimum cdf ``1 - exp(-(x / scale) ** shape)``, as ``-expm1(...)`` and
    zero at ``x <= 0``."""
    np = _numpy()
    return np.where(x <= 0.0, 0.0, -np.expm1(-((x / p["scale"]) ** p["shape"])))


def _weibull_min_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The Weibull-minimum survival ``exp(-(x / scale) ** shape)``, one at ``x <= 0``."""
    np = _numpy()
    return np.where(x <= 0.0, 1.0, np.exp(-((x / p["scale"]) ** p["shape"])))


def _gumbel_right_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The right-Gumbel cdf ``exp(-exp(-(x - location) / scale))``."""
    np = _numpy()
    return np.exp(-np.exp(-(x - p["location"]) / p["scale"]))


def _gumbel_right_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The right-Gumbel survival ``1 - exp(-exp(-(x - location) / scale))``, as ``-expm1(...)``."""
    np = _numpy()
    return -np.expm1(-np.exp(-(x - p["location"]) / p["scale"]))


def _exponential_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The exponential quantile ``-log1p(-q) / rate`` at probability ``q``."""
    np = _numpy()
    return -np.log1p(-q) / p["rate"]


def _weibull_min_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The Weibull-minimum quantile ``scale * (-log1p(-q)) ** (1 / shape)`` at ``q``."""
    np = _numpy()
    return p["scale"] * (-np.log1p(-q)) ** (1.0 / p["shape"])


def _gumbel_right_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The right-Gumbel quantile ``location - scale * log(-log(q))`` at ``q``."""
    np = _numpy()
    return p["location"] - p["scale"] * np.log(-np.log(q))


# --- vectorized kernels for the normal, lognormal and gamma families --------
# ADR-0025 (issue #132).  These kernels implement the same algorithms as the
# scalar kernels in ``distributions`` — the same Acklam-plus-Newton quantile
# method, the same power-series and modified-Lentz continued-fraction
# recurrences with the same iteration budgets and convergence criteria, the
# same bracket-and-bisect quantile method — so every result stays within the
# native-family ulp budget of the scalar reference.  ``erfc`` and ``lgamma``
# have no numpy ufunc and are mapped to the C library functions the scalar
# kernels call (bit for bit); ``exp``/``log``/``log1p`` are numpy ufuncs whose
# last-bit platform differences the equivalence tests bound.  The constants
# below mirror ``distributions``; a unit test pins the two copies equal.


_SQRT_TWO: Final = math.sqrt(2.0)
_SQRT_TWO_PI: Final = math.sqrt(2.0 * 3.141592653589793)

_GAMMA_FPMIN: Final = 1e-300
_GAMMA_EPS: Final = 2e-16
_GAMMA_MAXIT: Final = 512
_BRACKET_MAXIT: Final = 2048
_BISECT_ITERS: Final = 200
_STABLE_PREFACTOR_SHAPE: Final = 512.0
_TINY_POSITIVE: Final = 5e-324  # smallest positive (subnormal) built-in float

# Acklam's inverse-normal rational-approximation coefficients (central branch,
# lower tail, upper tail); the scalar ``_normal_ppf`` mirrors them from
# ``distributions``, where a unit test pins the two copies equal.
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


def _mapped(func: Callable[[float], float], array: Any) -> Any:
    """Map a scalar C math function over a float64 array element by element.

    The result is bit for bit what the scalar path computes with the same
    function, because it is the same C call on the same doubles.  ADR-0025
    uses it for every transcendental the scalar kernels call (``erfc``,
    ``lgamma``, ``log``, ``exp``, ``log1p``): numpy's ufuncs may differ from
    the C library's in the last bit between platforms, and the mapping makes
    the array result identical by construction.  Only exactly rounded IEEE
    operations (``sqrt``, ``+``, ``-``, ``*``, ``/``) stay numpy ufuncs.

    :param func: a one-argument scalar float function (``math.erfc`` et al.).
    :param array: a float64 ndarray of any shape.
    :returns: a float64 ndarray of the same shape.
    """

    np = _numpy()
    flat = np.asarray(array, dtype=np.float64).ravel()
    mapped = np.fromiter(map(func, flat.tolist()), dtype=np.float64, count=flat.size)
    return mapped.reshape(np.shape(array))


def _normal_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The normal CDF ``0.5 * erfc(-(x - mu) / (sigma * sqrt(2)))``, erfc mapped.

    The arithmetic around ``erfc`` is exactly rounded IEEE 754 and ``erfc`` is
    the scalar kernel's own C function, so the array result is bit for bit the
    scalar kernel's value.
    """

    z = -(x - p["mu"]) / (p["sigma"] * _SQRT_TWO)
    return 0.5 * _mapped(math.erfc, z)


def _normal_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The normal survival ``0.5 * erfc((x - mu) / (sigma * sqrt(2)))``, erfc mapped.

    Bit for bit the scalar kernel's value, as in :func:`_normal_cdf`.
    """

    z = (x - p["mu"]) / (p["sigma"] * _SQRT_TWO)
    return 0.5 * _mapped(math.erfc, z)


def _horner(coeffs: tuple[float, ...], x: Any) -> Any:
    """Evaluate a polynomial by Horner's rule in the scalar kernels' nesting order.

    ``((c0*x + c1)*x + c2) ...`` is exactly this loop, so the array result
    performs the scalar polynomial's operations in the same order.
    """

    result = coeffs[0]
    for coefficient in coeffs[1:]:
        result = result * x + coefficient
    return result


def _normal_ppf_std(q: Any) -> Any:
    """The standard-normal quantile: Acklam's approximation plus two Newton steps.

    The vectorized mirror of the scalar ``_normal_ppf``: the same three
    branches with the same polynomials in the same order, the same Newton
    refinement, and the same zero-density guard (an element whose density
    underflows to zero keeps its approximation, exactly where the scalar
    ``break`` leaves it).  Every transcendental (``erfc``, ``log``,
    ``log1p``, ``exp``) is mapped to the scalar kernel's C function, so the
    result is bit for bit the scalar kernel's value; ``sqrt`` is correctly
    rounded in IEEE 754 and stays a numpy ufunc.
    """

    np = _numpy()
    lower_edge = 0.02425
    upper_edge = 1.0 - lower_edge
    lower_tail = q < lower_edge
    upper_tail = q > upper_edge
    # Every branch formula is defined on the whole open interval (0, 1), so
    # each is evaluated everywhere and selected by mask — the selected value
    # uses exactly the scalar branch's operations.
    q_low = np.sqrt(-2.0 * _mapped(math.log, q))
    num_low = _horner(_ACKLAM_C, q_low)
    den_low = _horner((*_ACKLAM_D, 1.0), q_low)
    result_low = num_low / den_low
    q_high = np.sqrt(-2.0 * _mapped(math.log1p, -q))
    num_high = _horner(_ACKLAM_C, q_high)
    den_high = _horner((*_ACKLAM_D, 1.0), q_high)
    result_high = -num_high / den_high
    q_central = q - 0.5
    r = q_central * q_central
    num_central = _horner(_ACKLAM_A, r)
    den_central = _horner((*_ACKLAM_B, 1.0), r)
    result_central = num_central * q_central / den_central
    result = np.where(lower_tail, result_low, np.where(upper_tail, result_high, result_central))
    for _ in range(2):
        error = 0.5 * _mapped(math.erfc, -result / _SQRT_TWO) - q
        density = _mapped(math.exp, -(result * result) / 2.0) / _SQRT_TWO_PI
        step = density > 0.0  # the scalar's zero-density break, frozen per element
        # The zero-density elements keep their approximation; the division the
        # masked branch computes for them is discarded (its warning is
        # silenced by the caller's errstate), exactly as the scalar break.
        result = np.where(step, result - error / density, result)
    return result


def _normal_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The normal quantile ``mu + sigma * Phi^{-1}(q)`` at probability ``q``."""
    return p["mu"] + p["sigma"] * _normal_ppf_std(q)


def _lognormal_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The lognormal CDF: the normal CDF at ``log(x)``, ``0`` at or below zero."""
    np = _numpy()
    positive = x > 0.0
    log_x = _mapped(math.log, np.where(positive, x, 1.0))
    z = -(log_x - p["mu_log"]) / (p["sigma_log"] * _SQRT_TWO)
    return np.where(positive, 0.5 * _mapped(math.erfc, z), 0.0)


def _lognormal_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The lognormal survival: the normal survival at ``log(x)``, ``1`` at or below zero."""
    np = _numpy()
    positive = x > 0.0
    log_x = _mapped(math.log, np.where(positive, x, 1.0))
    z = (log_x - p["mu_log"]) / (p["sigma_log"] * _SQRT_TWO)
    return np.where(positive, 0.5 * _mapped(math.erfc, z), 1.0)


def _exp_or_inf(value: float) -> float:
    """``math.exp`` saturating to ``inf`` on overflow, like the scalar helper.

    The scalar ``_exp_or_inf`` turns the ``OverflowError`` of an overflowing
    quantile into ``inf``; the mapped element function reproduces that so the
    array result is bit for bit the scalar kernel's value.
    """

    try:
        return math.exp(value)
    except OverflowError:
        return float("inf")


def _lgamma_of(shape: Any) -> Any:
    """``lgamma(shape)`` for the direct-prefactor elements; a safe dummy elsewhere.

    Shapes at or above ``_STABLE_PREFACTOR_SHAPE`` take the scalar fallback's
    deviance form, which never calls ``lgamma``; mapping ``lgamma`` there
    would raise ``OverflowError`` for shapes the scalar kernel handles fine,
    so those elements get ``lgamma(1.0) = 0.0``, which no branch reads.
    """

    np = _numpy()
    return _mapped(math.lgamma, np.where(shape < _STABLE_PREFACTOR_SHAPE, shape, 1.0))


def _lognormal_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The lognormal quantile ``exp(mu_log + sigma_log * Phi^{-1}(q))`` at ``q``.

    The mapped exponential saturates to ``inf`` on overflow exactly where the
    scalar ``_exp_or_inf`` turns the ``OverflowError`` into ``inf``.
    """
    return _mapped(_exp_or_inf, p["mu_log"] + p["sigma_log"] * _normal_ppf_std(q))


def _regularized_gamma_pq(
    shape: Any, value: Any, lgamma_shape: Any | None = None
) -> tuple[Any, Any]:
    """The regularized lower/upper incomplete gamma ratios ``(P, Q)``, array-wide.

    The vectorized mirror of the scalar ``_regularized_gamma_pq``: the
    convergent power series where ``value < shape + 1``, the modified-Lentz
    continued fraction elsewhere, the same iteration budgets, convergence
    criteria and clamping.  An element that converges freezes at its
    convergence value exactly where the scalar ``break`` leaves it; an element
    that exhausts its budget raises the scalar's own ``ArithmeticError``.
    Every transcendental (``log``, ``exp``, ``lgamma``) is the scalar kernel's
    own mapped C function, so the ratios are bit for bit the scalar kernel's
    values.  Elements with ``shape >= _STABLE_PREFACTOR_SHAPE`` take no branch
    here and fall back to the scalar kernel element by element (imported
    lazily: ``distributions`` imports this module).  ``lgamma_shape`` carries
    precomputed per-element ``lgamma(shape)`` for callers that hold the shape
    fixed across many evaluations (the quantile bisection); ``None`` maps
    ``math.lgamma`` over the direct-prefactor shapes.
    """

    np = _numpy()
    direct = shape < _STABLE_PREFACTOR_SHAPE
    if lgamma_shape is None:
        lgamma_shape = _lgamma_of(shape)
    P = np.zeros_like(value)  # value <= 0: the scalar returns (0.0, 1.0)
    Q = np.ones_like(value)
    positive = value > 0.0
    series = direct & positive & (value < shape + 1.0)
    continued_fraction = direct & positive & ~series
    # The prefactor the scalar builds from (-value, shape*log(value), -lgamma(shape)),
    # summed left to right below the stable-shape threshold; larger shapes fall back.
    # ``math.log`` and ``math.exp`` run only on the branch elements: the scalar
    # kernel evaluates them only inside the series/continued-fraction branches,
    # whose prefactor is the log of a density prefactor and stays below zero,
    # so the mapped exponentiation can never see an overflowing argument.
    branch = series | continued_fraction
    log_value = np.zeros_like(value)
    log_value[branch] = _mapped(math.log, value[branch])
    prefactor = (-value + shape * log_value) - lgamma_shape
    exp_prefactor = np.zeros_like(value)
    exp_prefactor[branch] = _mapped(math.exp, prefactor[branch])
    if series.any():
        term = np.where(series, 1.0 / shape, 0.0)
        total = term.copy()
        current = np.where(series, shape, 1.0)
        active = series.copy()
        for _ in range(_GAMMA_MAXIT):
            current = current + 1.0
            term_new = term * (value / current)
            total_new = total + term_new
            converged = active & (np.abs(term_new) <= np.abs(total_new) * _GAMMA_EPS)
            # The scalar applies the iteration's update before its convergence
            # break, so the converged value includes this iteration's term.
            term = np.where(active, term_new, term)
            total = np.where(active, total_new, total)
            active = active & ~converged
            if not active.any():
                break
        else:
            raise ArithmeticError("gamma series expansion failed to converge")
        lower = np.where(total * exp_prefactor < 1.0, total * exp_prefactor, 1.0)
        P = np.where(series, lower, P)
        Q = np.where(series, 1.0 - lower, Q)
    if continued_fraction.any():
        b = np.where(continued_fraction, value + 1.0 - shape, 0.0)
        c = np.full_like(value, 1.0 / _GAMMA_FPMIN)
        d = np.where(continued_fraction, 1.0 / np.where(continued_fraction, b, 1.0), 1.0)
        h = d.copy()
        active = continued_fraction.copy()
        for index in range(1, _GAMMA_MAXIT + 1):
            coefficient = -index * (index - shape)
            b = b + 2.0
            d = coefficient * d + b
            d = np.where(np.abs(d) < _GAMMA_FPMIN, np.copysign(_GAMMA_FPMIN, d), d)
            c = b + coefficient / c
            c = np.where(np.abs(c) < _GAMMA_FPMIN, np.copysign(_GAMMA_FPMIN, c), c)
            d = 1.0 / d
            delta = d * c
            h_new = h * delta
            converged = active & (np.abs(delta - 1.0) <= _GAMMA_EPS)
            h = np.where(active, h_new, h)
            active = active & ~converged
            if not active.any():
                break
        else:
            raise ArithmeticError("gamma continued fraction failed to converge")
        upper = exp_prefactor * h
        upper = np.where(upper < 1.0, upper, 1.0)
        upper = np.where(upper > 0.0, upper, 0.0)
        P = np.where(continued_fraction, 1.0 - upper, P)
        Q = np.where(continued_fraction, upper, Q)
    large = ~direct
    if large.any():
        # Lazy import: ``distributions`` imports this module at load time.
        from veridist.statistics import distributions as _distributions

        flat_p = P.ravel().copy()
        flat_q = Q.ravel().copy()
        flat_shape = shape.ravel()
        flat_value = value.ravel()
        for flat_index in np.flatnonzero(large.ravel()).tolist():
            scalar_p, scalar_q = _distributions._regularized_gamma_pq(
                float(flat_shape[flat_index]), float(flat_value[flat_index])
            )
            flat_p[flat_index] = scalar_p
            flat_q[flat_index] = scalar_q
        P = flat_p.reshape(P.shape)
        Q = flat_q.reshape(Q.shape)
    return P, Q


def _gamma_cdf(x: Any, p: Mapping[str, Any]) -> Any:
    """The gamma CDF: the regularized lower incomplete ratio ``P(shape, x/scale)``."""
    return _regularized_gamma_pq(p["shape"], x / p["scale"])[0]


def _gamma_sf(x: Any, p: Mapping[str, Any]) -> Any:
    """The gamma survival: the regularized upper incomplete ratio ``Q(shape, x/scale)``."""
    return _regularized_gamma_pq(p["shape"], x / p["scale"])[1]


def _gamma_ppf(q: Any, p: Mapping[str, Any]) -> Any:
    """The gamma quantile: bracket expansion plus the fixed log-domain bisection.

    The vectorized mirror of the scalar ``_inverse_by_bisection`` driven by the
    gamma CDF and survival: the same zero-quantile test at the smallest
    subnormal, the same doubling bracket budget, and the same fixed bisection
    count with the survival-function comparison above one half.  ``lgamma(shape)``
    is mapped once per element because the shape is fixed across the bisection.
    """

    np = _numpy()
    shape = p["shape"]
    scale = p["scale"]
    lgamma_shape = _lgamma_of(shape)
    broadcast_shape = np.shape(q)
    # The zero-quantile test: the CDF at the smallest subnormal already reaches q.
    at_tiny = _regularized_gamma_pq(shape, _TINY_POSITIVE / scale, lgamma_shape)[0]
    zero = at_tiny >= q
    # The bracket: double until the CDF reaches q, freezing bracketed elements.
    # The doubling skips the elements bracketed by this very iteration, exactly
    # where the scalar kernel's ``break`` precedes its ``upper *= 2.0``.
    upper = np.ones(broadcast_shape)
    unbracketed = ~zero
    for _ in range(_BRACKET_MAXIT):
        p_upper = _regularized_gamma_pq(shape, upper / scale, lgamma_shape)[0]
        still = unbracketed & (p_upper < q)
        upper = np.where(still, upper * 2.0, upper)
        unbracketed = still
        if not unbracketed.any():
            break
    else:
        raise ArithmeticError("unable to bracket distribution quantile")
    # The fixed bisection count, in the log domain, on the complement branch above 1/2.
    lower = np.full(broadcast_shape, _TINY_POSITIVE)
    complement = 1.0 - q
    use_survival = q > 0.5
    for _ in range(_BISECT_ITERS):
        # The scalar's midpoint formula with the same mapped C functions: the
        # bisection comparisons are sensitive to a last-bit difference in the
        # CDF, so the midpoint sequence must be bit for bit the scalar's.
        midpoint = _mapped(
            math.exp, 0.5 * (_mapped(math.log, lower) + _mapped(math.log, upper))
        )
        p_mid, q_mid = _regularized_gamma_pq(shape, midpoint / scale, lgamma_shape)
        take_lower = np.where(use_survival, q_mid > complement, p_mid < q)
        lower = np.where(take_lower, midpoint, lower)
        upper = np.where(take_lower, upper, midpoint)
    result = (lower + upper) / 2.0
    return np.where(zero, 0.0, result)


NATIVE_LOGPDF: Final[Mapping[FamilyId, ArrayKernel]] = {
    FamilyId.EXPONENTIAL: _exponential_logpdf,
    FamilyId.WEIBULL_MIN: _weibull_min_logpdf,
    FamilyId.GUMBEL_RIGHT: _gumbel_right_logpdf,
}
NATIVE_CDF: Final[Mapping[FamilyId, ArrayKernel]] = {
    FamilyId.EXPONENTIAL: _exponential_cdf,
    FamilyId.WEIBULL_MIN: _weibull_min_cdf,
    FamilyId.GUMBEL_RIGHT: _gumbel_right_cdf,
    FamilyId.NORMAL: _normal_cdf,
    FamilyId.LOGNORMAL: _lognormal_cdf,
    FamilyId.GAMMA: _gamma_cdf,
}
NATIVE_SF: Final[Mapping[FamilyId, ArrayKernel]] = {
    FamilyId.EXPONENTIAL: _exponential_sf,
    FamilyId.WEIBULL_MIN: _weibull_min_sf,
    FamilyId.GUMBEL_RIGHT: _gumbel_right_sf,
    FamilyId.NORMAL: _normal_sf,
    FamilyId.LOGNORMAL: _lognormal_sf,
    FamilyId.GAMMA: _gamma_sf,
}
NATIVE_PPF: Final[Mapping[FamilyId, ArrayKernel]] = {
    FamilyId.EXPONENTIAL: _exponential_ppf,
    FamilyId.WEIBULL_MIN: _weibull_min_ppf,
    FamilyId.GUMBEL_RIGHT: _gumbel_right_ppf,
    FamilyId.NORMAL: _normal_ppf,
    FamilyId.LOGNORMAL: _lognormal_ppf,
    FamilyId.GAMMA: _gamma_ppf,
}
#: The families with at least one numpy-native kernel.  A family in this set runs
#: every operation through ``evaluate_native``; its ``logpdf`` (when not itself
#: native) is still the wrapped scalar kernel, whose float64 result passes through
#: unchanged.
NATIVE_FAMILIES: Final = (
    frozenset(NATIVE_LOGPDF)
    | frozenset(NATIVE_CDF)
    | frozenset(NATIVE_SF)
    | frozenset(NATIVE_PPF)
)


def evaluate_native(kernel: ArrayKernel, point: Any, parameters: Mapping[str, Any]) -> Any:
    """Run a numpy-native kernel with floating-point warnings silenced.

    Overflow and underflow are the legitimate limits of these formulas (a CDF
    saturating at 1, a density underflowing to 0), so they are not warnings;
    values that are not representable are detected from the result instead.
    """

    np = _numpy()
    with np.errstate(all="ignore"):
        return np.asarray(kernel(point, parameters), dtype=np.float64)


__all__ = [
    "NATIVE_CDF",
    "NATIVE_FAMILIES",
    "NATIVE_LOGPDF",
    "NATIVE_PPF",
    "NATIVE_SF",
    "ArrayKernel",
    "ScalarKernel",
    "broadcast",
    "coerce",
    "evaluate_native",
    "finish_logpdf",
    "inside_support",
    "is_scalar_call",
    "require_finite",
    "require_probability",
    "validated_parameters",
    "wrap_scalar",
]
