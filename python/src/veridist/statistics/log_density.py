"""Finite scalar log-density evaluation for the closed family registry.

One family, one observation, one value: :func:`evaluate_log_density` is the
typed, non-raising boundary — data-domain and binary64 failures come back as
:class:`LogDensityFailure` codes carrying no raw value, never as exceptions —
while the raising scalar surface lives in :mod:`veridist.statistics.distributions`.
Every kernel works in the log domain with exact-binary ratio arithmetic, so no
probability is formed and then logged, and an underflowing probability cannot
silently turn a finite term into ``-inf``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import StrEnum
from math import exp, expm1, frexp, fsum, isfinite, lgamma, log, log1p, pi, ulp
from types import MappingProxyType
from typing import Final, TypeAlias, cast

from veridist.domain._numeric import is_real
from veridist.families.registry import FAMILY_REGISTRY, FamilyId, FamilySpec, Operation


class LogDensityErrorCode(StrEnum):
    """Closed, locale-neutral scalar evaluation failure codes.

    Every scalar evaluation failure carries exactly one of these codes, and no
    failure ever carries a raw observation value:

    * ``nonfinite_observation``: the observation was not a finite real number
      (NaN, an infinity, a non-real or unconvertible value);
    * ``support_violation``: the observation lay outside the family's support;
    * ``nonfinite_log_density``: the evaluator produced a non-finite value that
      is not a documented underflow (NaN, +inf, or an unconverged expansion);
    * ``numerical_overflow``: a required intermediate (or the final
      conversion) is beyond what binary64 can hold.
    """

    NONFINITE_OBSERVATION = "nonfinite_observation"
    SUPPORT_VIOLATION = "support_violation"
    NONFINITE_LOG_DENSITY = "nonfinite_log_density"
    NUMERICAL_OVERFLOW = "numerical_overflow"


@dataclass(frozen=True, slots=True)
class LogDensitySuccess:
    """A finite log-density with no retained observation or parameter values.

    The evaluation boundary constructs it only from a finite built-in ``float``;
    nothing else is stored, so the value is safe to log, serialize or compare.
    Equality and ordering compare the family and the value only.

    :raises TypeError: when ``family`` is not a
        :class:`~veridist.families.registry.FamilyId` member.
    :raises ValueError: when ``log_density`` is not a finite built-in ``float``.
    """

    family: FamilyId
    log_density: float

    def __post_init__(self) -> None:
        """Refuse anything but a ``FamilyId`` and a finite built-in ``float``."""

        if type(self.family) is not FamilyId:
            raise TypeError("family must be a FamilyId")
        if type(self.log_density) is not float or not isfinite(self.log_density):
            raise ValueError("log_density must be a finite built-in float")

    def to_json(self) -> str:
        """Serialize the safe success surface deterministically.

        The keys are ``family``, ``log_density`` and ``outcome`` (always
        ``"success"``), emitted with sorted keys and no whitespace, so equal
        values give byte-identical output and ``allow_nan=False`` makes a
        non-finite serialization impossible by construction.

        :returns: the canonical JSON text.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_density import LogDensitySuccess
            >>> LogDensitySuccess(FamilyId.NORMAL, 0.0).to_json()
            '{"family":"normal","log_density":0.0,"outcome":"success"}'
        """

        return json.dumps(
            {"family": self.family.value, "log_density": self.log_density, "outcome": "success"},
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )


@dataclass(frozen=True, slots=True)
class LogDensityFailure:
    """A typed failure that deliberately contains no raw input data.

    Only the family and the closed :class:`LogDensityErrorCode` are retained —
    never the observation, never the parameters — so the value is safe to log
    or serialize.

    :raises TypeError: when ``family`` is not a
        :class:`~veridist.families.registry.FamilyId` member or ``code`` is not
        a :class:`LogDensityErrorCode`.
    """

    family: FamilyId
    code: LogDensityErrorCode

    def __post_init__(self) -> None:
        """Refuse anything but a ``FamilyId`` and a ``LogDensityErrorCode``."""

        if type(self.family) is not FamilyId:
            raise TypeError("family must be a FamilyId")
        if type(self.code) is not LogDensityErrorCode:
            raise TypeError("code must be a LogDensityErrorCode")

    def to_json(self) -> str:
        """Serialize only the stable failure identity deterministically.

        The keys are ``code``, ``family`` and ``outcome`` (always ``"failure"``),
        emitted with sorted keys and no whitespace; no observation value can
        appear because none is retained.

        :returns: the canonical JSON text.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_density import (
            ...     LogDensityErrorCode,
            ...     LogDensityFailure,
            ... )
            >>> LogDensityFailure(
            ...     FamilyId.GAMMA, LogDensityErrorCode.SUPPORT_VIOLATION
            ... ).to_json()
            '{"code":"support_violation","family":"gamma","outcome":"failure"}'
        """

        return json.dumps(
            {"code": self.code.value, "family": self.family.value, "outcome": "failure"},
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )


LogDensityResult: TypeAlias = LogDensitySuccess | LogDensityFailure
_Evaluator: TypeAlias = Callable[[float, Mapping[str, float]], float]
_LOG_SQRT_TWO_PI: Final = 0.5 * log(2.0 * pi)
_LOG_TWO: Final = log(2.0)


class _NumericalOverflow(Exception):
    """Internal signal for a non-representable required intermediate.

    Raised by the exact-ratio helpers and the finite-intermediate gates and
    caught at the evaluation boundaries, which turn it into the typed
    ``numerical_overflow`` failure code; it never escapes the public API.
    """


def evaluate_log_density(
    family: FamilyId, observation: object, /, **parameters: object
) -> LogDensityResult:
    """Evaluate one exact-observation log-density under closed metadata contracts.

    The family's support gate and every canonical-parameter validation run
    before any arithmetic.  Data-domain and binary64 numerical failures are
    returned as typed, locale-neutral :class:`LogDensityFailure` values
    carrying only a :class:`LogDensityErrorCode`; programmer misuse of family
    identity or canonical parameter names raises instead.

    :param family: the :class:`~veridist.families.registry.FamilyId` member;
        anything else raises ``TypeError``.
    :param observation: the exact observation, any object; a finite real
        (Python or numpy scalar, ``bool`` refused) evaluates, anything else
        becomes the typed ``nonfinite_observation`` failure.
    :param parameters: the family's canonical parameters as keyword arguments,
        validated by the registry before evaluation.
    :returns: a :class:`LogDensitySuccess` holding the finite log-density, or
        a :class:`LogDensityFailure` holding one closed code.
    :raises TypeError: when ``family`` is not a ``FamilyId``.
    :raises ValueError: when a canonical parameter is invalid (unknown name,
        non-numeric, or outside its declared range).

    Example::

        >>> from veridist.families.registry import FamilyId
        >>> from veridist.statistics.log_density import evaluate_log_density
        >>> result = evaluate_log_density(FamilyId.NORMAL, 0.0, mu=0.0, sigma=1.0)
        >>> round(result.log_density, 6)
        -0.918939
        >>> evaluate_log_density(
        ...     FamilyId.GAMMA, -1.0, shape=2.0, scale=1.0
        ... ).code.value
        'support_violation'
        >>> evaluate_log_density(
        ...     FamilyId.NORMAL, 1e200, mu=0.0, sigma=1.0
        ... ).code.value
        'numerical_overflow'
    """

    if type(family) is not FamilyId:
        raise TypeError("family must be a FamilyId")
    specification = FAMILY_REGISTRY.families[family]
    validated = specification.validate_parameters(**parameters)
    return _evaluate_validated_log_density(family, validated, observation)


def _evaluate_validated_log_density(
    family: FamilyId, parameters: Mapping[str, float], observation: object
) -> LogDensityResult:
    """Evaluate with registry-validated canonical parameters owned by a caller.

    This internal seam deliberately accepts only the mapping returned by the
    immutable registry validation boundary.  It is used by streaming reduction
    to validate parameters once per operation, rather than once per scalar.

    :param family: the family whose kernel runs.
    :param parameters: the canonical parameters, already validated and owned
        by the caller; never re-validated here.
    :param observation: the exact observation, any object; a non-finite real
        becomes the typed ``nonfinite_observation`` failure.
    :returns: a :class:`LogDensityResult` — success with the finite value, or
        a failure with one :class:`LogDensityErrorCode`.
    """

    specification = FAMILY_REGISTRY.families[family]
    numeric_observation = _validate_observation(observation)
    if numeric_observation is None:
        return LogDensityFailure(family, LogDensityErrorCode.NONFINITE_OBSERVATION)
    if not specification.contains(numeric_observation):
        return LogDensityFailure(family, LogDensityErrorCode.SUPPORT_VIOLATION)
    try:
        candidate = _DISPATCH[family](numeric_observation, parameters)
    except (OverflowError, _NumericalOverflow):
        return LogDensityFailure(family, LogDensityErrorCode.NUMERICAL_OVERFLOW)
    except ValueError:
        return LogDensityFailure(family, LogDensityErrorCode.NONFINITE_LOG_DENSITY)
    if not isfinite(candidate):
        return LogDensityFailure(family, LogDensityErrorCode.NONFINITE_LOG_DENSITY)
    return LogDensitySuccess(family, candidate)


def _validate_observation(observation: object) -> float | None:
    """Return the observation as a finite built-in ``float``, or ``None``.

    ``None`` is the refusal signal for every non-real, unconvertible or
    non-finite observation; the caller turns it into the typed
    ``nonfinite_observation`` failure without naming the value.

    :param observation: any object.
    :returns: the finite ``float`` form, or ``None`` when refused.
    """

    if not is_real(observation):
        return None
    try:
        numeric = float(cast(float, observation))
    except OverflowError:
        return None
    return numeric if isfinite(numeric) else None


def _normal(observation: float, parameters: Mapping[str, float]) -> float:
    """Log-density of the normal family: ``-log(sigma*sqrt(2*pi)) - z**2/2``.

    ``z`` is the exact-binary scaled difference ``(x - mu) / sigma`` from
    :func:`_scaled_difference`, so the subtraction ``x - mu`` of two large
    near-equal values keeps its exact binary64 digits.  The quadratic is gated
    by :func:`_finite_intermediate`, which turns an overflowing intermediate
    into :class:`_NumericalOverflow` (the typed ``numerical_overflow`` code).
    """

    z = _scaled_difference(observation, parameters["mu"], parameters["sigma"])
    quadratic = _finite_intermediate(z * z)
    return -_LOG_SQRT_TWO_PI - log(parameters["sigma"]) - 0.5 * quadratic


def _gamma(observation: float, parameters: Mapping[str, float]) -> float:
    """Log-density of the gamma family, in its most accurate form per shape.

    For ``shape >= 8`` the deviance form ``shape * (log(y) - y + 1)`` with
    ``y = x / (shape * scale)`` is used, the Stirling correction
    :func:`_stirling_error` subtracted as a series; below that shape the direct
    ``(shape - 1) * log(x) - x/scale - lgamma(shape) - shape*log(scale)`` form
    is used, where no term is large enough to cancel.  ``y`` near ``1`` keeps
    its exact-binary ratio minus one (:func:`_ratio_minus_one`); a ratio below
    ``0.5`` is recomputed from the exact integer ratio (:func:`_ratio_and_log`)
    so the difference of two large logarithms never happens.
    """

    shape = parameters["shape"]
    scale = parameters["scale"]
    if shape >= 8.0:
        delta = _ratio_minus_one(observation, shape, scale)
        if delta < -0.5:
            # ``delta`` is the exact ratio minus one rounded to binary64, so below
            # ``-0.5`` it carries an absolute error of about 1e-16 that ``log1p`` and
            # ``log1pmx`` blow up by ``1 / ratio``, and at ``-1.0`` it holds no
            # information at all.  Work from the ratio itself instead.
            ratio, log_ratio = _ratio_and_log(observation, shape, scale)
            deviance = _finite_intermediate(shape * fsum((log_ratio, -ratio, 1.0)))
            return fsum(
                (
                    -log(scale),
                    -0.5 * (log(2.0 * pi) + log(shape)),
                    -_stirling_error(shape),
                    deviance,
                    -log_ratio,
                )
            )
        deviance = _finite_intermediate(shape * _log1pmx(delta))
        return fsum(
            (
                -log(scale),
                -0.5 * (log(2.0 * pi) + log(shape)),
                -_stirling_error(shape),
                deviance,
                -log1p(delta),
            )
        )
    log_observation = _finite_intermediate(log(observation))
    quotient = _finite_intermediate(observation / scale)
    log_gamma = _finite_intermediate(lgamma(shape))
    scale_term = _finite_intermediate(shape * log(scale))
    return (shape - 1.0) * log_observation - quotient - log_gamma - scale_term


def _weibull_min(observation: float, parameters: Mapping[str, float]) -> float:
    """Log-density of the Weibull-minimum family.

    ``log(shape) - log(scale) + (shape - 1) * log(x/scale) - (x/scale)**shape``,
    with the ratio's logarithm from :func:`_log_ratio` (exact-binary near ``1``,
    exponent-split elsewhere) and the powered term expanded with ``expm1`` near
    zero.  An exponent above ``log(max_float)`` raises :class:`_NumericalOverflow`
    (the typed ``numerical_overflow`` code) instead of returning ``-inf``.
    """

    shape = parameters["shape"]
    scale = parameters["scale"]
    log_ratio = _log_ratio(observation, scale)
    exponent = _finite_intermediate(shape * log_ratio)
    if exponent > _LOG_MAX_FLOAT:
        raise _NumericalOverflow
    if abs(exponent) <= 0.5:
        return log(shape) - log(scale) - 1.0 - log_ratio - (expm1(exponent) - exponent)
    powered_ratio = exp(exponent)
    return log(shape) - log(scale) + (shape - 1.0) * log_ratio - powered_ratio


def _lognormal(observation: float, parameters: Mapping[str, float]) -> float:
    """Log-density of the lognormal family at the exact observation.

    ``-log(x) - log(sigma_log) - log(sqrt(2*pi)) - z**2/2`` with
    ``z = (log(x) - mu_log) / sigma_log``.  When binary64 cancellation in
    ``log(x) - mu_log`` would dominate a tiny ``sigma_log`` (detected by
    :func:`_lognormal_needs_decimal`), the same value is recomputed in bounded
    decimal precision by :func:`_lognormal_decimal`.
    """

    log_observation = log(observation)
    centered = _finite_intermediate(log_observation - parameters["mu_log"])
    if _lognormal_needs_decimal(log_observation, parameters["mu_log"], parameters["sigma_log"]):
        return _lognormal_decimal(observation, parameters["mu_log"], parameters["sigma_log"])
    z = _finite_intermediate(centered / parameters["sigma_log"])
    quadratic = _finite_intermediate(z * z)
    return -log_observation - log(parameters["sigma_log"]) - _LOG_SQRT_TWO_PI - 0.5 * quadratic


def _gumbel_right(observation: float, parameters: Mapping[str, float]) -> float:
    """Log-density of the right-Gumbel family.

    ``-log(scale) - z - exp(-z)`` with ``z`` the exact-binary scaled difference
    ``(x - location) / scale``; near ``z = 0`` the exponential is expanded with
    ``expm1`` to keep the additive cancellation, and ``z`` below
    ``-log(max_float)`` raises :class:`_NumericalOverflow` (the typed
    ``numerical_overflow`` code) rather than returning ``-inf``.
    """

    scale = parameters["scale"]
    z = _scaled_difference(observation, parameters["location"], scale)
    if z < -_LOG_MAX_FLOAT:
        raise _NumericalOverflow
    if abs(z) <= 0.5:
        return -log(scale) - 1.0 - (z + expm1(-z))
    return -log(scale) - z - exp(-z)


def _exponential(observation: float, parameters: Mapping[str, float]) -> float:
    """Return ``log(rate) - rate * observation``; at ``0`` this is ``log(rate)``.

    The registry support gate (``observation >= 0`` for the exponential) is
    applied by the caller.
    """

    rate = parameters["rate"]
    return log(rate) - _finite_intermediate(rate * observation)


def _finite_intermediate(value: float) -> float:
    """Return ``value`` when finite, else raise :class:`_NumericalOverflow`.

    The gate every kernel runs on its intermediates: a required intermediate
    that binary64 cannot hold becomes the typed ``numerical_overflow`` failure
    at the evaluation boundary, instead of an ``inf`` or ``NaN`` leaking out.

    :param value: the intermediate to gate.
    :returns: ``value`` unchanged when finite.
    :raises _NumericalOverflow: when ``value`` is not finite.
    """

    if not isfinite(value):
        raise _NumericalOverflow
    return value


def _lognormal_needs_decimal(log_observation: float, mean: float, sigma: float) -> bool:
    """Whether binary64 ``log`` subtraction would dominate the sigma contract.

    The rounding uncertainty of ``log(observation)`` and ``mean`` (four ulps of
    each, at most) is compared with ``sigma``: when the two logarithms are
    within 32 uncertainty units of each other, or the uncertainty itself
    exceeds ``sigma * 1e-12``, the standardized value must be recomputed in
    bounded decimal precision instead.

    :returns: ``True`` when :func:`_lognormal_decimal` must run.
    """

    uncertainty = 4.0 * max(ulp(log_observation), ulp(mean))
    return abs(log_observation - mean) <= 32.0 * uncertainty or uncertainty > sigma * 1.0e-12


def _lognormal_decimal(observation: float, mean: float, sigma: float) -> float:
    """Recompute a cancellation-sensitive lognormal value in bounded local precision.

    Runs the whole density formula on :class:`~decimal.Decimal` values converted
    exactly from the binary64 inputs (``Decimal.from_float`` loses nothing), at
    the precision chosen by :func:`_decimal_precision` and clamped to
    ``[100, 450]`` digits, and returns the result as a ``float``.

    :raises _NumericalOverflow: when the recomputed value is not finite.
    """

    with localcontext() as context:
        context.prec = _decimal_precision(observation, mean, sigma)
        decimal_observation = Decimal.from_float(observation)
        decimal_mean = Decimal.from_float(mean)
        decimal_sigma = Decimal.from_float(sigma)
        log_observation = decimal_observation.ln()
        centered = log_observation - decimal_mean
        z = centered / decimal_sigma
        candidate = (
            -log_observation
            - decimal_sigma.ln()
            - Decimal.from_float(_LOG_SQRT_TWO_PI)
            - Decimal("0.5") * z * z
        )
        return _finite_intermediate(float(candidate))


def _decimal_precision(observation: float, mean: float, sigma: float) -> int:
    """Choose a bounded local Decimal precision from the exact binary64 scale.

    The precision is ``80`` plus the largest decimal-exponent magnitude among
    the three values (so a ``1e-300`` sigma still buys enough digits to
    represent the inputs exactly), clamped to ``[100, 450]`` digits: enough to
    be lossless for the binary64 inputs, bounded so the recomputation stays
    fast.

    :returns: the ``decimal.localcontext`` precision in digits.
    """

    values = (observation, mean, sigma)
    magnitude = max(abs(log(abs(value), 10.0)) for value in values if value != 0.0)
    return min(450, max(100, 80 + int(magnitude)))


_LOG_MAX_FLOAT: Final = log(float.fromhex("0x1.fffffffffffffp+1023"))


def _ratio_terms(numerator: float, *denominators: float) -> tuple[int, int]:
    """Return the exact binary ratio as integers ``(top, bottom)``.

    ``top / bottom`` equals ``numerator / (d1 * d2 * ...)`` exactly, with no
    rounding anywhere: each operand contributes the parts of its
    ``as_integer_ratio``.  The gates run before any caller uses this, so the
    operands are finite and the denominators nonzero.

    :returns: the exact integer numerator and denominator of the quotient.
    """

    numerator_value, numerator_scale = numerator.as_integer_ratio()
    denominator_value = numerator_scale
    for denominator in denominators:
        value, scale = denominator.as_integer_ratio()
        numerator_value *= scale
        denominator_value *= value
    return numerator_value, denominator_value


def _ratio_minus_one(numerator: float, *denominators: float) -> float:
    """Return ``numerator / (d1 * d2 * ...) - 1`` without rounded products.

    The ratio minus one is formed exactly over the integers and converted once
    (:func:`_integer_ratio_to_float`), so a quotient near ``1`` keeps its full
    ``2**-52`` relative accuracy instead of losing it to the subtraction of two
    rounded values.

    :raises _NumericalOverflow: when the exact quotient does not fit binary64.
    """

    top, bottom = _ratio_terms(numerator, *denominators)
    return _integer_ratio_to_float(top - bottom, bottom)


def _scaled_difference(left: float, right: float, scale: float) -> float:
    """Return ``(left - right) / scale`` computed exactly over the integers.

    Both the difference and the division are formed from the operands' exact
    ``as_integer_ratio`` parts, so a difference of two large near-equal values
    keeps its exact binary64 digits instead of cancelling.

    :raises _NumericalOverflow: when the exact result does not fit binary64.
    """

    left_value, left_scale = left.as_integer_ratio()
    right_value, right_scale = right.as_integer_ratio()
    scale_value, scale_scale = scale.as_integer_ratio()
    difference = left_value * right_scale - right_value * left_scale
    denominator = left_scale * right_scale * scale_value
    numerator = difference * scale_scale
    return _finite_intermediate(_integer_ratio_to_float(numerator, denominator))


def _integer_ratio_to_float(numerator: int, denominator: int) -> float:
    """Convert one exact rational to binary64, preserving a finite small ratio.

    Python's integer division rounds correctly to nearest, so a quotient whose
    value fits binary64 converts exactly even when ``float(numerator) /
    float(denominator)`` would overflow or lose accuracy through huge
    intermediates.

    :raises _NumericalOverflow: when the quotient is not representable
        (chained from ``OverflowError``).
    """

    try:
        return numerator / denominator
    except OverflowError as error:
        raise _NumericalOverflow from error


def _log_ratio(numerator: float, denominator: float) -> float:
    """Compute ``log(numerator / denominator)``, retaining adjacent-float differences.

    Within ``|ratio - 1| <= 0.5`` the exact ratio minus one is taken
    (:func:`_ratio_minus_one`) and ``log1p`` applied, so adjacent floats keep
    full accuracy.  Otherwise the binary exponents are split off with ``frexp``
    first, so neither a subnormal operand nor the difference of two large
    logarithms can spoil the result.
    """

    delta = _ratio_minus_one(numerator, denominator)
    if isfinite(delta) and abs(delta) <= 0.5:
        return log1p(delta)
    # Split off the binary exponents so no ``log(numerator) - log(denominator)`` cancellation
    # of two large logarithms is left, and a subnormal operand keeps its exact mantissa.
    numerator_mantissa, numerator_exponent = frexp(numerator)
    denominator_mantissa, denominator_exponent = frexp(denominator)
    return (
        log(numerator_mantissa / denominator_mantissa)
        + (numerator_exponent - denominator_exponent) * _LOG_TWO
    )


def _log_exact_ratio(top: int, bottom: int) -> float:
    """Return ``log(top / bottom)`` for positive integers, formed without subtracting logarithms.

    The ratio is split as ``mantissa * 2**shift`` with ``mantissa`` in ``(1/2, 2)``
    rounded once from the exact quotient, so the result keeps a relative error of
    about ``2**-52`` even when ``top / bottom`` is subnormal or underflows to zero and
    when ``log(top)`` and ``log(bottom)`` are both several hundred in magnitude.  The
    absolute error is about ``2**-53 * max(1, |shift|)``, which is negligible for the
    ratios outside ``[1/2, 3/2]`` it is used for here.
    """

    shift = top.bit_length() - bottom.bit_length()
    if shift >= 0:
        mantissa = top / (bottom << shift)
    else:
        mantissa = (top << -shift) / bottom
    return shift * _LOG_TWO + log(mantissa)


def _ratio_and_log(numerator: float, *denominators: float) -> tuple[float, float]:
    """Return the exact ratio rounded to binary64 (zero on underflow) and its logarithm.

    The ratio comes from the exact integer terms (:func:`_ratio_terms`) and the
    logarithm from :func:`_log_exact_ratio`, which never subtracts two large
    logarithms; the logarithm is of the exact ratio, not of the rounded float,
    so the pair stays consistent when the ratio underflows to zero.
    """

    top, bottom = _ratio_terms(numerator, *denominators)
    return _integer_ratio_to_float(top, bottom), _log_exact_ratio(top, bottom)


def _log1pmx(delta: float) -> float:
    """Compute ``log1p(delta) - delta`` without near-zero cancellation.

    For ``|delta| <= 0.03`` the Taylor series ``sum_{k=2}^{35} (-1)**k *
    delta**k / k`` converges fast and has no cancellation; beyond that the
    direct difference is already accurate enough.  The deviance
    ``shape * (log(y) - y + 1)`` of the large-shape gamma forms is built on it.
    """

    if abs(delta) > 0.03:
        return log1p(delta) - delta
    power = delta * delta
    total = 0.0
    for index in range(2, 36):
        term = power / index
        total += -term if index % 2 == 0 else term
        power *= delta
    return total


def _stirling_error(shape: float) -> float:
    """Return the positive-real log-Gamma Stirling correction for shape >= 8.

    ``lgamma(shape) - (shape - 0.5) * log(shape) + shape - log(2*pi)/2``, as
    the asymptotic series ``1/(12*shape) - 1/(360*shape**3) + 1/(1260*shape**5)
    - ...`` evaluated by Horner in ``1/shape**2``.  Valid and accurate for
    shape >= 8, the threshold the gamma kernel uses to switch to the deviance
    form; the result is positive and decreases with shape.
    """

    inverse = 1.0 / shape
    squared = inverse * inverse
    polynomial = (
        1.0 / 12.0
        + squared
        * (
            -1.0 / 360.0
            + squared
            * (
                1.0 / 1260.0
                + squared
                * (
                    -1.0 / 1680.0
                    + squared
                    * (1.0 / 1188.0 + squared * (-691.0 / 360360.0 + squared / 156.0))
                )
            )
        )
    )
    return inverse * polynomial


_DISPATCH: Final[Mapping[FamilyId, _Evaluator]] = MappingProxyType(
    {
        FamilyId.NORMAL: _normal,
        FamilyId.GAMMA: _gamma,
        FamilyId.WEIBULL_MIN: _weibull_min,
        FamilyId.LOGNORMAL: _lognormal,
        FamilyId.GUMBEL_RIGHT: _gumbel_right,
        FamilyId.EXPONENTIAL: _exponential,
    }
)


def _verify_registry_dispatch(
    registry: Mapping[FamilyId, FamilySpec], dispatch: Mapping[FamilyId, _Evaluator]
) -> None:
    """Fail deterministically if advertised scalar capability loses parity.

    Run at import: the dispatch table must cover exactly the registry's
    families, and no family may advertise ``Operation.LOGPDF`` without a
    kernel.  A mismatch is a packaging bug, so it raises ``RuntimeError`` at
    import rather than degrading at run time.

    :raises RuntimeError: when the tables do not match the registry exactly.
    """

    if set(registry) != set(dispatch):
        raise RuntimeError("log-density dispatch must exactly match the family registry")
    if any(not spec.supports(Operation.LOGPDF) for spec in registry.values()):
        raise RuntimeError("log-density dispatch cannot exceed advertised registry capability")


_verify_registry_dispatch(FAMILY_REGISTRY.families, _DISPATCH)


__all__ = [
    "LogDensityErrorCode",
    "LogDensityFailure",
    "LogDensityResult",
    "LogDensitySuccess",
    "evaluate_log_density",
]
