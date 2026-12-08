"""Fixed-location gamma MLE for exact and right-censored lifetimes.

The gamma family has support ``(0, inf)``, so its observations are
:class:`~veridist.domain.lifetimes.ExactLifetime` and
:class:`~veridist.domain.lifetimes.RightCensoredLifetime`.  The real-valued
types (:class:`~veridist.domain.values.ExactValue` and
:class:`~veridist.domain.values.RightCensoredValue`) belong to the
whole-real-line families and are rejected with ``TypeError``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import exp, fsum, isfinite, lgamma, log, pi
from types import MappingProxyType
from typing import TYPE_CHECKING

from veridist.domain.lifetimes import ExactLifetime, LifetimeObservation
from veridist.families._evidence import FitEvidence
from veridist.families._reliability import (
    admitted_observations,
    expand_bracket,
    is_degenerate_sample,
    maximize_nested,
    positive_support,
)
from veridist.families.registry import FamilyId

if TYPE_CHECKING:
    from veridist.families.uncertainty import FitUncertainty, UncertaintyUnavailable
from veridist.statistics.distributions import _log_regularized_gamma_q
from veridist.statistics.log_density import _stirling_error

#: Starting and hard-limit bounds for the log-shape and the log-scale, the latter in
#: units of the mean of the exact times.
_LOG_SHAPE_BOUNDS = (-6.0, 6.0)
_LOG_SHAPE_HARD_LIMITS = (-20.0, 20.0)
_LOG_SCALE_BOUNDS = (-6.0, 6.0)
_LOG_SCALE_HARD_LIMITS = (-20.0, 20.0)
#: Shapes from here on use the Stirling series for ``k*log(k) - k - lgamma(k)``.
_STIRLING_SHAPE = 8.0


class GammaFitFailureCode(StrEnum):
    """Reasons a finite gamma point estimate is unavailable.

    Each member names the exact condition that produced it:

    ``EMPTY_SAMPLE``
        no observations were admitted -- the input was empty, or a one-shot
        iterator had already been exhausted when the fit acquired it.
    ``NO_OBSERVED_EVENTS``
        observations were admitted but none was an ``ExactLifetime``.
    ``INVALID_SUPPORT``
        an admitted time was not strictly positive; times are finite by
        construction, so this means a time of exactly ``0.0``.
    ``DEGENERATE_SAMPLE``
        every exact time was identical and no censoring time exceeded the
        common value (a single observation included), so the likelihood is
        unbounded and no finite maximum exists.
    ``OPTIMIZER_EXHAUSTED``
        standardization or the searches raised ``ArithmeticError``,
        ``OverflowError`` or ``ValueError`` -- for example standardized times
        that are not representable.
    ``BOUNDARY_SOLUTION``
        the searches reached a hard limit (``|log(shape)|`` or
        ``|log(scale)|`` of ``20`` in standardized units) without finding an
        interior optimum; this is what very heavy censoring reports.
    """

    EMPTY_SAMPLE = "EMPTY_SAMPLE"
    NO_OBSERVED_EVENTS = "NO_OBSERVED_EVENTS"
    INVALID_SUPPORT = "INVALID_SUPPORT"
    OPTIMIZER_EXHAUSTED = "OPTIMIZER_EXHAUSTED"
    DEGENERATE_SAMPLE = "DEGENERATE_SAMPLE"
    BOUNDARY_SOLUTION = "BOUNDARY_SOLUTION"


@dataclass(frozen=True, slots=True)
class GammaFitFailure:
    """A declared reason no gamma point estimate is reported.

    ``converged`` is always ``False`` and ``restart_failures`` is always ``0``.
    Satisfies :class:`~veridist.families.results.FitFailure`.
    """

    code: GammaFitFailureCode
    observation_count: int
    event_count: int
    censored_count: int
    complete: bool = False
    converged: bool = False
    restart_failures: int = 0

    @property
    def family(self) -> FamilyId:
        """The family this failure belongs to."""

        return FamilyId.GAMMA


@dataclass(frozen=True, slots=True)
class GammaFitSuccess:
    """A gamma MLE point estimate from an interior, converged optimum.

    ``converged`` is always ``True``: a result that only exists at the edge of
    the search range is a :attr:`GammaFitFailureCode.BOUNDARY_SOLUTION` failure
    instead.  ``location`` is the fixed location ``0.0``.  Satisfies
    :class:`~veridist.families.results.FitSuccess`.
    """

    shape: float
    scale: float
    log_likelihood: float
    observation_count: int
    event_count: int
    censored_count: int
    converged: bool = True
    restart_failures: int = 0
    complete: bool = True
    location: float = 0.0
    _evidence: FitEvidence = field(default_factory=FitEvidence, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Require a finite positive shape, a finite positive scale and a finite log-likelihood."""
        if not (isfinite(self.shape) and self.shape > 0.0):
            raise ValueError("shape must be finite and positive")
        if not (isfinite(self.scale) and self.scale > 0.0 and isfinite(self.log_likelihood)):
            raise ValueError("scale and log likelihood must be finite")

    @property
    def family(self) -> FamilyId:
        """The family this result belongs to."""

        return FamilyId.GAMMA

    @property
    def parameters(self) -> Mapping[str, float]:
        """The fitted parameters under their canonical registry names, read-only."""

        return MappingProxyType({"shape": self.shape, "scale": self.scale})

    def uncertainty(self) -> FitUncertainty | UncertaintyUnavailable:
        """Covariance, standard errors and confidence intervals of the fit, computed lazily.

        An :class:`~veridist.families.uncertainty.UncertaintyUnavailable` (never an exception)
        when the observed information cannot be inverted.
        """

        return self._evidence.uncertainty(self.family, self.parameters)


GammaFit = GammaFitSuccess | GammaFitFailure


def _shape_profile(shape: float, mean_log: float) -> float:
    """Return the log-likelihood per exact time at the profiled scale ``1 / shape``.

    The times are standardized to have mean one and ``mean_log`` is the mean of
    their logarithms (so ``mean_log <= 0``).  The value is
    ``shape*log(shape) - shape - lgamma(shape) + (shape - 1)*mean_log``; from
    ``_STIRLING_SHAPE`` on, the first three terms are evaluated through the
    Stirling series so that they do not cancel.
    """

    if shape >= _STIRLING_SHAPE:
        base = 0.5 * log(shape / (2.0 * pi)) - _stirling_error(shape)
    else:
        base = shape * log(shape) - shape - lgamma(shape)
    return base + (shape - 1.0) * mean_log


def _log_likelihood(
    values: tuple[LifetimeObservation, ...], shape: float, scale: float
) -> float:
    """Log-likelihood of the original observations at ``(shape, scale)``."""

    log_scale = log(scale)
    constant = -lgamma(shape) - shape * log_scale
    terms = []
    for value in values:
        time = float(value.time)
        if type(value) is ExactLifetime:
            terms.append((shape - 1.0) * log(time) - time / scale + constant)
        else:
            terms.append(_log_regularized_gamma_q(shape, time / scale, log(time) - log_scale))
    return fsum(terms)


def fit_gamma(
    observations: Iterable[LifetimeObservation],
    *,
    frequency_weights: Iterable[int] | None = None,
    analytic_weights: object | None = None,
    censoring: str = "right",
    truncation: object | None = None,
) -> GammaFit:
    """Fit a fixed-location gamma distribution by maximum likelihood.

    ``observations`` are :class:`~veridist.domain.lifetimes.ExactLifetime` and
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime` items with
    strictly positive times; the real-valued observation types raise
    ``TypeError``.  Left- or interval-censored observations, truncation
    windows, ``analytic_weights`` and ``censoring`` other than ``"right"``
    raise :class:`~veridist.engine.errors.CapabilityError` until fitting for
    them is available.

    Estimator: the likelihood is maximized over ``log(shape)``.  Without
    censoring the scale for a given shape is the closed form
    ``mean(exact) / shape`` and the profile has a stable closed form (the
    Stirling series from shape ``8`` on, so the terms do not cancel); the
    one-dimensional profile is maximized by a deterministic golden-section
    search over ``log(shape)`` in ``[-6, 6]`` that widens its bracket up to
    the hard limits ``±20`` (:func:`expand_bracket`).  With right censoring
    the scale is profiled out by an inner search and each censored time
    contributes the log-survival ``log Q(shape, t / scale)`` from the
    log-domain incomplete gamma (never ``-inf`` for finite inputs); the
    nested search (:func:`maximize_nested`) then maximizes over
    ``(log(shape), log(scale))``.  All searches run on the times divided by
    the mean of the exact times, so the estimate is scale-equivariant:
    ``t -> a * t`` leaves the shape unchanged and multiplies the fitted scale
    by ``a``.

    Failure taxonomy (exact conditions in :class:`GammaFitFailureCode`):
    ``EMPTY_SAMPLE`` (nothing admitted), ``NO_OBSERVED_EVENTS`` (no exact
    observation), ``INVALID_SUPPORT`` (some admitted time is ``0.0``),
    ``DEGENERATE_SAMPLE`` (all exact times identical and no censoring time
    above them), ``BOUNDARY_SOLUTION`` (the optimum stayed on the ``±20``
    hard limit of log-shape or log-scale -- what very heavy censoring
    reports, since the likelihood then has no maximum) and
    ``OPTIMIZER_EXHAUSTED`` (an arithmetic error escaped the standardization
    or the searches).

    Convergence semantics: ``GammaFitSuccess.converged`` is always ``True``
    because a result that exists only at the edge of the search range is the
    ``BOUNDARY_SOLUTION`` failure instead.  Failures always report
    ``converged=False``, ``complete=False`` and ``restart_failures=0``: the
    searches are deterministic golden-section searches that never restart.

    :param observations: iterable of lifetime observations with strictly
        positive times; consumed once.
    :param frequency_weights: optional per-observation repetition counts
        (non-negative integers); ``None`` means weight one everywhere.  The
        length must match ``observations``; observations are expanded by
        exact integer repetition, never by floating-point weighting.
    :param analytic_weights: reserved; any value other than ``None`` raises
        ``CapabilityError``.
    :param censoring: the censoring-semantics keyword; only ``"right"`` is
        supported (``"left"``/``"interval"`` raise ``CapabilityError``, any
        other string ``ValueError``).
    :param truncation: reserved; any value other than ``None`` raises
        ``CapabilityError``.
    :returns: :class:`GammaFitSuccess` (interior, converged MLE with
        ``shape``, ``scale``, ``log_likelihood`` and the counts) or
        :class:`GammaFitFailure` (one of the six codes above).
    :raises TypeError: for real-valued observations (``ExactValue`` /
        ``RightCensoredValue``) or frequency weights that are not
        non-negative integers.
    :raises ValueError: when ``frequency_weights`` length mismatches
        ``observations``, or ``censoring`` is not one of ``"right"``,
        ``"left"``, ``"interval"``.
    :raises CapabilityError: for ``analytic_weights``, ``truncation``,
        ``censoring="left"`` or ``censoring="interval"``.

    Example::

        >>> from veridist import ExactLifetime, RightCensoredLifetime, fit_gamma
        >>> fit = fit_gamma([ExactLifetime(t) for t in (1.2, 2.5, 3.1, 5.7, 8.3)])
        >>> round(fit.shape, 4), round(fit.scale, 4)
        (2.5563, 1.6274)
        >>> censored = fit_gamma([ExactLifetime(2.0), RightCensoredLifetime(4.0),
        ...                       RightCensoredLifetime(6.0), ExactLifetime(3.0)])
        >>> round(censored.shape, 4), round(censored.scale, 4)
        (2.6286, 2.0137)
        >>> print(fit_gamma([ExactLifetime(2.0)]).code)
        DEGENERATE_SAMPLE
    """

    values = admitted_observations(
        observations,
        frequency_weights=frequency_weights,
        analytic_weights=analytic_weights,
        censoring=censoring,
        truncation=truncation,
    )
    count = len(values)
    events = sum(type(value) is ExactLifetime for value in values)

    def failure(code: GammaFitFailureCode) -> GammaFitFailure:
        """Build the typed failure for ``code`` from the admitted counts."""
        return GammaFitFailure(code, count, events, count - events)

    if count == 0:
        return failure(GammaFitFailureCode.EMPTY_SAMPLE)
    if events == 0:
        return failure(GammaFitFailureCode.NO_OBSERVED_EVENTS)
    if not positive_support(values):
        return failure(GammaFitFailureCode.INVALID_SUPPORT)
    exact = tuple(float(value.time) for value in values if type(value) is ExactLifetime)
    censored = tuple(float(value.time) for value in values if type(value) is not ExactLifetime)
    if is_degenerate_sample(exact, censored):
        return failure(GammaFitFailureCode.DEGENERATE_SAMPLE)
    try:
        mean = fsum(exact) / events
        standardized = tuple(time / mean for time in exact)
        standardized_censored = tuple(time / mean for time in censored)
        if not all(isfinite(time) for time in (*standardized, *standardized_censored)):
            raise OverflowError("standardized times are not representable")
        sum_exact = fsum(standardized)
        sum_exact_logs = fsum(log(time) for time in standardized)
        mean_log = sum_exact_logs / events
        if events == count:
            log_shape, _, boundary = expand_bracket(
                lambda log_shape: _shape_profile(exp(log_shape), mean_log),
                lower=_LOG_SHAPE_BOUNDS[0],
                upper=_LOG_SHAPE_BOUNDS[1],
                hard_lower=_LOG_SHAPE_HARD_LIMITS[0],
                hard_upper=_LOG_SHAPE_HARD_LIMITS[1],
            )
            shape = exp(log_shape)
            scale_standardized = sum_exact / events / shape
        else:
            censored_groups = tuple(
                (log(time), occurrences)
                for time, occurrences in Counter(standardized_censored).items()
            )

            def at_log_shape(log_shape: float) -> Callable[[float], float]:
                """Return the inner log-likelihood function of ``log_scale``
                at this ``log_shape``."""
                shape_ = exp(log_shape)
                constant = (shape_ - 1.0) * sum_exact_logs - events * lgamma(shape_)

                def at_log_scale(log_scale: float) -> float:
                    """Return the censored log-likelihood at this standardized ``log_scale``."""
                    exact_part = (
                        constant - sum_exact * exp(-log_scale) - events * shape_ * log_scale
                    )
                    terms = []
                    for log_time, occurrences in censored_groups:
                        log_ratio = log_time - log_scale
                        terms.append(
                            occurrences
                            * _log_regularized_gamma_q(shape_, exp(log_ratio), log_ratio)
                        )
                    return exact_part + fsum(terms)

                return at_log_scale

            log_shape, log_scale_standardized, _, boundary = maximize_nested(
                at_log_shape,
                outer_bounds=_LOG_SHAPE_BOUNDS,
                outer_hard_limits=_LOG_SHAPE_HARD_LIMITS,
                inner_bounds=_LOG_SCALE_BOUNDS,
                inner_hard_limits=_LOG_SCALE_HARD_LIMITS,
            )
            shape = exp(log_shape)
            scale_standardized = exp(log_scale_standardized)
        if boundary:
            return failure(GammaFitFailureCode.BOUNDARY_SOLUTION)
        scale = scale_standardized * mean
        likelihood = _log_likelihood(values, shape, scale)
        # The result class rejects a non-finite or non-positive estimate.
        return GammaFitSuccess(
            shape,
            scale,
            likelihood,
            count,
            events,
            count - events,
            _evidence=FitEvidence(exact, censored),
        )
    except (ArithmeticError, OverflowError, ValueError):
        return failure(GammaFitFailureCode.OPTIMIZER_EXHAUSTED)


__all__ = [
    "GammaFit",
    "GammaFitFailure",
    "GammaFitFailureCode",
    "GammaFitSuccess",
    "fit_gamma",
]
