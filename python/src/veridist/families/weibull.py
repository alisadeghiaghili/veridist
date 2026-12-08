"""Fixed-location Weibull-min MLE cell for exact/right-censored lifetimes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import exp, fsum, isfinite, log
from types import MappingProxyType
from typing import TYPE_CHECKING

from veridist.domain._numeric import is_real
from veridist.domain.lifetimes import ExactLifetime, LifetimeObservation
from veridist.families._evidence import FitEvidence
from veridist.families._reliability import admitted_observations, expand_bracket, positive_support
from veridist.families.registry import FamilyId

if TYPE_CHECKING:
    from veridist.families.uncertainty import FitUncertainty, UncertaintyUnavailable

#: Starting and hard-limit half-widths for the log-shape search (natural log units).
_LOG_SHAPE_BOUNDS = (-6.0, 6.0)
_LOG_SHAPE_HARD_LIMITS = (-20.0, 20.0)


class WeibullFitFailureCode(StrEnum):
    """Reasons a finite Weibull point estimate is unavailable.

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
        unbounded.  Checked only when the shape is estimated (``fixed_shape``
        is ``None``): a fixed shape keeps the likelihood bounded.
    ``OPTIMIZER_EXHAUSTED``
        an arithmetic error escaped the optimization, or the final scale or
        log-likelihood is not finite and positive.
    ``BOUNDARY_SOLUTION``
        the shape search reached the hard limit ``|log(shape)| = 20``
        without finding an interior optimum.
    """

    EMPTY_SAMPLE = "EMPTY_SAMPLE"
    NO_OBSERVED_EVENTS = "NO_OBSERVED_EVENTS"
    INVALID_SUPPORT = "INVALID_SUPPORT"
    OPTIMIZER_EXHAUSTED = "OPTIMIZER_EXHAUSTED"
    DEGENERATE_SAMPLE = "DEGENERATE_SAMPLE"
    BOUNDARY_SOLUTION = "BOUNDARY_SOLUTION"


@dataclass(frozen=True, slots=True)
class WeibullFitFailure:
    """A declared reason no Weibull point estimate is reported.

    ``converged`` is always ``False`` and ``restart_failures`` is always ``0``:
    a failure never ran an interior optimization to convergence, and no restart
    strategy is attempted.  Satisfies :class:`~veridist.families.results.FitFailure`.
    """

    code: WeibullFitFailureCode
    observation_count: int
    event_count: int
    censored_count: int
    complete: bool = False
    converged: bool = False
    restart_failures: int = 0

    @property
    def family(self) -> FamilyId:
        """The family this failure belongs to."""

        return FamilyId.WEIBULL_MIN


@dataclass(frozen=True, slots=True)
class WeibullFitSuccess:
    """A Weibull MLE point estimate from an interior, converged optimum.

    ``converged`` is always ``True``: a result that only exists at the edge of
    the search range is reported as :attr:`WeibullFitFailureCode.BOUNDARY_SOLUTION`
    instead of a success. ``restart_failures`` is always ``0`` because the
    deterministic golden-section search never restarts.  Satisfies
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
    family: FamilyId = FamilyId.WEIBULL_MIN
    location: float = 0.0
    _evidence: FitEvidence = field(default_factory=FitEvidence, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Require a finite positive shape and scale, a finite
        log-likelihood, and the weibull_min family."""
        if not (isfinite(self.shape) and self.shape > 0.0):
            raise ValueError("shape must be finite and positive")
        if not (isfinite(self.scale) and self.scale > 0.0 and isfinite(self.log_likelihood)):
            raise ValueError("scale and log likelihood must be finite")
        if self.family != FamilyId.WEIBULL_MIN:
            raise ValueError("a Weibull fit result belongs to the weibull_min family")
        object.__setattr__(self, "family", FamilyId.WEIBULL_MIN)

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


WeibullFit = WeibullFitSuccess | WeibullFitFailure


def fit_weibull(
    observations: Iterable[LifetimeObservation],
    *,
    fixed_shape: float | None = None,
    frequency_weights: Iterable[int] | None = None,
    analytic_weights: object | None = None,
    censoring: str = "right",
    truncation: object | None = None,
) -> WeibullFit:
    """Fit a fixed-location Weibull-min MLE for admitted v1 observations.

    ``observations`` are :class:`~veridist.domain.lifetimes.ExactLifetime` and
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime` items; the
    real-valued observation types raise ``TypeError``, and left- or
    interval-censored observations, truncation windows, ``analytic_weights``
    and ``censoring`` other than ``"right"`` raise
    :class:`~veridist.engine.errors.CapabilityError` until fitting for them
    is available.

    Estimator: for a fixed shape the scale is closed form,
    ``scale = (sum(t ** shape) / events) ** (1 / shape)``; with a free shape
    the likelihood is profiled over that closed form and maximized by a
    deterministic golden-section search over ``log(shape)`` in ``[-6, 6]``
    that widens its bracket up to the hard limits ``±20``.  Every time is
    divided by the geometric mean of all times before optimizing, so
    ``exp(shape * log(t))`` cannot overflow merely because the times are
    reported in a different unit; the reported scale and log-likelihood are
    converted back.  The optimum shape does not depend on that rescaling.

    ``fixed_shape`` fixes the shape and fits only the scale; ``None`` (the
    default) means the shape is free and is estimated.  A ``fixed_shape``
    that is given must be a positive, finite real number: a value that is
    not a real number raises ``TypeError``, and a real value that is not
    finite and positive raises ``ValueError``.  Both are programmer errors
    raised to the caller before any optimization runs -- never reported as
    the statistical ``OPTIMIZER_EXHAUSTED`` failure.  A fixed shape also
    keeps the likelihood bounded, so the ``DEGENERATE_SAMPLE`` check applies
    only when the shape is estimated.

    Failure taxonomy (exact conditions in :class:`WeibullFitFailureCode`):
    ``EMPTY_SAMPLE`` (nothing admitted), ``NO_OBSERVED_EVENTS`` (no exact
    observation), ``INVALID_SUPPORT`` (some admitted time is ``0.0``),
    ``DEGENERATE_SAMPLE`` (all exact times identical and no censoring time
    above them; only checked when the shape is free), ``BOUNDARY_SOLUTION``
    (the shape search reached ``±20`` in log-shape without an interior
    optimum) and ``OPTIMIZER_EXHAUSTED`` (an arithmetic error escaped the
    optimization, or the final scale or log-likelihood is not finite and
    positive).

    Convergence semantics: ``WeibullFitSuccess.converged`` is always ``True``
    because a result that exists only at the edge of the search range is the
    ``BOUNDARY_SOLUTION`` failure instead.  Failures always report
    ``converged=False``, ``complete=False`` and ``restart_failures=0``: the
    search is deterministic and never restarts.

    :param observations: iterable of lifetime observations with strictly
        positive times; consumed once.
    :param fixed_shape: ``None`` (default) estimates the shape; a positive
        finite real number fixes it and fits only the scale.  Invalid values
        raise before optimizing (see above).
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
    :returns: :class:`WeibullFitSuccess` (converged MLE with ``shape``,
        ``scale``, ``log_likelihood`` and the counts) or
        :class:`WeibullFitFailure` (one of the six codes above).
    :raises TypeError: for real-valued observations, for frequency weights
        that are not non-negative integers, or for a ``fixed_shape`` that is
        not a real number.
    :raises ValueError: when ``frequency_weights`` length mismatches
        ``observations``, ``censoring`` is not one of ``"right"``,
        ``"left"``, ``"interval"``, or ``fixed_shape`` is a real value that
        is not finite and positive.
    :raises CapabilityError: for ``analytic_weights``, ``truncation``,
        ``censoring="left"`` or ``censoring="interval"``.

    Example::

        >>> from veridist import ExactLifetime, fit_weibull
        >>> fit = fit_weibull([ExactLifetime(t) for t in (1.1, 2.3, 3.9, 6.2)])
        >>> round(fit.shape, 4), round(fit.scale, 4)
        (1.8642, 3.8162)
        >>> fixed = fit_weibull([ExactLifetime(t) for t in (1.1, 2.3, 3.9, 6.2)],
        ...                     fixed_shape=2.0)
        >>> fixed.shape, round(fixed.scale, 4)
        (2.0, 3.8778)
        >>> print(fit_weibull([ExactLifetime(2.0)]).code)
        DEGENERATE_SAMPLE
        >>> fit_weibull([ExactLifetime(1.0)], fixed_shape=0.0)
        Traceback (most recent call last):
            ...
        ValueError: fixed_shape must be finite and positive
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
    def failure(code: WeibullFitFailureCode) -> WeibullFitFailure:
        """Build the typed failure for ``code`` from the admitted counts."""
        return WeibullFitFailure(code, count, events, count - events)
    if count == 0:
        return failure(WeibullFitFailureCode.EMPTY_SAMPLE)
    if events == 0:
        return failure(WeibullFitFailureCode.NO_OBSERVED_EVENTS)
    if not positive_support(values):
        return failure(WeibullFitFailureCode.INVALID_SUPPORT)
    shape: float | None = None
    if fixed_shape is None:
        exact_times = tuple(value.time for value in values if type(value) is ExactLifetime)
        common_time = exact_times[0]
        if max(exact_times) == min(exact_times) and all(
            value.time <= common_time
            for value in values
            if type(value) is not ExactLifetime
        ):
            return failure(WeibullFitFailureCode.DEGENERATE_SAMPLE)
    else:
        # A rejected `fixed_shape` is a programmer error, so it must raise here,
        # outside the try below whose `except` would otherwise disguise it as
        # the statistical OPTIMIZER_EXHAUSTED failure.
        if not is_real(fixed_shape):
            raise TypeError("fixed_shape must be a positive real number or None")
        fixed = float(fixed_shape)
        if not isfinite(fixed) or fixed <= 0.0:
            raise ValueError("fixed_shape must be finite and positive")
        shape = fixed

    # Divide every time by the sample's geometric mean before optimizing, so
    # `exp(shape * log_time)` cannot overflow merely because the input times
    # are reported in a different unit/scale. `mean_log` is the arithmetic
    # mean of the logs, i.e. the log of the geometric mean. The optimum shape
    # does not depend on this rescaling (it only shifts the profiled
    # log-likelihood by a shape-independent constant), and the reported scale
    # and log-likelihood are converted back to the original units below.
    log_times = tuple(log(value.time) for value in values)
    mean_log = fsum(log_times) / count
    scaled_log_times = tuple(value - mean_log for value in log_times)
    scaled_event_logs = tuple(
        scaled
        for scaled, value in zip(scaled_log_times, values, strict=True)
        if type(value) is ExactLifetime
    )

    sum_scaled_event_logs = fsum(scaled_event_logs)

    def at_shape(shape: float) -> tuple[float, float]:
        """Return `(scale, log_likelihood)` in the geometric-mean-scaled unit system."""

        total = fsum(exp(shape * value) for value in scaled_log_times)
        scale = exp(log(total / events) / shape)
        likelihood = (
            events * log(shape)
            - events * shape * log(scale)
            + (shape - 1.0) * sum_scaled_event_logs
            - total / scale**shape
        )
        return scale, likelihood

    try:
        if shape is None:
            def profile(log_shape: float) -> float:
                """Return the profiled log-likelihood (scale closed form) at this ``log_shape``."""
                return at_shape(exp(log_shape))[1]

            lower, upper = _LOG_SHAPE_BOUNDS
            hard_lower, hard_upper = _LOG_SHAPE_HARD_LIMITS
            log_shape, _, boundary = expand_bracket(
                profile, lower=lower, upper=upper, hard_lower=hard_lower, hard_upper=hard_upper
            )
            if boundary:
                return failure(WeibullFitFailureCode.BOUNDARY_SOLUTION)
            shape = exp(log_shape)
        scaled_scale, scaled_likelihood = at_shape(shape)
        scale = scaled_scale * exp(mean_log)
        likelihood = scaled_likelihood - events * mean_log
    except (ArithmeticError, OverflowError, ValueError):
        return failure(WeibullFitFailureCode.OPTIMIZER_EXHAUSTED)
    if not (isfinite(scale) and scale > 0.0 and isfinite(likelihood)):
        return failure(WeibullFitFailureCode.OPTIMIZER_EXHAUSTED)
    evidence = FitEvidence(
        tuple(float(value.time) for value in values if type(value) is ExactLifetime),
        tuple(float(value.time) for value in values if type(value) is not ExactLifetime),
        () if fixed_shape is None else ("shape",),
    )
    return WeibullFitSuccess(
        shape, scale, likelihood, count, events, count - events, _evidence=evidence
    )


__all__ = [
    "WeibullFit",
    "WeibullFitFailure",
    "WeibullFitFailureCode",
    "WeibullFitSuccess",
    "fit_weibull",
]
