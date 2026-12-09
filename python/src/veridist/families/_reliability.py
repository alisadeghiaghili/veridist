"""Shared validation and deterministic scalar optimization for reliability MLEs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from math import exp, inf, isfinite
from typing import TypeVar

from veridist.domain._combinations import (
    ANALYTIC_WEIGHTS_MESSAGE,
    KEYWORD_MESSAGES,
    require_fit_supported,
)
from veridist.domain._numeric import is_integer
from veridist.domain.lifetimes import (
    ExactLifetime,
    IntervalCensoredLifetime,
    LeftCensoredLifetime,
    LifetimeObservation,
    RightCensoredLifetime,
)
from veridist.domain.values import (
    ExactValue,
    IntervalCensoredValue,
    LeftCensoredValue,
    RealObservation,
    RightCensoredValue,
)
from veridist.engine.errors import CapabilityCode, CapabilityError

_Observation = TypeVar("_Observation")


def admitted_observations(
    observations: Iterable[LifetimeObservation],
    *,
    frequency_weights: Iterable[int] | None,
    analytic_weights: object | None,
    censoring: str,
    truncation: object | None,
) -> tuple[LifetimeObservation, ...]:
    """Validate v1 semantics and expand integer frequencies exactly.

    Only ``ExactLifetime`` and ``RightCensoredLifetime`` without a truncation window are
    admitted.  The other lifetime kinds (left- and interval-censored, or any kind with a
    window) raise a ``CapabilityError`` until fitting for them is available; any other
    observation (including the real-valued types) raises ``TypeError``.

    :param observations: iterable of lifetime observations; consumed once.
    :param frequency_weights: per-observation repetition counts, or ``None``.
    :param analytic_weights: must be ``None``.
    :param censoring: the censoring-semantics keyword.
    :param truncation: must be ``None``.
    :returns: a tuple of admitted observations with frequency weights expanded.
    :raises CapabilityError: for unsupported keywords, left- or
        interval-censored observations, or truncation windows.
    :raises TypeError: for non-lifetime observations or non-integer,
        negative frequency weights.
    :raises ValueError: for a ``censoring`` string outside
        ``"right"``/``"left"``/``"interval"``, or a weight-length mismatch.

    Example::

        >>> from veridist import ExactLifetime, RightCensoredLifetime
        >>> from veridist.families._reliability import admitted_observations
        >>> values = admitted_observations(
        ...     [ExactLifetime(1.0), RightCensoredLifetime(2.0)],
        ...     frequency_weights=None, analytic_weights=None,
        ...     censoring="right", truncation=None)
        >>> len(values), type(values[1]).__name__
        (2, 'RightCensoredLifetime')
    """

    return _admit(
        observations,
        frequency_weights=frequency_weights,
        analytic_weights=analytic_weights,
        censoring=censoring,
        truncation=truncation,
        kinds=(
            ExactLifetime,
            RightCensoredLifetime,
            LeftCensoredLifetime,
            IntervalCensoredLifetime,
        ),
        message="observations must be exact or independently right-censored lifetimes",
    )


def admitted_real_observations(
    observations: Iterable[RealObservation],
    *,
    frequency_weights: Iterable[int] | None,
    analytic_weights: object | None,
    censoring: str,
    truncation: object | None,
) -> tuple[RealObservation, ...]:
    """Validate v1 semantics and expand integer frequencies exactly, for real values.

    Only ``ExactValue`` and ``RightCensoredValue`` without a truncation window are admitted.
    The other value kinds (left- and interval-censored, or any kind with a window) raise a
    ``CapabilityError`` until fitting for them is available; any other observation (including
    the lifetime types) raises ``TypeError``.

    :param observations: iterable of real-value observations; consumed once.
    :param frequency_weights: per-observation repetition counts, or ``None``.
    :param analytic_weights: must be ``None``.
    :param censoring: the censoring-semantics keyword.
    :param truncation: must be ``None``.
    :returns: a tuple of admitted observations with frequency weights expanded.
    :raises CapabilityError: for unsupported keywords, left- or
        interval-censored values, or truncation windows.
    :raises TypeError: for non-real observations or non-integer, negative
        frequency weights.
    :raises ValueError: for a ``censoring`` string outside
        ``"right"``/``"left"``/``"interval"``, or a weight-length mismatch.

    Example::

        >>> from veridist import ExactLifetime
        >>> from veridist.families._reliability import admitted_real_observations
        >>> admitted_real_observations([ExactLifetime(1.0)], frequency_weights=None,
        ...     analytic_weights=None, censoring="right", truncation=None)
        Traceback (most recent call last):
            ...
        TypeError: observations must be exact or independently right-censored real values
    """

    return _admit(
        observations,
        frequency_weights=frequency_weights,
        analytic_weights=analytic_weights,
        censoring=censoring,
        truncation=truncation,
        kinds=(ExactValue, RightCensoredValue, LeftCensoredValue, IntervalCensoredValue),
        message="observations must be exact or independently right-censored real values",
    )


def _admit(
    observations: Iterable[_Observation],
    *,
    frequency_weights: Iterable[int] | None,
    analytic_weights: object | None,
    censoring: str,
    truncation: object | None,
    kinds: tuple[type, ...],
    message: str,
) -> tuple[_Observation, ...]:
    """Validate the shared v1 keyword semantics and admit one observation sequence.

    Shared body of :func:`admitted_observations` and
    :func:`admitted_real_observations`: reject the unsupported keywords,
    check every observation's exact type against ``kinds``, enforce the fit
    capability contract (observations carrying truncation windows, or left-
    or interval-censored observations, raise ``CapabilityError``), and expand
    ``frequency_weights`` by exact integer repetition.

    :param observations: the raw observation sequence; consumed once.
    :param frequency_weights: per-observation repetition counts, or ``None``
        for weight one everywhere.
    :param analytic_weights: must be ``None``.
    :param censoring: the censoring-semantics keyword.
    :param truncation: must be ``None``.
    :param kinds: the exact observation types admitted for this family.
    :param message: the ``TypeError`` message for a wrong-typed observation.
    :returns: a tuple of observations with frequency weights expanded; a
        zero weight drops its observation.
    :raises CapabilityError: ``ANALYTIC_WEIGHTS_UNSUPPORTED`` when
        ``analytic_weights`` is not ``None``, ``TRUNCATION_UNSUPPORTED`` when
        ``truncation`` is not ``None``, ``LEFT_CENSORING_UNSUPPORTED`` for
        ``censoring="left"`` and ``INTERVAL_CENSORING_UNSUPPORTED`` for
        ``censoring="interval"``; also for an observation that carries a
        truncation window or is left/interval-censored.
    :raises TypeError: when any observation is not exactly one of ``kinds``,
        or a frequency weight is not an integer ``>= 0``.
    :raises ValueError: when ``censoring`` is not ``"right"``, ``"left"`` or
        ``"interval"``, or ``frequency_weights`` length mismatches
        ``observations``.
    """
    if analytic_weights is not None:
        raise CapabilityError(CapabilityCode.ANALYTIC_WEIGHTS_UNSUPPORTED, ANALYTIC_WEIGHTS_MESSAGE)
    if truncation is not None:
        raise CapabilityError(CapabilityCode.TRUNCATION_UNSUPPORTED, KEYWORD_MESSAGES["truncation"])
    unsupported = {
        "interval": CapabilityCode.INTERVAL_CENSORING_UNSUPPORTED,
        "left": CapabilityCode.LEFT_CENSORING_UNSUPPORTED,
    }
    if censoring in unsupported:
        raise CapabilityError(unsupported[censoring], KEYWORD_MESSAGES["censoring"])
    if censoring != "right":
        raise ValueError("censoring must be 'right', 'left', or 'interval'")
    values = tuple(observations)
    if any(type(value) not in kinds for value in values):
        raise TypeError(message)
    require_fit_supported(values)
    if frequency_weights is None:
        return values
    weights = tuple(frequency_weights)
    if len(weights) != len(values):
        raise ValueError("frequency_weights must match observations")
    expanded: list[_Observation] = []
    for value, weight in zip(values, weights, strict=True):
        if not is_integer(weight) or weight < 0:
            raise TypeError("frequency_weights must be non-negative integers")
        expanded.extend((value,) * int(weight))
    return tuple(expanded)


def bounded_maximize(
    objective: Callable[[float], float], *, lower: float, upper: float, steps: int = 80
) -> tuple[float, float, bool]:
    """Maximize a finite scalar objective by deterministic golden-section search.

    Returns ``(point, value, at_boundary)``. ``at_boundary`` is true when the
    final point lies within ``1e-6 * (upper - lower)`` of either bound, which
    signals that the search range -- not an interior critical point -- decided
    the result.

    :param objective: the scalar function to maximize; called
        ``steps + 3`` times, deterministically.
    :param lower: left bound of the search interval; must be finite.
    :param upper: right bound of the search interval; must be finite and
        greater than ``lower``.
    :param steps: number of golden-section reductions; defaults to ``80``.
    :returns: ``(point, value, at_boundary)`` -- the maximizing point, the
        objective there, and whether it sits on a bound.
    :raises ValueError: when the bounds are not finite and ordered.

    Example::

        >>> from veridist.families._reliability import bounded_maximize
        >>> point, _, boundary = bounded_maximize(
        ...     lambda x: -(x - 1.0) ** 2, lower=0.0, upper=2.0)
        >>> round(point, 6), boundary
        (1.0, False)
    """

    if not (isfinite(lower) and isfinite(upper) and lower < upper):
        raise ValueError("optimization bounds must be finite and ordered")
    ratio = (5.0**0.5 - 1.0) / 2.0
    left, right = lower, upper
    first, second = right - ratio * (right - left), left + ratio * (right - left)
    first_value, second_value = objective(first), objective(second)
    for _ in range(steps):
        if first_value < second_value:
            left, first, first_value = first, second, second_value
            second = left + ratio * (right - left)
            second_value = objective(second)
        else:
            right, second, second_value = second, first, first_value
            first = right - ratio * (right - left)
            first_value = objective(first)
    point = (left + right) / 2.0
    value = objective(point)
    tolerance = 1e-6 * (upper - lower)
    at_boundary = min(point - lower, upper - point) <= tolerance
    return point, value, at_boundary


# Each expansion at least doubles the bracket width, so this bound is far above
# what any finite hard limit can require; it only guarantees termination.
_MAX_BRACKET_EXPANSIONS = 64


def expand_bracket(
    objective: Callable[[float], float],
    *,
    lower: float,
    upper: float,
    hard_lower: float,
    hard_upper: float,
    steps: int = 80,
) -> tuple[float, float, bool]:
    """Maximize ``objective``, widening a boundary-bound bracket up to a hard limit.

    Starts the search at ``[lower, upper]``. Whenever the golden-section result
    lands on a bound, the side that hit the bound is widened (doubling that
    side's contribution to the interval width) and the search restarts, up to
    ``[hard_lower, hard_upper]``. Returns ``(point, value, boundary_solution)``;
    ``boundary_solution`` is true only when the hard limit is reached and the
    optimum still lies on a bound -- an interior optimum was never found.

    :param objective: the scalar function to maximize; called once per
        golden-section evaluation.
    :param lower: left bound of the starting bracket; must be finite.
    :param upper: right bound of the starting bracket; must be finite and
        greater than ``lower``.
    :param hard_lower: lower hard limit; must be finite and ``<= lower``.
    :param hard_upper: upper hard limit; must be finite and ``>= upper``.
    :param steps: golden-section reductions per bracket; defaults to ``80``.
    :returns: ``(point, value, boundary_solution)``.
    :raises ValueError: when the hard limits do not contain and bound the
        starting bracket.

    Example::

        >>> from veridist.families._reliability import expand_bracket
        >>> point, _, boundary = expand_bracket(
        ...     lambda x: -(x - 50.0) ** 2, lower=0.0, upper=1.0,
        ...     hard_lower=-100.0, hard_upper=100.0)
        >>> round(point, 6), boundary
        (50.0, False)
        >>> point, _, boundary = expand_bracket(
        ...     lambda x: -(x - 5000.0) ** 2, lower=0.0, upper=1.0,
        ...     hard_lower=-100.0, hard_upper=100.0)
        >>> round(point, 6), boundary
        (100.0, True)
    """

    if not (
        isfinite(hard_lower)
        and isfinite(hard_upper)
        and hard_lower <= lower < upper <= hard_upper
    ):
        raise ValueError("hard limits must contain and bound the starting bracket")
    current_lower, current_upper = lower, upper
    point = value = 0.0
    for _ in range(_MAX_BRACKET_EXPANSIONS):
        point, value, at_boundary = bounded_maximize(
            objective, lower=current_lower, upper=current_upper, steps=steps
        )
        if not at_boundary:
            return point, value, False
        width = current_upper - current_lower
        tolerance = 1e-6 * width
        hit_lower = (point - current_lower) <= tolerance
        hit_upper = (current_upper - point) <= tolerance
        next_lower, next_upper = current_lower, current_upper
        expanded = False
        if hit_lower and current_lower > hard_lower:
            next_lower = max(hard_lower, current_lower - width)
            expanded = True
        if hit_upper and current_upper < hard_upper:
            next_upper = min(hard_upper, current_upper + width)
            expanded = True
        if not expanded:
            return point, value, True
        current_lower, current_upper = next_lower, next_upper
    return point, value, True


def positive_support(values: tuple[LifetimeObservation, ...]) -> bool:
    """Return whether all fixed-location reliability times are strictly positive."""

    return all(isfinite(value.time) and value.time > 0.0 for value in values)


def exp_or_inf(exponent: float) -> float:
    """Return ``exp(exponent)``, or ``inf`` instead of ``OverflowError`` when it overflows.

    A log-likelihood that would need ``inf`` here is ``-inf`` in the limit, which
    a maximizer handles; an exception would abort the whole search instead.

    :param exponent: the exponent to evaluate.
    :returns: ``exp(exponent)``, or ``inf`` when the exponent exceeds ``709.0``.

    Example::

        >>> from veridist.families._reliability import exp_or_inf
        >>> exp_or_inf(800.0), round(exp_or_inf(1.0), 6)
        (inf, 2.718282)
    """

    return inf if exponent > 709.0 else exp(exponent)


def is_degenerate_sample(exact: Sequence[float], censored: Sequence[float]) -> bool:
    """Return whether the likelihood is unbounded because every event is identical.

    With one common exact value and every censoring point at or below it, a
    scale parameter can shrink to zero while the likelihood grows without
    bound, so no finite maximum exists.

    :param exact: the exactly observed values (event times).
    :param censored: the right-censoring points.
    :returns: ``True`` when every exact value is identical and no censoring
        point exceeds it.

    Example::

        >>> from veridist.families._reliability import is_degenerate_sample
        >>> is_degenerate_sample((2.0, 2.0), (1.0, 2.0)), is_degenerate_sample((2.0, 2.0), (3.0,))
        (True, False)
    """

    common = exact[0]
    return max(exact) == min(exact) and all(value <= common for value in censored)


def maximize_nested(
    at_outer: Callable[[float], Callable[[float], float]],
    *,
    outer_bounds: tuple[float, float],
    outer_hard_limits: tuple[float, float],
    inner_bounds: tuple[float, float],
    inner_hard_limits: tuple[float, float],
    steps: int = 60,
) -> tuple[float, float, float, bool]:
    """Maximize a two-parameter log-likelihood by profiling out an inner variable.

    ``at_outer(outer)`` returns the log-likelihood as a function of the inner
    variable for that outer value, so quantities that depend only on the outer
    variable are computed once per outer value rather than once per inner one.
    The inner variable is profiled out by a golden-section search, then the
    outer variable is maximized over the profile; both searches widen a
    boundary-bound bracket up to its hard limit with :func:`expand_bracket`.

    Returns ``(outer, inner, value, boundary)``.  ``boundary`` is true when
    either variable still sits on a hard limit at the end, which means that no
    interior optimum was found.

    :param at_outer: maps one outer value to the log-likelihood function of
        the inner variable at that outer value.
    :param outer_bounds: starting ``(lower, upper)`` bracket for the outer
        variable.
    :param outer_hard_limits: hard ``(lower, upper)`` limits containing the
        outer bracket.
    :param inner_bounds: starting ``(lower, upper)`` bracket for the inner
        variable.
    :param inner_hard_limits: hard ``(lower, upper)`` limits containing the
        inner bracket.
    :param steps: golden-section reductions per bracket; defaults to ``60``.
    :returns: ``(outer, inner, value, boundary)`` -- the maximizing pair, the
        log-likelihood there, and whether either variable ended on a hard
        limit.
    :raises ValueError: when a hard limit does not contain and bound its
        starting bracket.

    Example::

        >>> from veridist.families._reliability import maximize_nested
        >>> outer, inner, _, boundary = maximize_nested(
        ...     lambda x: (lambda y: -(x - 2.0) ** 2 - (y - 3.0) ** 2),
        ...     outer_bounds=(-10.0, 10.0), outer_hard_limits=(-100.0, 100.0),
        ...     inner_bounds=(-10.0, 10.0), inner_hard_limits=(-100.0, 100.0))
        >>> round(outer, 6), round(inner, 6), boundary
        (2.0, 3.0, False)
    """

    def profile(outer: float) -> float:
        """Maximize the inner objective at this outer value over its own widened bracket."""
        _, value, _ = expand_bracket(
            at_outer(outer),
            lower=inner_bounds[0],
            upper=inner_bounds[1],
            hard_lower=inner_hard_limits[0],
            hard_upper=inner_hard_limits[1],
            steps=steps,
        )
        return value

    outer, _, outer_boundary = expand_bracket(
        profile,
        lower=outer_bounds[0],
        upper=outer_bounds[1],
        hard_lower=outer_hard_limits[0],
        hard_upper=outer_hard_limits[1],
        steps=steps,
    )
    inner, value, inner_boundary = expand_bracket(
        at_outer(outer),
        lower=inner_bounds[0],
        upper=inner_bounds[1],
        hard_lower=inner_hard_limits[0],
        hard_upper=inner_hard_limits[1],
        steps=steps,
    )
    return outer, inner, value, outer_boundary or inner_boundary
