"""Closed-form exponential rate MLE for exact and right-censored lifetimes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isclose, isfinite, log
from types import MappingProxyType
from typing import Final

from veridist.domain.lifetimes import LifetimeObservation
from veridist.engine.streaming import StreamSource, iter_stream
from veridist.families.registry import FamilyId
from veridist.families.uncertainty import (
    FitUncertainty,
    UncertaintyUnavailable,
    exponential_uncertainty,
)
from veridist.statistics.exponential import (
    ExponentialReductionState,
    _ReductionOverflow,
    reduce_exponential_chunks,
)


class ExponentialFitFailureCode(StrEnum):
    """Stable, locale-neutral reasons that no finite point estimate exists.

    Each member names the exact condition that produced it:

    ``EMPTY_SAMPLE``
        no observations were admitted -- the input was empty, or a one-shot
        iterator had already been exhausted when the fit acquired it.
    ``NO_OBSERVED_EVENTS``
        observations were admitted but none was an
        :class:`~veridist.domain.lifetimes.ExactLifetime`; with only
        right-censored times the likelihood decreases in the rate, so its
        supremum is never attained at a positive rate.
    ``UNBOUNDED_LIKELIHOOD``
        at least one event was observed but the summed event time is exactly
        ``0.0`` (every event time is zero), so the ``rate ** event_count``
        factor of the likelihood grows without bound.
    ``NUMERICAL_OVERFLOW``
        the reduction overflowed -- the summed time is not representable and
        the failure carries ``total_time=None`` -- or the computed rate, mean
        or log-likelihood is not finite.
    """

    EMPTY_SAMPLE = "EMPTY_SAMPLE"
    NO_OBSERVED_EVENTS = "NO_OBSERVED_EVENTS"
    UNBOUNDED_LIKELIHOOD = "UNBOUNDED_LIKELIHOOD"
    NUMERICAL_OVERFLOW = "NUMERICAL_OVERFLOW"


FailureFactValidator = Callable[[int, int, float | None], bool]


def _valid_empty_sample(observation_count: int, event_count: int, total_time: float | None) -> bool:
    """Return whether the facts match ``EMPTY_SAMPLE``: no rows, no events, total time ``0.0``."""
    return (
        observation_count == 0
        and event_count == 0
        and type(total_time) is float
        and total_time == 0.0
    )


def _valid_no_observed_events(
    observation_count: int, event_count: int, total_time: float | None
) -> bool:
    """Return whether the facts match ``NO_OBSERVED_EVENTS``: rows but no
    events, with a finite non-negative total time."""
    return (
        observation_count > 0
        and event_count == 0
        and isinstance(total_time, float)
        and total_time >= 0.0
        and isfinite(total_time)
    )


def _valid_unbounded_likelihood(
    observation_count: int, event_count: int, total_time: float | None
) -> bool:
    """Return whether the facts match ``UNBOUNDED_LIKELIHOOD``: events
    observed but the total time is exactly ``0.0``."""
    return (
        observation_count > 0
        and event_count > 0
        and type(total_time) is float
        and total_time == 0.0
    )


def _valid_numerical_overflow(
    observation_count: int, event_count: int, total_time: float | None
) -> bool:
    """Return whether the facts match ``NUMERICAL_OVERFLOW``: rows observed
    and the summed time not representable (``None``)."""
    return observation_count > 0 and total_time is None


_FAILURE_FACT_VALIDATORS: Final[Mapping[ExponentialFitFailureCode, FailureFactValidator]] = (
    MappingProxyType(
        {
            ExponentialFitFailureCode.EMPTY_SAMPLE: _valid_empty_sample,
            ExponentialFitFailureCode.NO_OBSERVED_EVENTS: _valid_no_observed_events,
            ExponentialFitFailureCode.UNBOUNDED_LIKELIHOOD: _valid_unbounded_likelihood,
            ExponentialFitFailureCode.NUMERICAL_OVERFLOW: _valid_numerical_overflow,
        }
    )
)


@dataclass(frozen=True, slots=True)
class ExponentialFitProvenance:
    """Closed reduction facts that deliberately contain no source locator or rows."""

    accumulator_schema_version: str = "1"
    state_complexity: str = "O(1)"
    reduction_order: str = "canonical_input_order"
    partition_order_contract: str = "tolerance_only"
    raw_data_retained: bool = False

    def __post_init__(self) -> None:
        """Enforce the fixed provenance facts of the vertical contract;
        any deviation raises ``ValueError``."""
        if (
            self.accumulator_schema_version != "1"
            or self.state_complexity != "O(1)"
            or self.reduction_order != "canonical_input_order"
            or self.partition_order_contract != "tolerance_only"
            or self.raw_data_retained is not False
        ):
            raise ValueError("exponential provenance facts are fixed by the vertical contract")


@dataclass(frozen=True, slots=True)
class ExponentialFitSuccess:
    """A finite rate-only exponential MLE with declared capability facts.

    Satisfies :class:`~veridist.families.results.FitSuccess`: ``parameters`` is
    ``{"rate": rate}`` and ``converged`` is always ``True`` (the closed-form MLE
    has no optimizer).
    """

    rate: float
    observation_count: int
    event_count: int
    total_time: float
    mean: float
    log_likelihood: float
    censored_count: int
    provenance: ExponentialFitProvenance = ExponentialFitProvenance()
    family: FamilyId = FamilyId.EXPONENTIAL
    parameterization: str = "rate"
    location: float = 0.0
    inference: str = "not_provided"
    censoring_assumption: str = "independent_right_censoring"

    def __post_init__(self) -> None:
        """Validate every declared field: finite positive rate, consistent
        counts, and the rate, mean and log-likelihood exactly matching the
        sufficient statistics."""
        if not isfinite(self.rate) or self.rate <= 0.0:
            raise ValueError("rate must be finite and positive")
        for name, value in (
            ("observation_count", self.observation_count),
            ("event_count", self.event_count),
            ("censored_count", self.censored_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.event_count + self.censored_count != self.observation_count:
            raise ValueError("event and censored counts must equal observation count")
        if not isfinite(self.total_time) or self.total_time <= 0.0:
            raise ValueError("total_time must be finite and positive")
        if not isclose(self.rate, self.event_count / self.total_time, rel_tol=1e-15, abs_tol=0.0):
            raise ValueError("rate must equal event count divided by total time")
        if not isclose(self.mean, 1.0 / self.rate, rel_tol=1e-15, abs_tol=0.0):
            raise ValueError("mean must equal inverse rate")
        expected_likelihood = self.event_count * log(self.rate) - self.rate * self.total_time
        if not isclose(self.log_likelihood, expected_likelihood, rel_tol=1e-15, abs_tol=0.0):
            raise ValueError("log_likelihood does not match declared sufficient statistics")
        if (
            type(self.provenance) is not ExponentialFitProvenance
            or self.family != "exponential"
            or self.parameterization != "rate"
            or self.location != 0.0
            or self.inference != "not_provided"
            or self.censoring_assumption != "independent_right_censoring"
        ):
            raise ValueError("exponential capability facts are fixed by the vertical contract")
        object.__setattr__(self, "family", FamilyId.EXPONENTIAL)

    @property
    def parameters(self) -> Mapping[str, float]:
        """The fitted parameters under their canonical registry names, read-only."""

        return MappingProxyType({"rate": self.rate})

    def uncertainty(self) -> FitUncertainty | UncertaintyUnavailable:
        """Covariance, standard errors and confidence intervals of the fit.

        Computed from the sufficient statistics (event count and total time), so nothing
        beyond them is retained.  Besides the Wald and profile intervals, uncensored data
        also admit ``method="exact"``.
        """

        return exponential_uncertainty(
            self.rate, self.event_count, self.total_time, self.censored_count
        )

    @property
    def converged(self) -> bool:
        """Always ``True``: the closed-form estimate involves no iteration."""

        return True


@dataclass(frozen=True, slots=True)
class ExponentialFitFailure:
    """A typed statistical non-estimate, distinct from an engine failure.

    Satisfies :class:`~veridist.families.results.FitFailure`.
    """

    code: ExponentialFitFailureCode
    observation_count: int
    event_count: int
    total_time: float | None

    @property
    def family(self) -> FamilyId:
        """The family this failure belongs to."""

        return FamilyId.EXPONENTIAL

    @property
    def censored_count(self) -> int:
        """The number of right-censored observations offered."""

        return self.observation_count - self.event_count

    def __post_init__(self) -> None:
        """Validate the typed code and facts: counts non-negative and
        consistent with ``code`` via ``_FAILURE_FACT_VALIDATORS``."""
        if type(self.code) is not ExponentialFitFailureCode:
            raise TypeError("code must be an ExponentialFitFailureCode")
        if self.total_time is not None and type(self.total_time) is not float:
            raise TypeError("total_time must be a built-in float or None")
        for name, value in (
            ("observation_count", self.observation_count),
            ("event_count", self.event_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.event_count > self.observation_count:
            raise ValueError("event_count cannot exceed observation_count")
        valid = _FAILURE_FACT_VALIDATORS[self.code](
            self.observation_count, self.event_count, self.total_time
        )
        if not valid:
            raise ValueError("failure facts are inconsistent with its code")


ExponentialFit = ExponentialFitSuccess | ExponentialFitFailure


def fit_exponential(observations: Iterable[LifetimeObservation]) -> ExponentialFit:
    """Fit the fixed-location exponential rate by its closed-form likelihood MLE.

    The estimator is closed form -- ``rate = event_count / total_time``,
    ``mean = 1 / rate`` and ``log_likelihood = event_count * log(rate) -
    rate * total_time`` -- so there is no optimizer, no iteration and no
    search range: a success always reports ``converged=True``, and the only
    other outcomes are the typed failures below.  ``observations`` is
    consumed once.  A one-shot iterator that was already exhausted (for
    example a generator that was iterated earlier) looks exactly like an
    empty sample, so the result is an ``EMPTY_SAMPLE`` failure rather than an
    error.  Pass a re-iterable collection, or wrap the stream in
    :class:`~veridist.engine.streaming.IterableDataSource`, when the number
    of passes must be enforced and a second acquisition must fail loudly.

    Accepted observations are :class:`~veridist.domain.lifetimes.ExactLifetime`
    (an observed event) and
    :class:`~veridist.domain.lifetimes.RightCensoredLifetime` (an event known
    only to exceed its time, under independent right censoring); any other
    observation raises ``TypeError``.  This fit takes no keyword options --
    not even ``frequency_weights``; use :func:`fit_exponential_chunks` for
    ragged chunk input.

    :param observations: iterable of lifetime observations; consumed exactly once.
    :returns: :class:`ExponentialFitSuccess` carrying the rate, the sufficient
        statistics and the fixed capability facts, or an
        :class:`ExponentialFitFailure` whose ``code`` is one of (exact
        conditions in :class:`ExponentialFitFailureCode`):
        ``EMPTY_SAMPLE`` (no observations offered), ``NO_OBSERVED_EVENTS``
        (every observation right-censored), ``UNBOUNDED_LIKELIHOOD`` (events
        observed but every event time exactly ``0.0``) or
        ``NUMERICAL_OVERFLOW`` (reduction overflow or a non-finite rate, mean
        or log-likelihood; ``total_time`` is then ``None``).
    :raises TypeError: when an observation is not an ``ExactLifetime`` or a
        ``RightCensoredLifetime``.

    Example::

        >>> from veridist import ExactLifetime, RightCensoredLifetime, fit_exponential
        >>> fit = fit_exponential([ExactLifetime(t) for t in (1.0, 2.0, 4.0)])
        >>> round(fit.rate, 6), round(fit.mean, 6)
        (0.428571, 2.333333)
        >>> fit.converged
        True
        >>> print(fit_exponential([RightCensoredLifetime(3.0)]).code)
        NO_OBSERVED_EVENTS
        >>> print(fit_exponential([ExactLifetime(0.0)]).code)
        UNBOUNDED_LIKELIHOOD
    """

    return fit_exponential_chunks((observations,))


def fit_exponential_chunks(
    chunks: StreamSource[Iterable[LifetimeObservation]] | Iterable[Iterable[LifetimeObservation]],
) -> ExponentialFit:
    """Fit from ragged chunks without retaining raw observations or chunk payloads.

    Same closed-form estimator and same failure taxonomy as
    :func:`fit_exponential`, but the input is a sequence of chunks (or a
    stream source) that is reduced in fixed state, so memory does not grow
    with the number of observations.

    ``chunks`` is consumed once. An already exhausted one-shot iterator yields
    no chunks and therefore an ``EMPTY_SAMPLE`` failure, not an error; the
    library cannot tell it apart from an empty input. To enforce single-pass
    semantics (a second acquisition raises ``PASS_BUDGET_EXCEEDED``), pass the
    chunks through :class:`~veridist.engine.streaming.IterableDataSource`.

    :param chunks: iterable of iterables of lifetime observations, or a
        :class:`~veridist.engine.streaming.StreamSource` of such chunks;
        consumed exactly once.
    :returns: the same :data:`ExponentialFit` as :func:`fit_exponential`,
        including ``NUMERICAL_OVERFLOW`` when the chunk reduction overflows.
    :raises TypeError: when an observation is not a lifetime observation.

    Example::

        >>> from veridist import ExactLifetime
        >>> from veridist.families import fit_exponential_chunks
        >>> fit = fit_exponential_chunks([[ExactLifetime(1.0)], [ExactLifetime(3.0)]])
        >>> round(fit.rate, 6)
        0.5
    """

    try:
        state = reduce_exponential_chunks(iter_stream(chunks))
    except _ReductionOverflow as error:
        return ExponentialFitFailure(
            ExponentialFitFailureCode.NUMERICAL_OVERFLOW,
            error.observation_count,
            error.event_count,
            None,
        )
    return fit_exponential_reduction_state(state)


def fit_exponential_reduction_state(state: ExponentialReductionState) -> ExponentialFit:
    """Finalize a fixed-state streaming reduction without retaining samples.

    Turns the closed reduction state (observation count, event count, summed
    time) into the final :data:`ExponentialFit`: a closed-form success when
    the facts admit one, the matching typed failure otherwise.  The check
    order is ``EMPTY_SAMPLE``, ``NO_OBSERVED_EVENTS``,
    ``UNBOUNDED_LIKELIHOOD``, then a finite positive rate, mean and
    log-likelihood (``NUMERICAL_OVERFLOW`` otherwise).

    :param state: the reduction state produced by
        :func:`~veridist.statistics.exponential.reduce_exponential_chunks`;
        must be exactly that type.
    :returns: :class:`ExponentialFitSuccess` when at least one event was
        observed and the summed time is a finite positive float with a finite
        rate, mean and log-likelihood; otherwise an :class:`ExponentialFitFailure`.
    :raises TypeError: when ``state`` is not an ``ExponentialReductionState``.

    Example::

        >>> from veridist import ExactLifetime
        >>> from veridist.statistics.exponential import reduce_exponential_chunks
        >>> state = reduce_exponential_chunks([[ExactLifetime(1.0), ExactLifetime(3.0)]])
        >>> round(fit_exponential_reduction_state(state).rate, 6)
        0.5
    """

    if type(state) is not ExponentialReductionState:
        raise TypeError("state must be ExponentialReductionState")
    try:
        total_time = state.summed_time
    except _ReductionOverflow:
        return ExponentialFitFailure(
            ExponentialFitFailureCode.NUMERICAL_OVERFLOW,
            state.observation_count,
            state.event_count,
            None,
        )
    count = state.observation_count
    events = state.event_count
    if count == 0:
        return ExponentialFitFailure(ExponentialFitFailureCode.EMPTY_SAMPLE, 0, 0, 0.0)
    if events == 0:
        return ExponentialFitFailure(
            ExponentialFitFailureCode.NO_OBSERVED_EVENTS, count, events, total_time
        )
    if total_time == 0.0:
        return ExponentialFitFailure(
            ExponentialFitFailureCode.UNBOUNDED_LIKELIHOOD, count, events, total_time
        )
    rate = events / total_time
    if not isfinite(rate) or rate <= 0.0:
        return ExponentialFitFailure(
            ExponentialFitFailureCode.NUMERICAL_OVERFLOW, count, events, None
        )
    mean = 1.0 / rate
    log_rate = log(rate)
    log_likelihood = events * log_rate - rate * total_time
    if not isfinite(mean) or not isfinite(log_rate) or not isfinite(log_likelihood):
        return ExponentialFitFailure(
            ExponentialFitFailureCode.NUMERICAL_OVERFLOW, count, events, None
        )
    return ExponentialFitSuccess(
        rate,
        count,
        events,
        total_time,
        mean,
        log_likelihood,
        count - events,
        ExponentialFitProvenance(),
    )


__all__ = [
    "ExponentialFit",
    "ExponentialFitFailure",
    "ExponentialFitFailureCode",
    "ExponentialFitProvenance",
    "ExponentialFitSuccess",
    "fit_exponential",
    "fit_exponential_chunks",
    "fit_exponential_reduction_state",
]
