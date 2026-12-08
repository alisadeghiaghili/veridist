"""The interface every fit result shares, whatever the family.

A fit returns either a success or a failure.  The two :class:`typing.Protocol`
types below describe what every success and every failure class exposes, so
code that handles a fit generically (reporting, model comparison, a loop over
families) does not need to know which family produced it.  Both are
``runtime_checkable``: ``isinstance(result, FitSuccess)`` distinguishes a
success from a failure.

The family-specific attributes (``rate``, ``shape``, ``scale``, ``mu_log``,
``sigma_log``, ``mu``, ``sigma``, ``location``) remain on the concrete classes.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from veridist.families.registry import FamilyId

if TYPE_CHECKING:
    from veridist.families.uncertainty import FitUncertainty, UncertaintyUnavailable


@runtime_checkable
class FitSuccess(Protocol):
    """A fit that produced a point estimate.

    ``parameters`` is a read-only mapping from the canonical registry parameter
    names of ``family`` to the fitted values, in registry order.  ``converged``
    is truthful: it is ``True`` only for an interior optimum (a result found at
    the edge of the search range is reported as a failure instead).
    ``event_count`` is the number of exact observations and ``censored_count``
    the number of right-censored ones, so
    ``observation_count == event_count + censored_count``.

    ``uncertainty`` is the covariance, standard errors, confidence intervals and derived
    quantities of the fit (see :mod:`veridist.families.uncertainty`), computed on first access;
    it is an :class:`~veridist.families.uncertainty.UncertaintyUnavailable` value, never an
    exception, when the observed information cannot be inverted.  The computation is
    cached per parameter vector by the fit's evidence
    (:mod:`veridist.families._evidence`), so repeated reads of one result are free.

    Example::

        >>> from veridist.domain.lifetimes import ExactLifetime
        >>> from veridist.families import FitSuccess, fit
        >>> result = fit("exponential", [ExactLifetime(1.0), ExactLifetime(2.0),
        ...                              ExactLifetime(3.0), ExactLifetime(4.0)])
        >>> isinstance(result, FitSuccess)
        True
        >>> result.parameters["rate"]
        0.4
    """

    @property
    def family(self) -> FamilyId:
        """The :class:`~veridist.families.registry.FamilyId` that produced the fit."""
        ...

    @property
    def parameters(self) -> Mapping[str, float]:
        """Read-only mapping from canonical registry parameter names to fitted values,
        in registry order.
        """
        ...

    @property
    def log_likelihood(self) -> float:
        """The censored log-likelihood of the observations at the fitted parameters."""
        ...

    @property
    def observation_count(self) -> int:
        """Total observations offered: ``event_count + censored_count``."""
        ...

    @property
    def event_count(self) -> int:
        """Number of exactly observed values."""
        ...

    @property
    def censored_count(self) -> int:
        """Number of right-censored observations."""
        ...

    @property
    def converged(self) -> bool:
        """``True`` only for an interior optimum; an edge solution is a failure instead."""
        ...

    def uncertainty(self) -> FitUncertainty | UncertaintyUnavailable:
        """The fit's :class:`~veridist.families.uncertainty.FitUncertainty`, or the typed
        :class:`~veridist.families.uncertainty.UncertaintyUnavailable` saying why none is
        reported; computed on first access and cached per parameter vector.
        """
        ...


@runtime_checkable
class FitFailure(Protocol):
    """A fit that declined to report a point estimate, with the reason as ``code``.

    ``code`` is a member of a family-specific :class:`~enum.StrEnum` whose
    values are stable, locale-neutral strings such as ``"EMPTY_SAMPLE"``,
    ``"DEGENERATE_SAMPLE"`` or ``"BOUNDARY_SOLUTION"``.  The counts describe
    the data that was offered.

    Every family enumerates ``EMPTY_SAMPLE`` (no observations were admitted — an
    already exhausted one-shot iterator looks exactly like an empty sample) and
    ``NO_OBSERVED_EVENTS`` (every observation is right-censored, so no event time
    exists).  On top of those:

    * ``exponential`` adds ``UNBOUNDED_LIKELIHOOD`` (every event at time zero, so the
      total time on test is zero and the likelihood grows without bound in the rate)
      and ``NUMERICAL_OVERFLOW`` (the total time on test overflowed during the
      streaming reduction);
    * ``gamma``, ``weibull_min`` and ``lognormal`` add ``INVALID_SUPPORT`` (the sample
      carries a non-positive time), ``OPTIMIZER_EXHAUSTED`` (the iterative optimizer
      used up its budget without converging), ``DEGENERATE_SAMPLE`` (every exact time
      identical, so the likelihood is unbounded when the shape is estimated) and
      ``BOUNDARY_SOLUTION`` (the optimum sits at the edge of the search range);
    * ``normal`` and ``gumbel_right`` add ``OPTIMIZER_EXHAUSTED``,
      ``DEGENERATE_SAMPLE`` and ``BOUNDARY_SOLUTION`` — they live on the real line, so
      no support violation is possible there.

    Example::

        >>> from veridist.families import FitFailure, fit
        >>> failure = fit("exponential", [])
        >>> isinstance(failure, FitFailure), failure.code.value
        (True, 'EMPTY_SAMPLE')
    """

    @property
    def family(self) -> FamilyId:
        """The :class:`~veridist.families.registry.FamilyId` the decline belongs to."""
        ...

    @property
    def code(self) -> StrEnum:
        """The family-specific failure code; see the class docstring for the taxonomy."""
        ...

    @property
    def observation_count(self) -> int:
        """Total observations offered: ``event_count + censored_count``."""
        ...

    @property
    def event_count(self) -> int:
        """Number of exactly observed values among the offered data."""
        ...

    @property
    def censored_count(self) -> int:
        """Number of right-censored observations among the offered data."""
        ...


__all__ = ["FitFailure", "FitSuccess"]
