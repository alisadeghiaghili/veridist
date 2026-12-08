"""Typed domain value objects: the observations every fit takes.

The package exposes two parallel families of frozen observation types.  The
:class:`~veridist.domain.lifetimes` types describe a non-negative duration for the
positive-support families (exponential, Weibull, lognormal, gamma); the
:class:`~veridist.domain.values` types describe a finite real measurement for the
whole-real-line families (normal, right Gumbel).  Each family has four kinds — exact,
right-censored, left-censored and interval-censored — and every kind may carry a
truncation window ``(truncation_lower, truncation_upper]`` whose ends are open (``None``)
when that side is not truncated.  Every constructor validates its input strictly:
``TypeError`` for a value of the wrong kind (including ``bool``), ``ValueError`` for a
value the kind cannot represent (non-finite, negative where the support forbids it, or
excluded by the observation's own truncation window).  Equality, hash and pickle are
defined over the normalised fields, and an observation without a window keeps the state,
``repr`` and hash of the types before truncation existed (see
:mod:`veridist.domain._truncation`).

:func:`lifetimes_from_arrays` / :func:`values_from_arrays` build tuples from two parallel
value/status columns, and :func:`lifetimes_from_columns` / :func:`values_from_columns` add
left- and interval-censored rows, an interval upper bound and per-row truncation windows.
:class:`~veridist.domain.coarsening.CoarseningAssumption` records the non-informative
coarsening assumption that every censored or truncated likelihood contribution rests on.

Example::

    >>> from veridist.domain import ExactLifetime, RightCensoredValue, lifetimes_from_arrays
    >>> lifetimes_from_arrays([1.0, 2.0], [1, 0])
    (ExactLifetime(time=1.0), RightCensoredLifetime(time=2.0))
    >>> ExactLifetime(5)
    ExactLifetime(time=5.0)
    >>> RightCensoredValue(2.5)
    RightCensoredValue(value=2.5)
"""

from veridist.domain.arrays import (
    lifetimes_from_arrays,
    lifetimes_from_columns,
    values_from_arrays,
    values_from_columns,
)
from veridist.domain.coarsening import CoarseningAssumption
from veridist.domain.lifetimes import (
    AnyLifetimeObservation,
    ExactLifetime,
    IntervalCensoredLifetime,
    LeftCensoredLifetime,
    LifetimeObservation,
    RightCensoredLifetime,
)
from veridist.domain.values import (
    AnyRealObservation,
    ExactValue,
    IntervalCensoredValue,
    LeftCensoredValue,
    RealObservation,
    RightCensoredValue,
)

__all__ = [
    "AnyLifetimeObservation",
    "AnyRealObservation",
    "CoarseningAssumption",
    "ExactLifetime",
    "ExactValue",
    "IntervalCensoredLifetime",
    "IntervalCensoredValue",
    "LeftCensoredLifetime",
    "LeftCensoredValue",
    "LifetimeObservation",
    "RealObservation",
    "RightCensoredLifetime",
    "RightCensoredValue",
    "lifetimes_from_arrays",
    "lifetimes_from_columns",
    "values_from_arrays",
    "values_from_columns",
]
