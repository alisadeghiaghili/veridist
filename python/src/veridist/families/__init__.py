"""Distribution family definitions: fits, result contracts and uncertainty.

This package is the public surface of the family layer.  It re-exports:

* the per-family maximum-likelihood fits (:func:`fit_normal`, :func:`fit_gamma`,
  :func:`fit_weibull`, :func:`fit_lognormal`, :func:`fit_gumbel_right`,
  :func:`fit_exponential` and its chunked form :func:`fit_exponential_chunks`)
  and the dispatcher :func:`fit`, which selects a family by
  :class:`~veridist.families.registry.FamilyId` or its string value;
* the result protocols :class:`FitSuccess` and :class:`FitFailure` that every
  family's result satisfies whatever the family, plus the concrete success and
  failure classes with their per-family failure-code enums;
* the uncertainty objects returned by ``result.uncertainty()``:
  :class:`FitUncertainty` (covariance, standard errors, Wald / profile / exact
  intervals and derived quantities), :class:`ParameterInterval`,
  :class:`DerivedEstimate`, and the typed absence :class:`UncertaintyUnavailable`
  with its :class:`UncertaintyUnavailableReason` codes.

A fit result never raises for a statistical non-estimate: it returns a
:class:`FitFailure` whose ``code`` is a stable, locale-neutral string.  The
uncertainty of a success is computed lazily on first access and cached on the
result, and is an :class:`UncertaintyUnavailable` value — never an exception —
when the observed information cannot be inverted.

Example::

    >>> from veridist.domain.lifetimes import ExactLifetime
    >>> from veridist.families import FitSuccess, fit
    >>> result = fit("exponential", [ExactLifetime(1.0), ExactLifetime(2.0),
    ...                              ExactLifetime(3.0), ExactLifetime(4.0)])
    >>> isinstance(result, FitSuccess), result.rate, result.observation_count
    (True, 0.4, 4)
"""

from veridist.families.dispatch import fit
from veridist.families.exponential import (
    ExponentialFit,
    ExponentialFitFailure,
    ExponentialFitFailureCode,
    ExponentialFitProvenance,
    ExponentialFitSuccess,
    fit_exponential,
    fit_exponential_chunks,
)
from veridist.families.gamma import (
    GammaFit,
    GammaFitFailure,
    GammaFitFailureCode,
    GammaFitSuccess,
    fit_gamma,
)
from veridist.families.gumbel import (
    GumbelFit,
    GumbelFitFailure,
    GumbelFitFailureCode,
    GumbelFitSuccess,
    fit_gumbel_right,
)
from veridist.families.lognormal import (
    LognormalFit,
    LognormalFitFailure,
    LognormalFitFailureCode,
    LognormalFitSuccess,
    fit_lognormal,
)
from veridist.families.normal import (
    NormalFit,
    NormalFitFailure,
    NormalFitFailureCode,
    NormalFitSuccess,
    fit_normal,
)
from veridist.families.results import FitFailure, FitSuccess
from veridist.families.uncertainty import (
    DerivedEstimate,
    FitUncertainty,
    ParameterInterval,
    UncertaintyUnavailable,
    UncertaintyUnavailableReason,
)
from veridist.families.weibull import (
    WeibullFit,
    WeibullFitFailure,
    WeibullFitFailureCode,
    WeibullFitSuccess,
    fit_weibull,
)

__all__ = [
    "DerivedEstimate",
    "ExponentialFit",
    "ExponentialFitFailure",
    "ExponentialFitFailureCode",
    "ExponentialFitProvenance",
    "ExponentialFitSuccess",
    "FitFailure",
    "FitSuccess",
    "FitUncertainty",
    "GammaFit",
    "GammaFitFailure",
    "GammaFitFailureCode",
    "GammaFitSuccess",
    "GumbelFit",
    "GumbelFitFailure",
    "GumbelFitFailureCode",
    "GumbelFitSuccess",
    "LognormalFit",
    "LognormalFitFailure",
    "LognormalFitFailureCode",
    "LognormalFitSuccess",
    "NormalFit",
    "NormalFitFailure",
    "NormalFitFailureCode",
    "NormalFitSuccess",
    "ParameterInterval",
    "UncertaintyUnavailable",
    "UncertaintyUnavailableReason",
    "WeibullFit",
    "WeibullFitFailure",
    "WeibullFitFailureCode",
    "WeibullFitSuccess",
    "fit",
    "fit_exponential",
    "fit_exponential_chunks",
    "fit_gamma",
    "fit_gumbel_right",
    "fit_lognormal",
    "fit_normal",
    "fit_weibull",
]
