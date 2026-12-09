"""Statistical primitives: the reduction kernels and the log-probability subsystem.

This package is the numerical heart of :mod:`veridist`.  It re-exports the
chunk-wise log-likelihood reducers
(:func:`~veridist.statistics.exponential.reduce_exponential_chunks`,
:func:`~veridist.statistics.lifetime_log_likelihood.reduce_lifetime_log_likelihood_chunks`,
:func:`~veridist.statistics.lifetime_log_likelihood.reduce_value_log_likelihood_chunks` and
:func:`~veridist.statistics.log_likelihood.reduce_log_likelihood_chunks`) with their result and
state types, and keeps the evaluation kernels themselves in private modules:

* :mod:`veridist.statistics.distributions` and
  :mod:`veridist.statistics.log_density` — the scalar and array density, cdf, sf, ppf and
  sample kernels of the six families;
* :mod:`veridist.statistics._logprob`, :mod:`veridist.statistics._loggamma`,
  :mod:`veridist.statistics._logmath`, :mod:`veridist.statistics._logerrors` and
  :mod:`veridist.statistics._special` — the vectorised log-domain kernels (log cdf, log sf,
  log window), the regularised incomplete gamma ratios, the shared log-domain helpers, the
  typed refusals and the digamma/trigamma pair, whose error bounds are pinned against
  50-digit ``mpmath`` references in ``tests/reference`` and ``tests/unit``;
* :mod:`veridist.statistics._vectorized` — the array-argument handling and numpy-native
  kernels behind the array forms of the distribution operations;
* :mod:`veridist.statistics._log_contributions` — the per-observation log-likelihood
  contributions of the reducers.

Nothing here forms a probability and then takes its logarithm, and no request a kernel
cannot serve is ever a silent NaN: refusals carry the closed code set of
:class:`~veridist.statistics._logerrors.LogProbabilityErrorCode`.

Example::

    >>> from veridist.statistics import LogLikelihoodErrorCode
    >>> LogLikelihoodErrorCode.OBSERVATION_LIMIT_EXCEEDED == "observation_limit_exceeded"
    True
"""

from veridist.statistics.exponential import (
    ExponentialCheckpointReducer,
    ExponentialReductionState,
    reduce_exponential_chunks,
)
from veridist.statistics.lifetime_log_likelihood import (
    reduce_lifetime_log_likelihood_chunks,
    reduce_value_log_likelihood_chunks,
)
from veridist.statistics.log_likelihood import (
    LogLikelihoodErrorCode,
    LogLikelihoodFailure,
    LogLikelihoodResult,
    LogLikelihoodState,
    LogLikelihoodSuccess,
    reduce_log_likelihood_chunks,
)

__all__ = [
    "ExponentialCheckpointReducer",
    "ExponentialReductionState",
    "LogLikelihoodErrorCode",
    "LogLikelihoodFailure",
    "LogLikelihoodResult",
    "LogLikelihoodState",
    "LogLikelihoodSuccess",
    "reduce_exponential_chunks",
    "reduce_lifetime_log_likelihood_chunks",
    "reduce_log_likelihood_chunks",
    "reduce_value_log_likelihood_chunks",
]
