"""Veridist's public API: fits, distribution operations, observations and CSV entry points.

The top level is the documented user API. Engine, provenance and delivery
internals stay in their submodules (``veridist.engine`` and friends). The
package imports only the standard library; ``numpy`` is loaded on first use of
an array operation. Fits of exact data that does not fit in memory are the
separate public namespace ``veridist.scale``, which is not exported here.

Beyond the top level, the user API lives in two further submodules that are
imported from their own namespace (``from veridist.inference import ...``,
never from the top level): ``veridist.inference`` provides the small inference
cells — ``refit_monte_carlo_gof``, ``bootstrap_interval`` with
``BootstrapInterval``, ``assess_families``, ``compare_models`` and
``information_criteria``, with their typed failures such as
``MonteCarloRefitFailure`` — and ``veridist.scale`` provides the large-data
fits and their large-n goodness of fit.

The remaining user-facing surfaces are reached the same way, from their own
namespaces: ``veridist.reporting`` renders explicit-locale, fully escaped HTML
reports for closed-catalog results (``render_exponential_report`` and
``ReportLocale``), and ``veridist.adapters`` carries the strict sequential CSV
lifetime ingestion adapter (``CsvLifetimeAdapter`` and its schema, limits and
typed failure taxonomy). ``veridist.execution`` owns the single-pass and
checkpointed CSV orchestration whose entry points are re-exported here.

Example::

    >>> import veridist
    >>> veridist.__version__
    '2.4.0'
    >>> veridist.fit_exponential_csv.__name__
    'fit_exponential_csv'
"""

__version__ = "2.4.0"

from veridist.adapters.csv_lifetimes import CsvLifetimeLimits, CsvLifetimeSchema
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
from veridist.engine.data_source import DataSourceMetadata, Replayability
from veridist.engine.errors import CapabilityError, EngineContractError, VeridistError
from veridist.engine.provenance import PublicSourceId
from veridist.engine.streaming import IterableDataSource, StreamSource, StreamSourceError
from veridist.execution import (
    ExponentialSourceFitResult,
    create_checkpointed_csv_store,
    fit_exponential_checkpointed_chunks,
    fit_exponential_checkpointed_csv,
    fit_exponential_csv,
)
from veridist.families.dispatch import fit
from veridist.families.exponential import fit_exponential
from veridist.families.gamma import fit_gamma
from veridist.families.gumbel import fit_gumbel_right
from veridist.families.lognormal import fit_lognormal
from veridist.families.normal import fit_normal
from veridist.families.registry import FamilyId
from veridist.families.results import FitFailure, FitSuccess
from veridist.families.weibull import fit_weibull
from veridist.statistics.distributions import cdf, logpdf, ppf, sample, sf
from veridist.statistics.lifetime_log_likelihood import (
    reduce_lifetime_log_likelihood_chunks,
    reduce_value_log_likelihood_chunks,
)
from veridist.statistics.log_likelihood import reduce_log_likelihood_chunks

__all__ = [
    "__version__",
    "AnyLifetimeObservation",
    "AnyRealObservation",
    "CapabilityError",
    "CoarseningAssumption",
    "CsvLifetimeLimits",
    "CsvLifetimeSchema",
    "DataSourceMetadata",
    "EngineContractError",
    "ExactLifetime",
    "ExactValue",
    "ExponentialSourceFitResult",
    "FamilyId",
    "FitFailure",
    "FitSuccess",
    "IntervalCensoredLifetime",
    "IntervalCensoredValue",
    "IterableDataSource",
    "LeftCensoredLifetime",
    "LeftCensoredValue",
    "LifetimeObservation",
    "PublicSourceId",
    "RealObservation",
    "Replayability",
    "RightCensoredLifetime",
    "RightCensoredValue",
    "StreamSource",
    "StreamSourceError",
    "VeridistError",
    "cdf",
    "create_checkpointed_csv_store",
    "fit",
    "fit_exponential",
    "fit_exponential_checkpointed_chunks",
    "fit_exponential_checkpointed_csv",
    "fit_exponential_csv",
    "fit_gamma",
    "fit_gumbel_right",
    "fit_lognormal",
    "fit_normal",
    "fit_weibull",
    "lifetimes_from_arrays",
    "lifetimes_from_columns",
    "logpdf",
    "ppf",
    "reduce_lifetime_log_likelihood_chunks",
    "reduce_log_likelihood_chunks",
    "reduce_value_log_likelihood_chunks",
    "sample",
    "sf",
    "values_from_arrays",
    "values_from_columns",
]
