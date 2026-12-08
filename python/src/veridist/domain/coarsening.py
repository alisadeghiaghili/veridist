"""The assumption behind every censored or truncated likelihood.

Censoring and truncation are per-observation coarsening of the exact value, and each
likelihood contribution of a censored or truncated observation assumes that the coarsening is
non-informative: the censoring and truncation mechanism is independent of the lifetime (or
value) given what the model conditions on, that is, coarsening at random.  The data cannot
verify this and the library does not claim that it holds.  Results that rest on such
observations record the assumption as a closed value of this enumeration, so that the
assumption travels with the number.
"""

from __future__ import annotations

from enum import StrEnum


class CoarseningAssumption(StrEnum):
    """The closed set of coarsening assumptions a result can record.

    A member of this enumeration is a value a fit result can carry, so the assumption
    travels with the number: a result computed over censored or truncated observations
    records ``INDEPENDENT_CENSORING_AND_TRUNCATION`` to say that its likelihood
    contributions assume coarsening at random — the censoring and truncation mechanism
    is independent of the quantity measured, given what the model conditions on.  The
    data cannot verify the assumption, and the library never claims that it holds; it
    only records which assumption the number rests on.

    The enumeration is closed: it has exactly the one member that exists today, so
    code can match on it exhaustively and a future member cannot be added silently.

    Example::

        >>> from veridist.domain import CoarseningAssumption
        >>> CoarseningAssumption.INDEPENDENT_CENSORING_AND_TRUNCATION.value
        'independent_censoring_and_truncation'
        >>> CoarseningAssumption.INDEPENDENT_CENSORING_AND_TRUNCATION == (
        ...     "independent_censoring_and_truncation"
        ... )
        True
    """

    INDEPENDENT_CENSORING_AND_TRUNCATION = "independent_censoring_and_truncation"
    """Non-informative, independent censoring and truncation (coarsening at random)."""


__all__ = ["CoarseningAssumption"]
