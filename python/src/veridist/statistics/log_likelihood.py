"""Exact-state streaming reduction of finite scalar binary64 log densities.

Every term is a finite binary64 log-density from
:func:`veridist.statistics.log_density.evaluate_log_density`, converted to an
exact integer count of subnormal units (multiples of ``2**-1074``) and summed
as integers, so the total is independent of chunking and observation order and
is rounded to binary64 exactly once, at :meth:`LogLikelihoodState.finalize`.
:func:`reduce_log_likelihood_chunks` is the one-pass entry point; the state
type makes the same guarantee available to callers that hold or checkpoint
partial totals.  No raw observation value is ever retained.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from typing import Final, TypeAlias

from veridist.domain.coarsening import CoarseningAssumption
from veridist.engine.streaming import StreamSource, iter_stream
from veridist.families.registry import FAMILY_REGISTRY, FamilyId
from veridist.statistics.log_density import (
    LogDensityErrorCode,
    LogDensityFailure,
    LogDensitySuccess,
    _evaluate_validated_log_density,
)

MAX_OBSERVATION_COUNT: Final = (1 << 64) - 1
"""The explicit unsigned-64 observation cap for one reducer state."""

_UNITS_DENOMINATOR: Final = 1 << 1074
_MAX_CONTRIBUTION_UNITS: Final = ((1 << 53) - 1) << 2045
MAX_TOTAL_UNITS: Final = MAX_OBSERVATION_COUNT * _MAX_CONTRIBUTION_UNITS
"""Maximum absolute exact unit total under the declared count cap (2162 bits)."""


class LogLikelihoodErrorCode(StrEnum):
    """Closed, locale-neutral streaming log-likelihood failure codes.

    Every streaming failure carries exactly one of these codes, and no failure
    carries a partial total or a raw observation value:

    * ``scalar_evaluation_failure``: one observation's scalar log-density
      evaluation failed; ``scalar_error_code`` names the
      :class:`~veridist.statistics.log_density.LogDensityErrorCode` of that
      failure;
    * ``observation_limit_exceeded``: the input holds more than
      ``MAX_OBSERVATION_COUNT`` observations;
    * ``final_total_not_representable``: the exact integer unit total, though
      within every declared bound, rounds to a value binary64 cannot hold.
    """

    SCALAR_EVALUATION_FAILURE = "scalar_evaluation_failure"
    OBSERVATION_LIMIT_EXCEEDED = "observation_limit_exceeded"
    FINAL_TOTAL_NOT_REPRESENTABLE = "final_total_not_representable"


@dataclass(frozen=True, slots=True, init=False)
class LogLikelihoodState:
    """A compatible exact sum in subnormal binary64 units, with no observations.

    The state is a partial reduction: the family, the SHA-256 fingerprint of
    the canonical parameters, the number of observations absorbed, and their
    exact log-likelihood total as an integer count of ``2**-1074`` units.
    Integer addition is exact and commutative, so merging is order-independent
    and chunking cannot change the result.  Construction is closed: the public
    surface is :meth:`empty` and :meth:`restore` only, and every state is
    revalidated on creation.

    :raises TypeError: when constructed directly; use :meth:`empty` or
        :meth:`restore`.
    """

    family: FamilyId
    parameter_fingerprint: str
    observation_count: int
    total_units: int
    _canonical_identity: tuple[str, ...] = field(repr=False, compare=True)

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Refuse direct construction; use :meth:`empty` or :meth:`restore`."""

        raise TypeError("LogLikelihoodState construction is closed; use empty or restore")

    @classmethod
    def _create(
        cls, family: FamilyId, fingerprint: str, count: int, units: int, identity: tuple[str, ...]
    ) -> LogLikelihoodState:
        """Build one state bypassing ``__init__``, then run the full validation.

        The trusted internal path used by :meth:`empty`, :meth:`restore`,
        :meth:`add_log_density`, :meth:`merge` and the reducers; ``__post_init__``
        still validates every field, so no path can produce an invalid state.
        """

        state = object.__new__(cls)
        object.__setattr__(state, "family", family)
        object.__setattr__(state, "parameter_fingerprint", fingerprint)
        object.__setattr__(state, "observation_count", count)
        object.__setattr__(state, "total_units", units)
        object.__setattr__(state, "_canonical_identity", identity)
        state.__post_init__()
        return state

    def __post_init__(self) -> None:
        """Validate every field of a state created through any path."""

        if type(self.family) is not FamilyId:
            raise TypeError("family must be a FamilyId")
        _validate_fingerprint(self.parameter_fingerprint)
        if type(self.observation_count) is not int:
            raise TypeError("observation_count must be a built-in integer")
        if not 0 <= self.observation_count <= MAX_OBSERVATION_COUNT:
            raise ValueError("observation_count is outside the unsigned-64 reducer bound")
        if type(self.total_units) is not int:
            raise TypeError("total_units must be a built-in integer")
        maximum_for_count = self.observation_count * _MAX_CONTRIBUTION_UNITS
        if abs(self.total_units) > maximum_for_count:
            raise ValueError("total_units exceeds the declared count-specific state bound")

    @classmethod
    def empty(cls, family: FamilyId, /, **parameters: object) -> LogLikelihoodState:
        """Create the neutral state after one canonical parameter validation.

        :param family: the :class:`~veridist.families.registry.FamilyId` member;
            anything else raises ``TypeError``.
        :param parameters: the family's canonical parameters as keyword
            arguments, validated by the registry.
        :returns: the state with ``observation_count == 0`` and ``total_units == 0``.
        :raises TypeError: when ``family`` is not a ``FamilyId``.
        :raises ValueError: when a canonical parameter is invalid.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import LogLikelihoodState
            >>> state = LogLikelihoodState.empty(FamilyId.NORMAL, mu=0.0, sigma=1.0)
            >>> state.observation_count, state.total_units
            (0, 0)
        """

        validated = _validate_family_and_parameters(family, parameters)
        identity, fingerprint = _identity_and_fingerprint(family, validated)
        return cls._create(family, fingerprint, 0, 0, identity)

    @classmethod
    def restore(
        cls, family: FamilyId, /, observation_count: int, total_units: int, **parameters: object
    ) -> LogLikelihoodState:
        """Rebuild a state from a checkpointed count and exact unit total.

        The parameters are validated and fingerprinted exactly as by
        :meth:`empty`, so a restored state merges only with states of the same
        family and canonical parameters.

        :param family: the family of the checkpoint.
        :param observation_count: the checkpointed observation count, within
            ``[0, MAX_OBSERVATION_COUNT]``.
        :param total_units: the checkpointed exact total in ``2**-1074`` units,
            within the count-specific bound ``observation_count *
            MAX_CONTRIBUTION_UNITS`` in absolute value.
        :param parameters: the canonical parameters as keyword arguments.
        :returns: the revalidated state; equal to the one it was checkpointed
            from when the fields and parameters match.
        :raises TypeError: when ``family`` is not a ``FamilyId`` or a count or
            total is not a built-in ``int``.
        :raises ValueError: when a count or total is outside its declared bound.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import LogLikelihoodState
            >>> state = LogLikelihoodState.empty(FamilyId.NORMAL, mu=0.0, sigma=1.0)
            >>> state = state.add_log_density(-0.9189385332046727)
            >>> restored = LogLikelihoodState.restore(
            ...     FamilyId.NORMAL, state.observation_count, state.total_units,
            ...     mu=0.0, sigma=1.0,
            ... )
            >>> restored == state
            True
        """

        validated = _validate_family_and_parameters(family, parameters)
        identity, fingerprint = _identity_and_fingerprint(family, validated)
        return cls._create(family, fingerprint, observation_count, total_units, identity)

    def add_log_density(self, log_density: float) -> LogLikelihoodState:
        """Add one successful finite binary64 scalar evaluator output exactly.

        The value is converted to its exact binary64 rational and then to an
        integer count of ``2**-1074`` units (always exact, since the rational
        denominator divides ``2**1074``), and added to the state's total.  The
        observation count grows by one; nothing about the observation itself is
        retained.

        :param log_density: a finite built-in ``float`` — exactly what
            :meth:`~veridist.statistics.log_density.LogDensitySuccess.log_density`
            returns.
        :returns: a new state with one more observation; this state is unchanged.
        :raises ValueError: when ``log_density`` is not a finite built-in ``float``.
        :raises _ObservationLimitExceeded: (internal signal) when the count is
            already at ``MAX_OBSERVATION_COUNT``; the reducers translate it into
            the typed ``observation_limit_exceeded`` failure.
        """

        if type(log_density) is not float or not isfinite(log_density):
            raise ValueError("log_density must be a finite built-in float")
        if self.observation_count == MAX_OBSERVATION_COUNT:
            raise _ObservationLimitExceeded
        numerator, denominator = log_density.as_integer_ratio()
        units = numerator * (_UNITS_DENOMINATOR // denominator)
        return LogLikelihoodState._create(
            self.family,
            self.parameter_fingerprint,
            self.observation_count + 1,
            self.total_units + units,
            self._canonical_identity,
        )

    def merge(self, other: LogLikelihoodState) -> LogLikelihoodState:
        """Merge compatible exact states; integer addition is order-independent.

        Both states must describe the same family and the same canonical
        parameters (compared by the registry-ordered normalized identity, not
        by fingerprint string alone).  The merged count and total are the exact
        integer sums, so the merge is associative and commutative: any
        partitioning of the observations gives the same result.

        :param other: a state of the same family and canonical parameters.
        :returns: a new state; neither operand is changed.
        :raises TypeError: when ``other`` is not a :class:`LogLikelihoodState`.
        :raises ValueError: when the families or the canonical parameters differ.
        :raises _ObservationLimitExceeded: (internal signal) when the combined
            count would exceed ``MAX_OBSERVATION_COUNT``.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import LogLikelihoodState
            >>> a = LogLikelihoodState.empty(FamilyId.NORMAL, mu=0.0, sigma=1.0)
            >>> b = LogLikelihoodState.empty(FamilyId.NORMAL, mu=0.0, sigma=1.0)
            >>> a = a.add_log_density(-0.9189385332046727)
            >>> b = b.add_log_density(-1.4189385332046727)
            >>> round(a.merge(b).finalize(), 6)
            -2.337877
        """

        if type(other) is not LogLikelihoodState:
            raise TypeError("other must be a LogLikelihoodState")
        if self.family is not other.family:
            raise ValueError("cannot merge states for different families")
        if self._canonical_identity != other._canonical_identity:
            raise ValueError("cannot merge states with different canonical parameters")
        if self.observation_count > MAX_OBSERVATION_COUNT - other.observation_count:
            raise _ObservationLimitExceeded
        return LogLikelihoodState._create(
            self.family,
            self.parameter_fingerprint,
            self.observation_count + other.observation_count,
            self.total_units + other.total_units,
            self._canonical_identity,
        )

    def finalize(self) -> float:
        """Correctly round the exact rational unit total once to binary64.

        The integer unit total is the exact sum of every observation's log
        density (each converted exactly to ``2**-1074`` units); this method
        performs the one and only floating-point rounding of the whole
        reduction, so the result is independent of chunking and order.

        :returns: the total log-likelihood as a finite built-in ``float``.
        :raises _FinalTotalNotRepresentable: (internal signal) when the exact
            total is outside binary64 range; the reducers translate it into the
            typed ``final_total_not_representable`` failure.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import LogLikelihoodState
            >>> state = LogLikelihoodState.empty(FamilyId.NORMAL, mu=0.0, sigma=1.0)
            >>> state = state.add_log_density(-0.9189385332046727)
            >>> round(state.finalize(), 6)
            -0.918939
        """

        try:
            result = float(Fraction(self.total_units, _UNITS_DENOMINATOR))
        except OverflowError as error:
            raise _FinalTotalNotRepresentable from error
        if not isfinite(result):
            raise _FinalTotalNotRepresentable
        return result


@dataclass(frozen=True, slots=True)
class LogLikelihoodSuccess:
    """A finite final total with only compatibility and count facts retained.

    The fields are the family, the SHA-256 fingerprint of the canonical
    parameters, the observation count, the correctly rounded total, and the
    optional :class:`~veridist.domain.coarsening.CoarseningAssumption` this
    reducer's results never carry (density-only data has no coarsening).  No
    observation value is retained.

    :raises TypeError: when ``family`` is not a ``FamilyId`` or the
        coarsening assumption is neither ``None`` nor a
        :class:`~veridist.domain.coarsening.CoarseningAssumption`.
    :raises ValueError: when the count is outside the unsigned-64 reducer
        bound, or the total is not a finite built-in ``float``.
    """

    family: FamilyId
    parameter_fingerprint: str
    observation_count: int
    total_log_likelihood: float
    coarsening_assumption: CoarseningAssumption | None = None

    def __post_init__(self) -> None:
        """Validate every field of a success constructed through any path."""

        if type(self.family) is not FamilyId:
            raise TypeError("family must be a FamilyId")
        _validate_coarsening(self.coarsening_assumption)
        _validate_fingerprint(self.parameter_fingerprint)
        if (
            type(self.observation_count) is not int
            or not 0 <= self.observation_count <= MAX_OBSERVATION_COUNT
        ):
            raise ValueError("observation_count is outside the unsigned-64 reducer bound")
        if type(self.total_log_likelihood) is not float or not isfinite(self.total_log_likelihood):
            raise ValueError("total_log_likelihood must be a finite built-in float")

    def to_json(self) -> str:
        """Serialize stable, locale-neutral success facts without raw observations.

        The keys are ``family``, ``observation_count``, ``outcome`` (always
        ``"success"``) and ``total_log_likelihood``, emitted with sorted keys
        and no whitespace.  The ``coarsening_assumption`` key is present only
        when the result records one (data with left- or interval-censored
        observations or truncation windows).

        :returns: the canonical JSON text.

        Example::

            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import reduce_log_likelihood_chunks
            >>> reduce_log_likelihood_chunks(
            ...     FamilyId.NORMAL, [], mu=0.0, sigma=1.0
            ... ).to_json()
            '{"family":"normal","observation_count":0,"outcome":"success","total_log_likelihood":0.0}'
        """

        facts: dict[str, object] = {
            "family": self.family.value,
            "observation_count": self.observation_count,
            "outcome": "success",
            "total_log_likelihood": self.total_log_likelihood,
        }
        _add_coarsening(facts, self.coarsening_assumption)
        return json.dumps(
            facts,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )


@dataclass(frozen=True, slots=True)
class LogLikelihoodFailure:
    """A closed failure with no partial total or raw observation value.

    The fields are the family, the :class:`LogLikelihoodErrorCode`, the number
    of observations successfully absorbed before the terminal failure
    (deliberately not a complete-input count), the scalar failure code when
    the failure is a scalar evaluation failure (``None`` otherwise), and the
    optional coarsening assumption recorded so far.

    :raises TypeError: when ``family`` is not a ``FamilyId``, ``code`` is not
        a :class:`LogLikelihoodErrorCode`, or the coarsening assumption is
        neither ``None`` nor a
        :class:`~veridist.domain.coarsening.CoarseningAssumption`.
    :raises ValueError: when the count is outside the unsigned-64 reducer
        bound, or ``scalar_error_code`` is present exactly when the code is
        not ``SCALAR_EVALUATION_FAILURE``.
    """

    family: FamilyId
    code: LogLikelihoodErrorCode
    processed_count: int
    scalar_error_code: LogDensityErrorCode | None
    coarsening_assumption: CoarseningAssumption | None = None

    def __post_init__(self) -> None:
        """Validate every field of a failure constructed through any path."""

        if type(self.family) is not FamilyId:
            raise TypeError("family must be a FamilyId")
        _validate_coarsening(self.coarsening_assumption)
        if type(self.code) is not LogLikelihoodErrorCode:
            raise TypeError("code must be a LogLikelihoodErrorCode")
        if (
            type(self.processed_count) is not int
            or not 0 <= self.processed_count <= MAX_OBSERVATION_COUNT
        ):
            raise ValueError("processed_count is outside the unsigned-64 reducer bound")
        if self.code is LogLikelihoodErrorCode.SCALAR_EVALUATION_FAILURE:
            if type(self.scalar_error_code) is not LogDensityErrorCode:
                raise ValueError("scalar_error_code is required for scalar evaluation failures")
        elif self.scalar_error_code is not None:
            raise ValueError("scalar_error_code is only valid for scalar evaluation failures")

    def to_json(self) -> str:
        """Serialize only closed failure facts; count is incomplete on early failure.

        The keys are ``code``, ``family``, ``outcome`` (always ``"failure"``),
        ``processed_count`` and ``scalar_error_code`` (``null`` unless the
        failure was a scalar evaluation failure), emitted with sorted keys and
        no whitespace.  The ``coarsening_assumption`` key is present only when
        the reduction recorded one before the failure.

        :returns: the canonical JSON text.

        Example::

            >>> import json
            >>> from veridist.families.registry import FamilyId
            >>> from veridist.statistics.log_likelihood import reduce_log_likelihood_chunks
            >>> failure = reduce_log_likelihood_chunks(
            ...     FamilyId.NORMAL, [[0.0, float("nan")]], mu=0.0, sigma=1.0
            ... )
            >>> facts = json.loads(failure.to_json())
            >>> facts["code"], facts["processed_count"], facts["scalar_error_code"]
            ('scalar_evaluation_failure', 1, 'nonfinite_observation')
        """

        facts: dict[str, object] = {
            "code": self.code.value,
            "family": self.family.value,
            "outcome": "failure",
            "processed_count": self.processed_count,
            "scalar_error_code": (
                None if self.scalar_error_code is None else self.scalar_error_code.value
            ),
        }
        _add_coarsening(facts, self.coarsening_assumption)
        return json.dumps(
            facts,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )


LogLikelihoodResult: TypeAlias = LogLikelihoodSuccess | LogLikelihoodFailure


class _ObservationLimitExceeded(Exception):
    """Internal count-boundary signal without observation data.

    Raised by the accumulator and the state when a count would exceed
    ``MAX_OBSERVATION_COUNT``; the reducers catch it and return the typed
    ``observation_limit_exceeded`` failure instead of letting it escape.
    """


class _FinalTotalNotRepresentable(Exception):
    """Internal finalization-boundary signal without the exact total.

    Raised by :meth:`LogLikelihoodState.finalize` when the exact unit total is
    outside binary64 range; the reducers catch it and return the typed
    ``final_total_not_representable`` failure instead.
    """


@dataclass(slots=True)
class _ExactAccumulator:
    """Trusted local hot-path accumulator; public state remains immutable.

    A mutable ``(count, units)`` pair used inside one reduction pass; the
    public :class:`LogLikelihoodState` is only created from it at the end, and
    every field is revalidated there.
    """

    observation_count: int = 0
    total_units: int = 0

    def add(self, log_density: float, multiplicity: int = 1) -> None:
        """Add ``multiplicity`` replicates of one term: its exact units times the multiplicity.

        A frequency weight ``w`` is ``multiplicity=w``: the term's exact unit
        count is multiplied by ``w`` and the observation count grows by ``w``,
        exactly as if the row had been repeated ``w`` times.

        :param log_density: a finite built-in ``float`` term.
        :param multiplicity: the replicate count; ``0`` adds nothing but is
            still a valid non-negative integer.
        :raises _ObservationLimitExceeded: when the count would exceed
            ``MAX_OBSERVATION_COUNT``.
        """

        if self.observation_count > MAX_OBSERVATION_COUNT - multiplicity:
            raise _ObservationLimitExceeded
        numerator, denominator = log_density.as_integer_ratio()
        self.observation_count += multiplicity
        self.total_units += multiplicity * numerator * (_UNITS_DENOMINATOR // denominator)


def reduce_log_likelihood_chunks(
    family: FamilyId,
    chunks: StreamSource[Iterable[object]] | Iterable[Iterable[object]],
    /,
    **parameters: object,
) -> LogLikelihoodResult:
    """Reduce ragged chunks in one pass, without materializing source or chunks.

    The parameters are validated once, before iteration; every observation is
    then evaluated by :func:`veridist.statistics.log_density.evaluate_log_density`'s
    validated seam and absorbed into the exact integer accumulator.  The final
    total is rounded to binary64 exactly once (see :class:`LogLikelihoodState`).
    `processed_count` on a failure counts only successful observations preceding
    the terminal failure and is deliberately not a complete-input count.

    ``chunks`` is consumed once. An already exhausted one-shot iterator (for
    example a generator iterated earlier) is indistinguishable from an empty
    input, so it silently reduces to a success with ``observation_count == 0``
    and a total of ``0.0`` rather than raising. To enforce single-pass
    semantics (a second acquisition raises ``PASS_BUDGET_EXCEEDED``), pass the
    chunks through :class:`~veridist.engine.streaming.IterableDataSource`.

    :param family: the :class:`~veridist.families.registry.FamilyId` member;
        anything else raises ``TypeError``.
    :param chunks: an iterable (or :class:`~veridist.engine.streaming.StreamSource`)
        of iterables of observations, consumed in order.
    :param parameters: the family's canonical parameters as keyword arguments.
    :returns: a :class:`LogLikelihoodSuccess` with the exact total, or a
        :class:`LogLikelihoodFailure` with one closed code.
    :raises TypeError: when ``family`` is not a ``FamilyId``, a chunk is not
        iterable, or a canonical parameter name is unknown.
    :raises ValueError: when a canonical parameter is invalid.

    Example::

        >>> from veridist.families.registry import FamilyId
        >>> from veridist.statistics.log_likelihood import reduce_log_likelihood_chunks
        >>> result = reduce_log_likelihood_chunks(
        ...     FamilyId.NORMAL, [[0.0, 1.0]], mu=0.0, sigma=1.0
        ... )
        >>> result.observation_count, round(result.total_log_likelihood, 6)
        (2, -2.337877)
        >>> failure = reduce_log_likelihood_chunks(
        ...     FamilyId.NORMAL, [[0.0, float("nan")]], mu=0.0, sigma=1.0
        ... )
        >>> failure.code.value, failure.scalar_error_code.value
        ('scalar_evaluation_failure', 'nonfinite_observation')
    """

    validated = _validate_family_and_parameters(family, parameters)
    identity, fingerprint = _identity_and_fingerprint(family, validated)
    accumulator = _ExactAccumulator()
    for chunk in iter_stream(chunks):
        if not isinstance(chunk, Iterable):
            raise TypeError("each chunk must be an iterable of observations")
        for observation in chunk:
            try:
                evaluated = _evaluate_validated_log_density(family, validated, observation)
                if type(evaluated) is LogDensityFailure:
                    return LogLikelihoodFailure(
                        family,
                        LogLikelihoodErrorCode.SCALAR_EVALUATION_FAILURE,
                        accumulator.observation_count,
                        evaluated.code,
                    )
                assert isinstance(evaluated, LogDensitySuccess)
                accumulator.add(evaluated.log_density)
            except _ObservationLimitExceeded:
                return LogLikelihoodFailure(
                    family,
                    LogLikelihoodErrorCode.OBSERVATION_LIMIT_EXCEEDED,
                    accumulator.observation_count,
                    None,
                )
    state = LogLikelihoodState._create(
        family, fingerprint, accumulator.observation_count, accumulator.total_units, identity
    )
    try:
        total = state.finalize()
    except _FinalTotalNotRepresentable:
        return LogLikelihoodFailure(
            family,
            LogLikelihoodErrorCode.FINAL_TOTAL_NOT_REPRESENTABLE,
            state.observation_count,
            None,
        )
    return LogLikelihoodSuccess(family, fingerprint, state.observation_count, total)


def _validate_family_and_parameters(
    family: FamilyId, parameters: Mapping[str, object]
) -> Mapping[str, float]:
    """Validate the family identity and canonical parameters once, before any reduction.

    :param family: must be a :class:`~veridist.families.registry.FamilyId` member.
    :param parameters: the canonical parameters as keyword arguments.
    :returns: the registry-validated mapping owned by the caller.
    :raises TypeError: when ``family`` is not a ``FamilyId`` or a parameter name
        is unknown to the family.
    :raises ValueError: when a parameter value is invalid for the family.
    """

    if type(family) is not FamilyId:
        raise TypeError("family must be a FamilyId")
    return FAMILY_REGISTRY.families[family].validate_parameters(**parameters)


def _identity_and_fingerprint(
    family: FamilyId, validated: Mapping[str, float]
) -> tuple[tuple[str, ...], str]:
    """Hash family plus registry-ordered, normalized canonical parameter bytes.

    Each value is hex-encoded with ``-0.0`` normalized to ``0.0`` so that two
    states with the same parameters compare and fingerprint identically.  The
    identity tuple is what :meth:`LogLikelihoodState.merge` compares; the
    fingerprint is the SHA-256 of a domain-labelled payload and is what
    checkpointed results carry.

    :returns: the ``(identity, fingerprint)`` pair for the family and parameters.
    """

    specification = FAMILY_REGISTRY.families[family]
    encoded: list[str] = []
    for parameter in specification.parameters:
        value = validated[parameter.name]
        normalized = 0.0 if value == 0.0 else value
        encoded.append(normalized.hex())
    identity = tuple(encoded)
    payload = "veridist.log_likelihood.v1\0" + family.value + "\0" + "\0".join(identity)
    return identity, sha256(payload.encode("ascii")).hexdigest()


def _validate_coarsening(assumption: object) -> None:
    """Refuse a coarsening assumption that is neither ``None`` nor a ``CoarseningAssumption``.

    :raises TypeError: when ``assumption`` is neither.
    """

    if assumption is not None and type(assumption) is not CoarseningAssumption:
        raise TypeError("coarsening_assumption must be a CoarseningAssumption or None")


def _add_coarsening(facts: dict[str, object], assumption: CoarseningAssumption | None) -> None:
    """Record the coarsening assumption in the JSON facts, only when one exists.

    The key is absent entirely without an assumption, so consumers can tell
    "no coarsening" from a null value.
    """

    if assumption is not None:
        facts["coarsening_assumption"] = assumption.value


def _validate_fingerprint(fingerprint: object) -> None:
    """Refuse anything but a 64-character lowercase hexadecimal SHA-256 digest.

    :raises TypeError: when ``fingerprint`` is not a ``str`` of length 64.
    :raises ValueError: when it holds an uppercase or otherwise non-hexadecimal
        character.
    """

    if type(fingerprint) is not str or len(fingerprint) != 64:
        raise TypeError("parameter_fingerprint must be a SHA-256 hex string")
    if any(character not in "0123456789abcdef" for character in fingerprint):
        raise ValueError("parameter_fingerprint must be lowercase hexadecimal")


__all__ = [
    "MAX_OBSERVATION_COUNT",
    "MAX_TOTAL_UNITS",
    "LogLikelihoodErrorCode",
    "LogLikelihoodFailure",
    "LogLikelihoodResult",
    "LogLikelihoodState",
    "LogLikelihoodSuccess",
    "reduce_log_likelihood_chunks",
]
