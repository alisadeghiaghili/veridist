"""Preflight contracts for data-source identity, replayability, and spooling.

This module deliberately plans work from source metadata only.  It neither
iterates a source nor creates a spool; execution adapters remain out of scope.

The planner's guarantee: :func:`plan_passes` returns an :class:`ExecutionPlan`
only when the declared metadata proves the requested pass count is feasible —
multi-pass runs over a ``SINGLE_PASS`` source require an enabled
:class:`SpoolPolicy`, and multi-pass runs over a ``CHECKPOINT_REPLAYABLE``
source require checkpoint metadata whose ``source_id`` and ``schema_version``
match the source. Every violation raises :class:`DataSourceCapabilityError`
with the exact failure code *before* any source read happens.

Example::

    >>> from veridist.engine.data_source import (
    ...     DataSourceMetadata,
    ...     Replayability,
    ...     plan_passes,
    ... )
    >>> class _Source:
    ...     def __init__(self, metadata: DataSourceMetadata) -> None:
    ...         self.metadata = metadata
    >>> metadata = DataSourceMetadata(
    ...     "csv", "v1", "1", Replayability.SINGLE_PASS, source_hash="abc123"
    ... )
    >>> plan = plan_passes(_Source(metadata), required_passes=1)
    >>> (plan.required_passes, plan.spool_enabled)
    (1, False)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol

from veridist.engine.errors import EngineContractError, FailureCode

SUPPORTED_PROVENANCE_SCHEMA_VERSIONS = frozenset({"1"})


class Replayability(StrEnum):
    """Declared ability of a source to provide data for subsequent passes.

    Each member is a stable string the planner and adapters rely on:

    ``SINGLE_PASS``
        the source can be read exactly once; any further pass needs an
        enabled spool policy.
    ``REPLAYABLE``
        the source can be re-acquired through an explicit zero-argument
        iterator factory.
    ``CHECKPOINT_REPLAYABLE``
        the source can resume from checkpoint state; multi-pass use requires
        checkpoint metadata matching the source identity and schema.
    """

    SINGLE_PASS = "single_pass"
    REPLAYABLE = "replayable"
    CHECKPOINT_REPLAYABLE = "checkpoint_replayable"


class DataSourceCapabilityError(EngineContractError):
    """A stable, localization-independent planner capability failure.

    Raised by :func:`plan_passes` when the declared metadata cannot support
    the requested passes; the code is one of ``CHECKPOINT_REQUIRED``,
    ``CHECKPOINT_SOURCE_ID_MISMATCH``, ``CHECKPOINT_SCHEMA_MISMATCH`` or
    ``SPOOL_REQUIRED``, and the context names the stage and the relevant
    declared facts — never a path or a data value.
    """


@dataclass(frozen=True, slots=True)
class DataSourceMetadata:
    """Immutable identity and provenance declaration required before a read.

    The declaration an adapter or caller makes about a source *before* any
    data moves: ``source_id`` and ``schema_version`` identify it,
    ``provenance_schema_version`` must be one of
    :data:`SUPPORTED_PROVENANCE_SCHEMA_VERSIONS`, and ``replayability``
    declares how subsequent passes can reach the data. For provenance exactly
    one of ``source_hash`` or ``redaction_reason`` must be supplied: a hash
    when the source's content may be published, or a reason when it may not.
    ``checkpoint_schema_version`` is required only for
    ``CHECKPOINT_REPLAYABLE`` sources.

    :raises TypeError: when ``source_id``, ``schema_version`` or
        ``provenance_schema_version`` is not a string.
    :raises ValueError: when one of those is empty, the provenance schema
        version is unsupported, a supplied ``source_hash`` /
        ``redaction_reason`` / ``checkpoint_schema_version`` is empty, or the
        ``source_hash`` / ``redaction_reason`` exclusivity rule is violated.

    Example::

        >>> from veridist.engine.data_source import DataSourceMetadata, Replayability
        >>> DataSourceMetadata(
        ...     "csv", "v1", "1", Replayability.REPLAYABLE, redaction_reason="hidden"
        ... ).replayability is Replayability.REPLAYABLE
        True
    """

    source_id: str
    schema_version: str
    provenance_schema_version: str
    replayability: Replayability
    source_hash: str | None = None
    redaction_reason: str | None = None
    checkpoint_schema_version: str | None = None

    def __post_init__(self) -> None:
        """Validate identity text, provenance version and hash/redaction exclusivity."""

        for name, value in (
            ("source_id", self.source_id),
            ("schema_version", self.schema_version),
            ("provenance_schema_version", self.provenance_schema_version),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.provenance_schema_version not in SUPPORTED_PROVENANCE_SCHEMA_VERSIONS:
            raise ValueError("unsupported provenance_schema_version")
        if self.source_hash is not None and not self.source_hash.strip():
            raise ValueError("source_hash must be non-empty when supplied")
        if self.redaction_reason is not None and not self.redaction_reason.strip():
            raise ValueError("redaction_reason must be non-empty when supplied")
        if (self.source_hash is None) == (self.redaction_reason is None):
            raise ValueError("provide exactly one of source_hash or redaction_reason")
        if (
            self.checkpoint_schema_version is not None
            and not self.checkpoint_schema_version.strip()
        ):
            raise ValueError("checkpoint_schema_version must be non-empty when supplied")


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    """The source identity and schema declared by a checkpoint candidate.

    The two facts the planner needs to decide whether a checkpoint can
    resume this source: the ``source_id`` the checkpoint was written for and
    the ``schema_version`` of its checkpoint format. Both must be non-empty
    strings.

    :raises ValueError: when ``source_id`` or ``schema_version`` is empty.

    Example::

        >>> from veridist.engine.data_source import CheckpointMetadata
        >>> CheckpointMetadata("csv", "v1").source_id
        'csv'
    """

    source_id: str
    schema_version: str

    def __post_init__(self) -> None:
        """Require non-empty checkpoint identity text."""

        if not self.source_id.strip() or not self.schema_version.strip():
            raise ValueError("checkpoint source_id and schema_version must be non-empty")


@dataclass(frozen=True, slots=True)
class SpoolPolicy:
    """An explicit, declarative spool policy; it performs no I/O itself.

    A disabled policy carries no spool requirements at all — supplying any
    requirement with ``enabled=False`` is refused. An enabled policy must
    declare all three of a positive ``disk_budget_bytes``, a non-empty
    ``retention`` string and a ``cleanup_required`` decision, so no implicit
    disk or cleanup behaviour can leak in.

    :raises ValueError: when a disabled policy declares any requirement, or
        an enabled policy omits a positive budget, a retention string, or a
        cleanup decision.

    Example::

        >>> from veridist.engine.data_source import SpoolPolicy
        >>> policy = SpoolPolicy(
        ...     enabled=True,
        ...     disk_budget_bytes=4096,
        ...     retention="after-run",
        ...     cleanup_required=True,
        ... )
        >>> (policy.enabled, policy.disk_budget_bytes)
        (True, 4096)
    """

    enabled: bool
    disk_budget_bytes: int | None = None
    retention: str | None = None
    cleanup_required: bool | None = None

    def __post_init__(self) -> None:
        """Enforce the disabled/enabled policy contract."""

        if not self.enabled:
            if any(
                value is not None
                for value in (self.disk_budget_bytes, self.retention, self.cleanup_required)
            ):
                raise ValueError("disabled spool policy cannot declare spool requirements")
            return
        if self.disk_budget_bytes is None or self.disk_budget_bytes <= 0:
            raise ValueError("enabled spool policy requires a positive disk_budget_bytes")
        if self.retention is None or not self.retention.strip():
            raise ValueError("enabled spool policy requires a retention policy")
        if self.cleanup_required is None:
            raise ValueError("enabled spool policy requires a cleanup policy")

    @classmethod
    def disabled(cls) -> SpoolPolicy:
        """Return the explicit no-spool policy.

        :returns: a policy with ``enabled=False`` and no requirements, the
            only policy shape a disabled spool may take.

        Example::

            >>> from veridist.engine.data_source import SpoolPolicy
            >>> SpoolPolicy.disabled().enabled
            False
        """

        return cls(enabled=False)


class DataSourceLike(Protocol):
    """Minimum source surface consumed by the preflight planner.

    Any object exposing a ``metadata`` attribute with a
    :class:`DataSourceMetadata` value satisfies the planner; the planner
    never reads, iterates or mutates the source.
    """

    metadata: DataSourceMetadata


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Approved preflight plan, without an execution or materialization action.

    Holds the approved ``required_passes``, the spool requirements the run
    must honor (``None`` when no spool is needed), the immutable provenance
    mapping recorded for the run, and the source's declared
    :class:`Replayability`. Constructing a plan performs no I/O; it is a
    decision record, not an execution.
    """

    required_passes: int
    spool_requirements: SpoolPolicy | None
    provenance: Mapping[str, object]
    replayability: Replayability

    @property
    def spool_enabled(self) -> bool:
        """Return whether the plan requires a spool (``spool_requirements`` set)."""
        return self.spool_requirements is not None


def plan_passes(
    source: DataSourceLike,
    *,
    required_passes: int,
    spool: SpoolPolicy | None = None,
    checkpoint: CheckpointMetadata | None = None,
) -> ExecutionPlan:
    """Validate a requested pass count from metadata before a source is read.

    The planner's exact guarantee: an :class:`ExecutionPlan` is returned only
    when the declared metadata proves the request feasible. Validation
    order: ``required_passes`` must be >= 1; then checkpoint compatibility
    (:func:`_validate_checkpoint`), then spool feasibility
    (:func:`_spool_requirements`). A single-pass request never needs a spool
    or a checkpoint, whatever the replayability.

    :param source: the source whose ``metadata`` declares identity,
        replayability and provenance; never read or iterated.
    :param required_passes: the number of passes the caller intends; must be
        >= 1.
    :param spool: optional spool policy required when a multi-pass run over a
        ``SINGLE_PASS`` source needs intermediate storage.
    :param checkpoint: optional checkpoint metadata required when a
        multi-pass run over a ``CHECKPOINT_REPLAYABLE`` source resumes.
    :returns: the approved :class:`ExecutionPlan` with immutable provenance.
    :raises ValueError: when ``required_passes`` < 1.
    :raises DataSourceCapabilityError: ``CHECKPOINT_REQUIRED`` when a
        multi-pass checkpoint-replayable run has no checkpoint metadata;
        ``CHECKPOINT_SOURCE_ID_MISMATCH`` / ``CHECKPOINT_SCHEMA_MISMATCH``
        when the checkpoint identity or schema differs from the source's;
        ``SPOOL_REQUIRED`` when a multi-pass single-pass source has no
        enabled spool policy.

    Example::

        >>> from veridist.engine.data_source import (
        ...     DataSourceCapabilityError,
        ...     DataSourceMetadata,
        ...     Replayability,
        ...     SpoolPolicy,
        ...     plan_passes,
        ... )
        >>> class _Source:
        ...     def __init__(self, metadata: DataSourceMetadata) -> None:
        ...         self.metadata = metadata
        >>> metadata = DataSourceMetadata(
        ...     "csv", "v1", "1", Replayability.SINGLE_PASS, source_hash="abc123"
        ... )
        >>> try:
        ...     plan_passes(_Source(metadata), required_passes=2)
        ... except DataSourceCapabilityError as exc:
        ...     print(exc.code.value)
        SPOOL_REQUIRED
        >>> policy = SpoolPolicy(
        ...     enabled=True,
        ...     disk_budget_bytes=4096,
        ...     retention="after-run",
        ...     cleanup_required=True,
        ... )
        >>> plan = plan_passes(_Source(metadata), required_passes=2, spool=policy)
        >>> (plan.spool_enabled, plan.provenance["required_passes"])
        (True, 2)
    """

    if required_passes < 1:
        raise ValueError("required_passes must be at least one")

    metadata = source.metadata
    _validate_checkpoint(metadata, checkpoint, required_passes)
    spool_requirements = _spool_requirements(metadata, required_passes, spool)
    provenance: dict[str, object] = {
        "source_id": metadata.source_id,
        "schema_version": metadata.schema_version,
        "provenance_schema_version": metadata.provenance_schema_version,
        "replayability": metadata.replayability.value,
        "required_passes": required_passes,
    }
    if metadata.source_hash is not None:
        provenance["source_hash"] = metadata.source_hash
    else:
        provenance["redaction_reason"] = metadata.redaction_reason
    if spool_requirements is not None:
        provenance["spool"] = MappingProxyType(
            {
                "disk_budget_bytes": spool_requirements.disk_budget_bytes,
                "retention": spool_requirements.retention,
                "cleanup_required": spool_requirements.cleanup_required,
            }
        )
    return ExecutionPlan(
        required_passes=required_passes,
        spool_requirements=spool_requirements,
        provenance=MappingProxyType(provenance),
        replayability=metadata.replayability,
    )


def _validate_checkpoint(
    metadata: DataSourceMetadata,
    checkpoint: CheckpointMetadata | None,
    required_passes: int,
) -> None:
    """Enforce checkpoint compatibility for multi-pass replayable sources.

    A single-pass request, or any source that is not
    ``CHECKPOINT_REPLAYABLE``, needs no checkpoint and passes unconditionally.
    Otherwise the checkpoint candidate must exist and match the source.

    :param metadata: the source's declared metadata.
    :param checkpoint: the checkpoint candidate, or ``None``.
    :param required_passes: the requested pass count.
    :raises DataSourceCapabilityError: ``CHECKPOINT_REQUIRED`` when the
        candidate is missing; ``CHECKPOINT_SOURCE_ID_MISMATCH`` when the
        candidate's ``source_id`` differs; ``CHECKPOINT_SCHEMA_MISMATCH``
        when its ``schema_version`` differs from the source's declared
        ``checkpoint_schema_version``.
    """

    if metadata.replayability is not Replayability.CHECKPOINT_REPLAYABLE or required_passes == 1:
        return
    if checkpoint is None:
        raise DataSourceCapabilityError(
            FailureCode.CHECKPOINT_REQUIRED,
            {"required_passes": required_passes, "replayability": metadata.replayability.value},
        )
    if checkpoint.source_id != metadata.source_id:
        raise DataSourceCapabilityError(
            FailureCode.CHECKPOINT_SOURCE_ID_MISMATCH,
            {"stage": "checkpoint_preflight"},
        )
    if checkpoint.schema_version != metadata.checkpoint_schema_version:
        raise DataSourceCapabilityError(
            FailureCode.CHECKPOINT_SCHEMA_MISMATCH,
            {"stage": "checkpoint_preflight"},
        )


def _spool_requirements(
    metadata: DataSourceMetadata,
    required_passes: int,
    spool: SpoolPolicy | None,
) -> SpoolPolicy | None:
    """Decide whether the plan needs a spool, refusing infeasible requests.

    A single-pass request, or any source that is not ``SINGLE_PASS``, needs
    no spool and returns ``None``. A multi-pass single-pass source requires
    an enabled policy.

    :param metadata: the source's declared metadata.
    :param required_passes: the requested pass count.
    :param spool: the candidate spool policy, or ``None``.
    :returns: the policy the plan must honor, or ``None``.
    :raises DataSourceCapabilityError: ``SPOOL_REQUIRED`` when no enabled
        policy is supplied.
    """

    if metadata.replayability is not Replayability.SINGLE_PASS or required_passes == 1:
        return None
    if spool is None or not spool.enabled:
        raise DataSourceCapabilityError(
            FailureCode.SPOOL_REQUIRED,
            {
                "required_passes": required_passes,
                "replayability": metadata.replayability.value,
                "spool_enabled": False,
            },
        )
    return spool


__all__ = [
    "SUPPORTED_PROVENANCE_SCHEMA_VERSIONS",
    "CheckpointMetadata",
    "DataSourceCapabilityError",
    "DataSourceMetadata",
    "ExecutionPlan",
    "Replayability",
    "SpoolPolicy",
    "plan_passes",
]