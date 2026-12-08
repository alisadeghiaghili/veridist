"""The v1 fitting-engine public surface.

This package re-exports the complete execution-contract runtime: the typed
failure taxonomy (:mod:`veridist.engine.errors`, whose :class:`FailureCode`
docstring documents every code and its exact trigger), chunk identity and
bounded buffering (:mod:`veridist.engine.delivery`), immutable coverage and
outcome classification (:mod:`veridist.engine.outcome`), the checkpoint
store contract and its in-memory/SQLite implementations
(:mod:`veridist.engine.checkpoint`), preflight source planning
(:mod:`veridist.engine.data_source`), sequential logical-once retry
(:mod:`veridist.engine.retry`), strict resume validation
(:mod:`veridist.engine.resume`), stream-source adapters
(:mod:`veridist.engine.streaming`), lazy pass budgets
(:mod:`veridist.engine.pass_budget`) and execution provenance
(:mod:`veridist.engine.provenance`).

Example::

    >>> from veridist.engine import FailureCode, FailureStage, OutcomeStatus
    >>> FailureCode.BUFFER_TIMEOUT.value
    'BUFFER_TIMEOUT'
    >>> (FailureStage.DELIVERY.value, OutcomeStatus.PARTIAL.value)
    ('delivery', 'partial')
"""

from veridist.engine.checkpoint import (
    CheckpointCommitUncertain,
    CheckpointRecord,
    CheckpointStore,
    InMemoryCheckpointStore,
    SQLiteCheckpointStore,
)
from veridist.engine.data_source import (
    CheckpointMetadata,
    DataSourceCapabilityError,
    DataSourceMetadata,
    Replayability,
    SpoolPolicy,
    plan_passes,
)
from veridist.engine.delivery import (
    AdapterCapabilities,
    AdapterKind,
    BoundedChunkBuffer,
    BufferedChunk,
    BufferObservation,
    ChunkEnvelope,
    DeliveryContractError,
    DeliveryValidator,
    OrderingGuarantee,
)
from veridist.engine.errors import (
    CapabilityError,
    EngineContractError,
    FailureCode,
    VeridistError,
)
from veridist.engine.outcome import (
    CompleteOutcome,
    Coverage,
    ExecutionOutcome,
    FailedOutcome,
    FailureRecord,
    FailureStage,
    KnownCoverage,
    KnownExtent,
    OutcomeStatus,
    PartialOutcome,
    RowRange,
    UnknownMissingRanges,
    classify_execution_outcome,
)
from veridist.engine.pass_budget import PassBudgetError, PassEnforcer, PassObservation
from veridist.engine.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    AdapterProvenance,
    ApproximateComputation,
    ApproximationProvenance,
    CheckpointNotUsed,
    CheckpointProvenance,
    CheckpointStoreKind,
    CheckpointUsed,
    EstimatorProvenance,
    ExactComputation,
    ExecutionObservation,
    ExecutionProvenance,
    ExecutionReport,
    PublicSourceId,
    RngPolicy,
    RngProvenance,
    SourceDisclosure,
    SourceHash,
    SourceHashAlgorithm,
    SourceMutationStatus,
    SourceProvenance,
    SourceRedaction,
    SourceRedactionReason,
    SpoolCleanupStatus,
    SpoolNotUsed,
    SpoolObservation,
    SpoolProvenance,
    SpoolRetention,
    checkpoint_observation_from_resume,
    failure_record_from_error,
    snapshot_execution_observation,
    to_canonical_json_bytes,
)
from veridist.engine.resume import (
    PublicResumeMetadata,
    ResumedCheckpoint,
    ResumeExpectation,
    resume_checkpoint,
)
from veridist.engine.retry import (
    EffectStatus,
    IdempotentSink,
    PureReducer,
    SinkResult,
    apply_pure_update,
    apply_sink_update,
)

__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "AdapterCapabilities",
    "AdapterKind",
    "AdapterProvenance",
    "ApproximateComputation",
    "ApproximationProvenance",
    "BoundedChunkBuffer",
    "BufferedChunk",
    "BufferObservation",
    "CapabilityError",
    "CheckpointNotUsed",
    "CheckpointProvenance",
    "CheckpointStoreKind",
    "CheckpointUsed",
    "CheckpointMetadata",
    "CheckpointCommitUncertain",
    "CheckpointRecord",
    "CheckpointStore",
    "ChunkEnvelope",
    "CompleteOutcome",
    "Coverage",
    "DataSourceCapabilityError",
    "DataSourceMetadata",
    "DeliveryContractError",
    "DeliveryValidator",
    "EngineContractError",
    "EstimatorProvenance",
    "EffectStatus",
    "FailureCode",
    "ExecutionOutcome",
    "FailedOutcome",
    "FailureRecord",
    "FailureStage",
    "ExactComputation",
    "ExecutionObservation",
    "IdempotentSink",
    "InMemoryCheckpointStore",
    "SQLiteCheckpointStore",
    "OrderingGuarantee",
    "KnownCoverage",
    "KnownExtent",
    "OutcomeStatus",
    "PassBudgetError",
    "PassEnforcer",
    "PassObservation",
    "PartialOutcome",
    "PureReducer",
    "PublicSourceId",
    "PublicResumeMetadata",
    "Replayability",
    "RngPolicy",
    "RngProvenance",
    "RowRange",
    "ResumedCheckpoint",
    "ResumeExpectation",
    "SpoolPolicy",
    "SpoolCleanupStatus",
    "SpoolNotUsed",
    "SpoolObservation",
    "SpoolProvenance",
    "SpoolRetention",
    "SourceDisclosure",
    "SourceHash",
    "SourceHashAlgorithm",
    "SourceMutationStatus",
    "SourceProvenance",
    "SourceRedaction",
    "SourceRedactionReason",
    "SinkResult",
    "UnknownMissingRanges",
    "VeridistError",
    "apply_pure_update",
    "apply_sink_update",
    "checkpoint_observation_from_resume",
    "classify_execution_outcome",
    "failure_record_from_error",
    "plan_passes",
    "resume_checkpoint",
    "snapshot_execution_observation",
    "to_canonical_json_bytes",
    "ExecutionProvenance",
    "ExecutionReport",
]
