"""Closed, redacted execution provenance and deterministic JSON encoding.

This module owns the two retained evidence schemas of the execution engine.
Schema version ``"1"`` (:data:`PROVENANCE_SCHEMA_VERSION`) describes one
:class:`ExecutionReport`: the closed :class:`ExecutionProvenance` metadata
plus the single :class:`~veridist.engine.outcome.ExecutionOutcome` that
owns coverage, status and failure.  Schema version ``"2"``
(:data:`SCALE_PROVENANCE_SCHEMA_VERSION`) describes one
:class:`ScaleProvenance` fit record.  Every record class below documents one
field group of the retained evidence: what the record proves, exactly what
its ``__post_init__`` enforces, and how it serializes.

Two contracts hold for every record here:

* **Privacy** -- records carry opaque identifiers (``src_``/``run_``
  pseudonyms), SHA-256 digests and counts.  They never carry data values,
  paths, URIs or free text.  The canonical encoders project only the
  allowlisted fields of the closed record graph, so a forged or widened
  object cannot be encoded at all: both encoders refuse anything that is not
  exactly the closed record type.
* **Byte stability** -- :func:`to_canonical_json_bytes` and
  :func:`scale_provenance_to_canonical_json_bytes` emit UTF-8 JSON with
  ``sort_keys=True``, compact separators, ``ensure_ascii=False`` and
  ``allow_nan=False``.  Canonical key order comes from the sort at dump
  time, not from field order in the classes.  Equal records always encode to
  equal bytes and any changed fact changes the bytes.

The schema versions are part of the evidence: a reader must be able to tell
which field set a record was written under.  A record accepts only its own
version (schema 1 refuses ``"2"``, schema 2 refuses ``"1"``), so a reader or
encoder that predates a field change fails closed instead of misreading
evidence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TypeAlias, cast

from veridist import __version__
from veridist.engine.data_source import ExecutionPlan, Replayability
from veridist.engine.delivery import AdapterKind, BoundedChunkBuffer, BufferObservation
from veridist.engine.errors import EngineContractError
from veridist.engine.outcome import (
    CompleteOutcome,
    ExecutionOutcome,
    FailedOutcome,
    FailureRecord,
    FailureStage,
    KnownCoverage,
    PartialOutcome,
    RowRange,
    UnknownMissingRanges,
)
from veridist.engine.pass_budget import PassEnforcer, PassObservation
from veridist.engine.resume import PublicResumeMetadata

PROVENANCE_SCHEMA_VERSION = "1"
SCALE_PROVENANCE_SCHEMA_VERSION = "2"
_PUBLIC_SOURCE_ID = re.compile(r"src_[0-9a-f]{32}")
_RUN_ID = re.compile(r"run_[0-9a-f]{32}")
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")
_FINGERPRINT_LEVELS = frozenset({"none", "metadata", "content"})
_SCALE_PASS_ROLES = frozenset(
    {
        "statistics",
        "grid",
        "expansion",
        "iteration",
        "profile_window",
        "profile_refinement",
        "profile_confirmation",
        "gof",
    }
)
_SCALE_RANGED_ROLES = frozenset(
    {"grid", "expansion", "profile_window", "profile_refinement", "profile_confirmation"}
)
_SCALE_EXECUTORS = frozenset({"serial", "threads", "processes"})
_SCALE_DOWNGRADES = frozenset(
    {
        "single_partition",
        "single_use_source",
        "engine_managed",
        "in_memory_data",
        "undeclared_source",
        "spool_first_pass",
    }
)
_MAX_SEED = 2**128 - 1


def _require_token(name: str, value: str) -> None:
    """Reject anything that is not an allowlisted token string.

    The shared gate for every identifier-like field of the evidence schemas
    (versions, ids, tags).  A token starts with an alphanumeric character and
    continues with up to 127 more characters from ``[A-Za-z0-9._+-]``;
    spaces, slashes, colons and other separators are rejected, so no field
    can smuggle a path, a URI or free text into the evidence.

    :param name: the field name used in the error message.
    :param value: the candidate value.
    :returns: ``None`` when the value is an allowlisted token.
    :raises TypeError: when ``value`` is not a ``str``.
    :raises ValueError: when ``value`` does not match the token pattern.

    Example::

        >>> from veridist.engine.provenance import _require_token
        >>> _require_token("version", "schema-v1") is None
        True
        >>> try:
        ...     _require_token("version", "my schema")
        ... except ValueError as exc:
        ...     print(exc)
        version must be an allowlisted token
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if _SAFE_TOKEN.fullmatch(value) is None:
        raise ValueError(f"{name} must be an allowlisted token")


def _require_sha256(name: str, value: str) -> None:
    """Reject anything that is not a bare lowercase SHA-256 hex digest.

    The digest is exactly 64 lowercase hex digits with no ``sha256:`` prefix
    and no uppercase; the prefix form belongs to scale fingerprints
    (:class:`ScalePartitionProvenance`), not to these digest fields.

    :param name: the field name used in the error message.
    :param value: the candidate value.
    :returns: ``None`` when the value is 64 lowercase hex digits.
    :raises TypeError: when ``value`` is not a ``str``.
    :raises ValueError: when ``value`` is not 64 lowercase hex digits.
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 value")


def _require_non_negative_integer(name: str, value: int) -> None:
    """Reject anything that is not a non-negative ``int``.

    ``bool`` is rejected as a type error even though it is an ``int``
    subclass: a count must never be spelled as ``True``/``False``.

    :param name: the field name used in the error message.
    :param value: the candidate value.
    :returns: ``None`` when the value is a non-negative integer.
    :raises TypeError: when ``value`` is a ``bool`` or not an ``int``.
    :raises ValueError: when ``value`` is negative.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_positive_integer(name: str, value: int) -> None:
    """Reject anything that is not a positive ``int``.

    Builds on :func:`_require_non_negative_integer` and additionally refuses
    ``0``.

    :param name: the field name used in the error message.
    :param value: the candidate value.
    :returns: ``None`` when the value is a positive integer.
    :raises TypeError: when ``value`` is a ``bool`` or not an ``int``.
    :raises ValueError: when ``value`` is zero or negative.
    """
    _require_non_negative_integer(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class PublicSourceId:
    """A caller-supplied opaque pseudonym, never derived from a path or URI.

    The record proves that the run identified its source by a pseudonym the
    caller chose, not by a locator: the value must match ``src_`` followed by
    exactly 32 lowercase hex digits.  Paths, URIs, uppercase hex and other
    shapes are refused, so the retained evidence can never leak where the
    data lives.  Privacy contract: this id is the only source identity a
    record ever carries; the digest of the source, if any, lives separately
    in :class:`SourceHash`.

    Example::

        >>> from veridist.engine.provenance import PublicSourceId
        >>> source_id = PublicSourceId("src_0123456789abcdef0123456789abcdef")
        >>> source_id.value
        'src_0123456789abcdef0123456789abcdef'
        >>> try:
        ...     PublicSourceId("file:///private/source.csv")
        ... except ValueError as exc:
        ...     print(exc)
        public source ID must be an opaque src_ pseudonym
    """

    value: str

    def __post_init__(self) -> None:
        """Require a ``str`` matching ``src_[0-9a-f]{32}``.

        :raises TypeError: when ``value`` is not a ``str``.
        :raises ValueError: when it does not match the opaque pseudonym
            pattern.
        """
        if not isinstance(self.value, str):
            raise TypeError("public source ID must be a string")
        if _PUBLIC_SOURCE_ID.fullmatch(self.value) is None:
            raise ValueError("public source ID must be an opaque src_ pseudonym")


class SourceHashAlgorithm(StrEnum):
    """The hash algorithms a :class:`SourceHash` may name.

    Schema 1 admits exactly one member, ``SHA256``.  The enum is part of the
    versioned evidence vocabulary: widening it is a schema-visible change,
    because a reader built against an older version must fail closed on a
    record naming an algorithm it does not know rather than guess.
    """

    SHA256 = "sha256"


@dataclass(frozen=True, slots=True)
class SourceHash:
    """The structural SHA-256 digest of a disclosed source.

    The record proves that the source's bytes were hashed with the named
    algorithm and that the digest is retained.  It is a *structural* hash:
    the digest identifies the content without the evidence ever carrying the
    content.  ``value`` must be exactly 64 lowercase hex digits (no prefix,
    no uppercase).

    Example::

        >>> import hashlib
        >>> from veridist.engine.provenance import SourceHash, SourceHashAlgorithm
        >>> digest = hashlib.sha256(b"sample source").hexdigest()
        >>> hash_record = SourceHash(SourceHashAlgorithm.SHA256, digest)
        >>> hash_record.value == digest
        True
    """

    algorithm: SourceHashAlgorithm
    value: str

    def __post_init__(self) -> None:
        """Require the exact ``SourceHashAlgorithm`` type and a bare
        lowercase SHA-256 digest.

        :raises TypeError: when ``algorithm`` is not a
            :class:`SourceHashAlgorithm` member or ``value`` is not a
            ``str``.
        :raises ValueError: when ``value`` is not 64 lowercase hex digits.
        """
        if type(self.algorithm) is not SourceHashAlgorithm:
            raise TypeError("source hash algorithm must be typed")
        _require_sha256("source hash", self.value)


class SourceRedactionReason(StrEnum):
    """Why a source disclosure is a redaction instead of a hash.

    ``POLICY``: disclosure is withheld by policy.  ``USER_REQUEST``: the
    caller asked for it to be withheld.  ``HASH_UNAVAILABLE``: no hash could
    be produced for the source.  The reason is a typed vocabulary, never
    free text, so the canonical JSON carries a fixed set of names.
    """

    POLICY = "policy"
    USER_REQUEST = "user_request"
    HASH_UNAVAILABLE = "hash_unavailable"


@dataclass(frozen=True, slots=True)
class SourceRedaction:
    """The disclosure was withheld, for a typed reason.

    The record proves that no hash is retained for this source and why.  It
    is the other arm of the :data:`SourceDisclosure` union: a source is
    either hashed (:class:`SourceHash`) or redacted, never both.

    Example::

        >>> from veridist.engine.provenance import SourceRedaction, SourceRedactionReason
        >>> redaction = SourceRedaction(SourceRedactionReason.USER_REQUEST)
        >>> redaction.reason is SourceRedactionReason.USER_REQUEST
        True
    """

    reason: SourceRedactionReason

    def __post_init__(self) -> None:
        """Require the exact ``SourceRedactionReason`` type.

        :raises TypeError: when ``reason`` is not a member of that enum.
        """
        if type(self.reason) is not SourceRedactionReason:
            raise TypeError("source redaction reason must be typed")


class SourceMutationStatus(StrEnum):
    """Whether a source's identity was found unchanged across one read.

    For the bundled CSV adapter, ``VERIFIED_UNCHANGED`` means the file's
    OS-reported identity -- device, inode, size, and modification time, see
    :meth:`~veridist.adapters.csv_lifetimes._FilesystemCsvSource.identity` --
    matched immediately before and after the read. It is a best-effort
    mutation guard, not a content hash or checksum: an in-place rewrite that
    happens to preserve all four of those values is not detected, and this
    status is never upgraded by re-reading or hashing the bytes themselves.
    """

    NOT_CHECKED = "not_checked"
    VERIFIED_UNCHANGED = "verified_unchanged"
    MISMATCH_DETECTED = "mismatch_detected"
    UNAVAILABLE = "unavailable"


SourceDisclosure: TypeAlias = SourceHash | SourceRedaction


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """One source read by one run: identity, disclosure and mutation guard.

    The record proves which pseudonym the run used (``public_source_id``),
    which source schema that id belongs to (``schema_version`` -- a source
    schema tag, not the provenance schema), whether the source content was
    hashed or redacted (``disclosure``) and whether the source was found
    unchanged across the read (``mutation_status``).  It carries no path and
    no data value.

    Example::

        >>> from veridist.engine.provenance import (
        ...     PublicSourceId, SourceMutationStatus, SourceProvenance,
        ...     SourceRedaction, SourceRedactionReason,
        ... )
        >>> source = SourceProvenance(
        ...     PublicSourceId("src_0123456789abcdef0123456789abcdef"),
        ...     "schema-v1",
        ...     SourceRedaction(SourceRedactionReason.POLICY),
        ...     SourceMutationStatus.VERIFIED_UNCHANGED,
        ... )
        >>> (source.public_source_id.value[:4], source.mutation_status.value)
        ('src_', 'verified_unchanged')
    """

    public_source_id: PublicSourceId
    schema_version: str
    disclosure: SourceDisclosure
    mutation_status: SourceMutationStatus

    def __post_init__(self) -> None:
        """Enforce the closed types of all four fields.

        :raises TypeError: when ``public_source_id`` is not a
            :class:`PublicSourceId`, ``disclosure`` is neither a
            :class:`SourceHash` nor a :class:`SourceRedaction`, or
            ``mutation_status`` is not a :class:`SourceMutationStatus`.
        :raises ValueError: when ``schema_version`` is not an allowlisted
            token.
        """
        if type(self.public_source_id) is not PublicSourceId:
            raise TypeError("public_source_id must be typed")
        _require_token("source schema version", self.schema_version)
        if type(self.disclosure) not in {SourceHash, SourceRedaction}:
            raise TypeError("source disclosure must be hash or redaction")
        if type(self.mutation_status) is not SourceMutationStatus:
            raise TypeError("source mutation status must be typed")


@dataclass(frozen=True, slots=True)
class AdapterProvenance:
    """Which adapter produced the chunks and in which version.

    ``kind`` is the closed :class:`~veridist.engine.delivery.AdapterKind`
    vocabulary (for example ``csv``); ``version`` is an allowlisted token
    naming the adapter build.  The record proves the pipeline stage that
    delivered the data, without naming any file or locator.

    Example::

        >>> from veridist.engine.delivery import AdapterKind
        >>> from veridist.engine.provenance import AdapterProvenance
        >>> adapter = AdapterProvenance(AdapterKind.CSV, "1.2.3")
        >>> (adapter.kind.value, adapter.version)
        ('csv', '1.2.3')
    """

    kind: AdapterKind
    version: str

    def __post_init__(self) -> None:
        """Require the exact ``AdapterKind`` type and a token version.

        :raises TypeError: when ``kind`` is not an :class:`AdapterKind`
            member.
        :raises ValueError: when ``version`` is not an allowlisted token.
        """
        if type(self.kind) is not AdapterKind:
            raise TypeError("adapter kind must be typed")
        _require_token("adapter version", self.version)


class SpoolRetention(StrEnum):
    """When a local spool's bytes are deleted.

    ``DELETE_ON_CLOSE`` deletes on close of the run regardless of outcome;
    ``DELETE_ON_SUCCESS`` deletes only when the outcome is complete;
    ``USER_MANAGED`` leaves deletion to the user.  The vocabulary is closed:
    a record can only name one of these three lifecycles.
    """

    DELETE_ON_CLOSE = "delete_on_close"
    DELETE_ON_SUCCESS = "delete_on_success"
    USER_MANAGED = "user_managed"


class SpoolCleanupStatus(StrEnum):
    """Whether the cleanup the retention policy asked for has happened.

    ``COMPLETED`` the spool bytes are gone; ``PENDING`` deletion is still
    owed; ``FAILED`` a deletion was attempted and did not succeed.
    """

    COMPLETED = "completed"
    PENDING = "pending"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class SpoolNotUsed:
    """The sentinel that proves a run used no local spool.

    Its presence in ``ExecutionObservation.spool`` is itself the evidence:
    there are no fields because there is nothing to record.  A run that did
    spool carries a :class:`SpoolObservation` instead.
    """


@dataclass(frozen=True, slots=True)
class SpoolObservation:
    """A run spooled: its disk budget, retention and cleanup status.

    The record proves the spool existed, how many bytes it was allowed
    (``disk_budget_bytes``, positive), which retention lifecycle applied
    (``retention``) and whether cleanup happened (``cleanup_status``).  It
    holds no path: where the spool lived is not evidence.

    Example::

        >>> from veridist.engine.provenance import (
        ...     SpoolCleanupStatus, SpoolObservation, SpoolRetention,
        ... )
        >>> spool = SpoolObservation(
        ...     4096, SpoolRetention.DELETE_ON_CLOSE, SpoolCleanupStatus.COMPLETED
        ... )
        >>> (spool.disk_budget_bytes, spool.retention.value, spool.cleanup_status.value)
        (4096, 'delete_on_close', 'completed')
    """

    disk_budget_bytes: int
    retention: SpoolRetention
    cleanup_status: SpoolCleanupStatus

    def __post_init__(self) -> None:
        """Enforce a positive byte budget and the two closed enums.

        :raises TypeError: when ``retention`` or ``cleanup_status`` is not
            the exact enum type.
        :raises ValueError: when ``disk_budget_bytes`` is not a positive
            integer.
        """
        _require_positive_integer("disk_budget_bytes", self.disk_budget_bytes)
        if type(self.retention) is not SpoolRetention:
            raise TypeError("spool retention must be typed")
        if type(self.cleanup_status) is not SpoolCleanupStatus:
            raise TypeError("spool cleanup status must be typed")


SpoolProvenance: TypeAlias = SpoolNotUsed | SpoolObservation


@dataclass(frozen=True, slots=True)
class ExecutionObservation:
    """How one run executed: adapter, engine, passes, buffer and spool.

    The record proves the runtime shape of the run without any data fact:
    which adapter delivered the chunks (``adapter``), which engine version
    ran (``engine_version``, an allowlisted token), whether the source can
    be read again (``replayability``), how many passes the plan required
    (``required_passes``) against the budget the enforcer declared
    (``passes``), the byte-bound history of the chunk buffer (``buffer``)
    and the spool record (``spool``).

    Example::

        >>> from veridist.engine.data_source import Replayability
        >>> from veridist.engine.delivery import AdapterKind, BufferObservation
        >>> from veridist.engine.pass_budget import PassObservation
        >>> from veridist.engine.provenance import (
        ...     AdapterProvenance, ExecutionObservation, SpoolNotUsed,
        ... )
        >>> observation = ExecutionObservation(
        ...     adapter=AdapterProvenance(AdapterKind.CSV, "1.2.3"),
        ...     engine_version="engine-v1",
        ...     replayability=Replayability.REPLAYABLE,
        ...     required_passes=1,
        ...     passes=PassObservation(max_passes=2, actual_pass_count=1),
        ...     buffer=BufferObservation(1024, 2048, 1024, 512, 0),
        ...     spool=SpoolNotUsed(),
        ... )
        >>> (observation.required_passes, observation.passes.actual_pass_count)
        (1, 1)
    """

    adapter: AdapterProvenance
    engine_version: str
    replayability: Replayability
    required_passes: int
    passes: PassObservation
    buffer: BufferObservation
    spool: SpoolProvenance

    def __post_init__(self) -> None:
        """Enforce the closed types, the token version and the pass bound.

        :raises TypeError: when ``adapter``, ``passes``, ``buffer`` or
            ``spool`` is not the exact type, or ``replayability`` is not a
            :class:`~veridist.engine.data_source.Replayability` member.
        :raises ValueError: when ``engine_version`` is not a token,
            ``required_passes`` is not positive, or ``required_passes``
            exceeds ``passes.max_passes`` -- a plan may never require more
            passes than the enforcer declared.
        """
        if type(self.adapter) is not AdapterProvenance:
            raise TypeError("adapter provenance must be typed")
        _require_token("engine version", self.engine_version)
        if type(self.replayability) is not Replayability:
            raise TypeError("replayability must be typed")
        _require_positive_integer("required_passes", self.required_passes)
        if type(self.passes) is not PassObservation:
            raise TypeError("pass observation must be typed")
        if self.required_passes > self.passes.max_passes:
            raise ValueError("required passes exceed the enforced pass budget")
        if type(self.buffer) is not BufferObservation:
            raise TypeError("buffer observation must be typed")
        if type(self.spool) not in {SpoolNotUsed, SpoolObservation}:
            raise TypeError("spool provenance must be typed")


@dataclass(frozen=True, slots=True)
class EstimatorProvenance:
    """Which estimator family and estimator ran, and a digest of its settings.

    The record proves the estimator identity (``family_id``,
    ``estimator_id``, ``estimator_version`` -- all allowlisted tokens) and
    pins the exact configuration by ``settings_sha256``, the bare lowercase
    SHA-256 of the settings.  Privacy contract: the settings themselves are
    never retained; only their digest is, so the evidence identifies the
    configuration without disclosing parameter values.

    Example::

        >>> from veridist.engine.provenance import EstimatorProvenance
        >>> estimator = EstimatorProvenance("exponential", "mle", "1", "a" * 64)
        >>> (estimator.family_id, estimator.estimator_id, len(estimator.settings_sha256))
        ('exponential', 'mle', 64)
    """

    family_id: str
    estimator_id: str
    estimator_version: str
    settings_sha256: str

    def __post_init__(self) -> None:
        """Require three tokens and a bare SHA-256 digest.

        :raises TypeError: when any field is not a ``str``.
        :raises ValueError: when a token field is not an allowlisted token
            or ``settings_sha256`` is not 64 lowercase hex digits.
        """
        _require_token("family ID", self.family_id)
        _require_token("estimator ID", self.estimator_id)
        _require_token("estimator version", self.estimator_version)
        _require_sha256("estimator settings", self.settings_sha256)


class RngPolicy(StrEnum):
    """The randomness policies a run may declare.

    ``NO_RANDOMNESS`` the computation uses no randomness; ``EXPLICIT_SEED``
    it uses a seeded generator whose seed is public evidence;
    ``EXTERNAL_GENERATOR`` the caller supplies the generator, so no seed is
    recorded.  The policy determines which of the other two fields must be
    empty; see :class:`RngProvenance`.
    """

    NO_RANDOMNESS = "no_randomness"
    EXPLICIT_SEED = "explicit_seed"
    EXTERNAL_GENERATOR = "external_generator"


@dataclass(frozen=True, slots=True)
class RngProvenance:
    """The randomness contract of one run.

    The record proves which policy applied (``policy``), which generator
    algorithm was used or declared absent (``algorithm_id``, the token
    ``"none"`` for no randomness), and the seed (``seed``).  The policies
    are mutually exclusive configurations:

    * ``NO_RANDOMNESS`` requires ``algorithm_id == "none"`` and ``seed is
      None``.
    * ``EXPLICIT_SEED`` requires an algorithm other than ``"none"`` and an
      integer seed in ``[0, 2**128 - 1]`` -- the seed is public evidence, so
      it is bounded by the same 128-bit contract the public API publishes.
    * ``EXTERNAL_GENERATOR`` requires an algorithm and forbids a seed: the
      generator is the caller's, and its state is never recorded.

    Example::

        >>> from veridist.engine.provenance import RngPolicy, RngProvenance
        >>> RngProvenance(RngPolicy.NO_RANDOMNESS, "none", None).policy is RngPolicy.NO_RANDOMNESS
        True
        >>> seeded = RngProvenance(RngPolicy.EXPLICIT_SEED, "pcg64", 17)
        >>> (seeded.algorithm_id, seeded.seed)
        ('pcg64', 17)
    """

    policy: RngPolicy
    algorithm_id: str
    seed: int | None

    def __post_init__(self) -> None:
        """Enforce the per-policy field matrix above.

        :raises TypeError: when ``policy`` is not an :class:`RngPolicy`
            member or ``seed`` is not an ``int``/``None`` where required.
        :raises ValueError: when a policy's field matrix is violated, when
            ``algorithm_id`` is not a token, or when ``seed`` is negative or
            exceeds ``2**128 - 1``.
        """
        if type(self.policy) is not RngPolicy:
            raise TypeError("RNG policy must be typed")
        _require_token("RNG algorithm ID", self.algorithm_id)
        if self.policy is RngPolicy.NO_RANDOMNESS:
            if self.algorithm_id != "none" or self.seed is not None:
                raise ValueError("no-randomness policy requires algorithm none and no seed")
            return
        if self.policy is RngPolicy.EXPLICIT_SEED:
            if self.algorithm_id == "none" or self.seed is None:
                raise ValueError("explicit-seed policy requires an algorithm and seed")
            _require_non_negative_integer("seed", self.seed)
            if self.seed > _MAX_SEED:
                raise ValueError("seed exceeds the public 128-bit contract")
            return
        if self.algorithm_id == "none" or self.seed is not None:
            raise ValueError("external-generator policy requires an algorithm and no seed")


@dataclass(frozen=True, slots=True)
class ExactComputation:
    """The approximation arm that proved its computation exact.

    ``method_id`` is an allowlisted token naming the exact method (for
    example a streaming-sum scheme).  It is one arm of the
    :data:`ApproximationProvenance` union; the other is
    :class:`ApproximateComputation`.

    Example::

        >>> from veridist.engine.provenance import ExactComputation
        >>> ExactComputation("streaming-sum-v1").method_id
        'streaming-sum-v1'
    """

    method_id: str

    def __post_init__(self) -> None:
        """Require ``method_id`` to be an allowlisted token.

        :raises TypeError: when ``method_id`` is not a ``str``.
        :raises ValueError: when it is not an allowlisted token.
        """
        _require_token("exact method ID", self.method_id)


@dataclass(frozen=True, slots=True)
class ApproximateComputation:
    """The approximation arm that named its method and error contract.

    ``method_id`` names the approximate method and ``error_contract_id``
    names the published error contract the result is bounded by.  Both are
    allowlisted tokens.

    Example::

        >>> from veridist.engine.provenance import ApproximateComputation
        >>> approximate = ApproximateComputation("sketch-v2", "relative-v3")
        >>> (approximate.method_id, approximate.error_contract_id)
        ('sketch-v2', 'relative-v3')
    """

    method_id: str
    error_contract_id: str

    def __post_init__(self) -> None:
        """Require both ids to be allowlisted tokens.

        :raises TypeError: when either field is not a ``str``.
        :raises ValueError: when either is not an allowlisted token.
        """
        _require_token("approximation method ID", self.method_id)
        _require_token("approximation error contract ID", self.error_contract_id)


ApproximationProvenance: TypeAlias = ExactComputation | ApproximateComputation


class CheckpointStoreKind(StrEnum):
    """The checkpoint stores schema 1 knows.

    ``IN_MEMORY_TEST_DOUBLE`` is the in-memory test double; ``SQLITE_LOCAL``
    the local SQLite store.  The vocabulary is closed: a record naming an
    unknown store kind fails typed validation instead of being encoded.
    """

    IN_MEMORY_TEST_DOUBLE = "in_memory_test_double"
    SQLITE_LOCAL = "sqlite_local"


@dataclass(frozen=True, slots=True)
class CheckpointNotUsed:
    """The sentinel that proves a run used no checkpoint store.

    Its presence in ``ExecutionProvenance.checkpoint`` is the evidence;
    there are no fields because there is nothing to record.
    """


@dataclass(frozen=True, slots=True)
class CheckpointUsed:
    """A run used a checkpoint store: formats, generations and counts.

    The record proves the checkpoint facts of the run: whether it resumed an
    existing job (``resumed``), the checkpoint and accumulator schema
    versions it spoke (both tokens), the store generation range
    (``initial_generation`` to ``final_generation``), how many times a
    transient failure was retried (``retry_count``) and how many commits
    happened (``commit_count``), plus the store identity
    (``store_kind``, ``store_version``).  The key invariant ties the
    generations to the commits: ``final_generation - initial_generation ==
    commit_count``, so a forged generation range cannot be encoded.

    Example::

        >>> from veridist.engine.provenance import CheckpointStoreKind, CheckpointUsed
        >>> used = CheckpointUsed(
        ...     resumed=True,
        ...     checkpoint_schema_version="checkpoint-v3",
        ...     accumulator_schema_version="sum-v2",
        ...     initial_generation=4,
        ...     final_generation=7,
        ...     retry_count=2,
        ...     commit_count=3,
        ...     store_kind=CheckpointStoreKind.SQLITE_LOCAL,
        ...     store_version="store-v2",
        ... )
        >>> (used.initial_generation, used.commit_count, used.final_generation)
        (4, 3, 7)
    """

    resumed: bool
    checkpoint_schema_version: str
    accumulator_schema_version: str
    initial_generation: int
    final_generation: int
    retry_count: int
    commit_count: int
    store_kind: CheckpointStoreKind
    store_version: str

    def __post_init__(self) -> None:
        """Enforce the closed types, the counts and the generation identity.

        :raises TypeError: when ``resumed`` is not a ``bool``, a schema
            version or ``store_version`` is not a ``str``, a count is not an
            ``int``, or ``store_kind`` is not a :class:`CheckpointStoreKind`.
        :raises ValueError: when a count is negative, a version is not a
            token, or ``final_generation - initial_generation !=
            commit_count``.
        """
        if type(self.resumed) is not bool:
            raise TypeError("resumed must be a bool")
        _require_token("checkpoint schema version", self.checkpoint_schema_version)
        _require_token("accumulator schema version", self.accumulator_schema_version)
        _require_non_negative_integer("initial_generation", self.initial_generation)
        _require_non_negative_integer("final_generation", self.final_generation)
        _require_non_negative_integer("retry_count", self.retry_count)
        _require_non_negative_integer("commit_count", self.commit_count)
        if self.final_generation - self.initial_generation != self.commit_count:
            raise ValueError("checkpoint generation delta must equal commit_count")
        if type(self.store_kind) is not CheckpointStoreKind:
            raise TypeError("checkpoint store kind must be typed")
        _require_token("checkpoint store version", self.store_version)


CheckpointProvenance: TypeAlias = CheckpointNotUsed | CheckpointUsed


@dataclass(frozen=True, slots=True)
class ExecutionProvenance:
    """Run metadata excluding outcome-owned coverage, status and failure.

    The schema 1 record, pinned to ``schema_version ==
    "1"`` (:data:`PROVENANCE_SCHEMA_VERSION`): a reader must be able to tell
    which field set the evidence was written under, so a record from another
    schema version is refused at construction rather than misread.  It
    carries ``run_id`` (an opaque ``run_`` pseudonym matching
    ``run_[0-9a-f]{32}``), the source record, the execution observation, the
    estimator identity, the RNG contract, the approximation arm and the
    checkpoint record.  Outcome facts -- coverage, status, ``complete`` and
    ``failure`` -- deliberately live only on the
    :class:`~veridist.engine.outcome.ExecutionOutcome` held by the
    :class:`ExecutionReport`, never here, so there is one coverage truth.

    Example::

        >>> from veridist.engine.data_source import Replayability
        >>> from veridist.engine.delivery import AdapterKind, BufferObservation
        >>> from veridist.engine.pass_budget import PassObservation
        >>> from veridist.engine.provenance import (
        ...     AdapterProvenance, CheckpointNotUsed, EstimatorProvenance,
        ...     ExecutionObservation, ExecutionProvenance, ExactComputation,
        ...     PublicSourceId, RngPolicy, RngProvenance, SourceMutationStatus,
        ...     SourceProvenance, SourceRedaction, SourceRedactionReason,
        ...     SpoolNotUsed,
        ... )
        >>> metadata = ExecutionProvenance(
        ...     "1",
        ...     "run_" + "0" * 32,
        ...     SourceProvenance(
        ...         PublicSourceId("src_" + "0" * 32),
        ...         "schema-v1",
        ...         SourceRedaction(SourceRedactionReason.POLICY),
        ...         SourceMutationStatus.NOT_CHECKED,
        ...     ),
        ...     ExecutionObservation(
        ...         AdapterProvenance(AdapterKind.CSV, "1.2.3"),
        ...         "engine-v1",
        ...         Replayability.REPLAYABLE,
        ...         1,
        ...         PassObservation(2, 1),
        ...         BufferObservation(1024, 2048, 1024, 0, 0),
        ...         SpoolNotUsed(),
        ...     ),
        ...     EstimatorProvenance("exponential", "mle", "1", "a" * 64),
        ...     RngProvenance(RngPolicy.NO_RANDOMNESS, "none", None),
        ...     ExactComputation("streaming-sum-v1"),
        ...     CheckpointNotUsed(),
        ... )
        >>> (metadata.schema_version, metadata.run_id[:4])
        ('1', 'run_')
    """

    schema_version: str
    run_id: str
    source: SourceProvenance
    execution: ExecutionObservation
    estimator: EstimatorProvenance
    rng: RngProvenance
    approximation: ApproximationProvenance
    checkpoint: CheckpointProvenance

    def __post_init__(self) -> None:
        """Pin schema version 1 and enforce the closed record types.

        :raises ValueError: when ``schema_version`` is not exactly
            :data:`PROVENANCE_SCHEMA_VERSION` or ``run_id`` does not match
            ``run_[0-9a-f]{32}``.
        :raises TypeError: when ``run_id`` is not a ``str`` or any nested
            record is not the exact closed type.
        """
        if self.schema_version != PROVENANCE_SCHEMA_VERSION:
            raise ValueError("unsupported provenance schema version")
        if not isinstance(self.run_id, str):
            raise TypeError("run ID must be a string")
        if _RUN_ID.fullmatch(self.run_id) is None:
            raise ValueError("run ID must be an opaque run_ pseudonym")
        if type(self.source) is not SourceProvenance:
            raise TypeError("source provenance must be typed")
        if type(self.execution) is not ExecutionObservation:
            raise TypeError("execution observation must be typed")
        if type(self.estimator) is not EstimatorProvenance:
            raise TypeError("estimator provenance must be typed")
        if type(self.rng) is not RngProvenance:
            raise TypeError("RNG provenance must be typed")
        if type(self.approximation) not in {ExactComputation, ApproximateComputation}:
            raise TypeError("approximation provenance must be typed")
        if type(self.checkpoint) not in {CheckpointNotUsed, CheckpointUsed}:
            raise TypeError("checkpoint provenance must be typed")


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """One outcome plus metadata; the outcome is the sole coverage truth.

    The report pairs exactly one
    :class:`~veridist.engine.outcome.ExecutionOutcome` (complete, partial or
    failed) with exactly one :class:`ExecutionProvenance`.  The outcome owns
    coverage, status, ``complete`` and ``failure``; the metadata owns the run
    facts.  Nothing is duplicated across the two halves, so a consumer can
    never read two conflicting coverage truths from one report.

    Example::

        >>> from veridist.engine.data_source import Replayability
        >>> from veridist.engine.delivery import AdapterKind, BufferObservation
        >>> from veridist.engine.outcome import (
        ...     CompleteOutcome, KnownCoverage, KnownExtent, RowRange,
        ... )
        >>> from veridist.engine.pass_budget import PassObservation
        >>> from veridist.engine.provenance import (
        ...     AdapterProvenance, CheckpointNotUsed, EstimatorProvenance,
        ...     ExecutionObservation, ExecutionProvenance, ExecutionReport,
        ...     ExactComputation, PublicSourceId, RngPolicy, RngProvenance,
        ...     SourceMutationStatus, SourceProvenance, SourceRedaction,
        ...     SourceRedactionReason, SpoolNotUsed,
        ... )
        >>> metadata = ExecutionProvenance(
        ...     "1",
        ...     "run_" + "0" * 32,
        ...     SourceProvenance(
        ...         PublicSourceId("src_" + "0" * 32),
        ...         "schema-v1",
        ...         SourceRedaction(SourceRedactionReason.POLICY),
        ...         SourceMutationStatus.NOT_CHECKED,
        ...     ),
        ...     ExecutionObservation(
        ...         AdapterProvenance(AdapterKind.CSV, "1.2.3"),
        ...         "engine-v1",
        ...         Replayability.REPLAYABLE,
        ...         1,
        ...         PassObservation(2, 1),
        ...         BufferObservation(1024, 2048, 1024, 0, 0),
        ...         SpoolNotUsed(),
        ...     ),
        ...     EstimatorProvenance("exponential", "mle", "1", "a" * 64),
        ...     RngProvenance(RngPolicy.NO_RANDOMNESS, "none", None),
        ...     ExactComputation("streaming-sum-v1"),
        ...     CheckpointNotUsed(),
        ... )
        >>> outcome = CompleteOutcome(KnownCoverage(KnownExtent(0, 4), (RowRange(0, 4),), 2, 0))
        >>> report = ExecutionReport(outcome, metadata)
        >>> (report.outcome is outcome, report.provenance is metadata)
        (True, True)
    """

    outcome: ExecutionOutcome
    provenance: ExecutionProvenance

    def __post_init__(self) -> None:
        """Require one closed outcome and one closed metadata record.

        :raises TypeError: when ``outcome`` is not one of
            :class:`~veridist.engine.outcome.CompleteOutcome`,
            :class:`~veridist.engine.outcome.PartialOutcome`,
            :class:`~veridist.engine.outcome.FailedOutcome`, or ``provenance``
            is not an :class:`ExecutionProvenance`.
        """
        if type(self.outcome) not in {CompleteOutcome, PartialOutcome, FailedOutcome}:
            raise TypeError("outcome must be a closed execution outcome")
        if type(self.provenance) is not ExecutionProvenance:
            raise TypeError("provenance must be closed execution metadata")


def snapshot_execution_observation(
    *,
    plan: ExecutionPlan,
    pass_enforcer: PassEnforcer,
    buffer: BoundedChunkBuffer,
    adapter: AdapterProvenance,
    spool: SpoolProvenance,
) -> ExecutionObservation:
    """Snapshot only allowlisted typed and numeric facts from internal engine objects.

    The bridge from live engine state to the closed evidence record: it
    copies ``plan.replayability`` and ``plan.required_passes``, the
    enforcer's :class:`~veridist.engine.pass_budget.PassObservation` and the
    buffer's :class:`~veridist.engine.delivery.BufferObservation`, stamps the
    current :data:`veridist.__version__` as ``engine_version`` and attaches
    the caller's adapter and spool records.  Nothing else is read: the plan's
    provenance mapping, the buffer's payloads and any private engine state
    are never traversed, so a sentinel placed in them cannot leak into the
    snapshot.

    :param plan: the approved :class:`~veridist.engine.data_source.ExecutionPlan`;
        must be exactly that type.
    :param pass_enforcer: the live :class:`~veridist.engine.pass_budget.PassEnforcer`;
        must be exactly that type.
    :param buffer: the live :class:`~veridist.engine.delivery.BoundedChunkBuffer`;
        must be exactly that type.
    :param adapter: the adapter record to attach.
    :param spool: the spool record to attach (runtime fact, not plan intent).
    :returns: a frozen :class:`ExecutionObservation`.
    :raises TypeError: when ``plan``, ``pass_enforcer`` or ``buffer`` is not
        the exact type.

    Example::

        >>> from veridist import __version__
        >>> from veridist.engine.data_source import ExecutionPlan, Replayability
        >>> from veridist.engine.delivery import AdapterKind, BoundedChunkBuffer
        >>> from veridist.engine.pass_budget import PassEnforcer
        >>> from veridist.engine.provenance import (
        ...     AdapterProvenance, SpoolNotUsed, snapshot_execution_observation,
        ... )
        >>> plan = ExecutionPlan(1, None, {}, Replayability.REPLAYABLE)
        >>> observation = snapshot_execution_observation(
        ...     plan=plan,
        ...     pass_enforcer=PassEnforcer(max_passes=2),
        ...     buffer=BoundedChunkBuffer(chunk_bytes=4, max_inflight_bytes=8),
        ...     adapter=AdapterProvenance(AdapterKind.CSV, "1.2.3"),
        ...     spool=SpoolNotUsed(),
        ... )
        >>> (observation.required_passes, observation.passes.actual_pass_count,
        ...  observation.buffer.peak_inflight_bytes)
        (1, 0, 0)
        >>> observation.engine_version == __version__
        True
    """

    if type(plan) is not ExecutionPlan:
        raise TypeError("plan must be an ExecutionPlan")
    if type(pass_enforcer) is not PassEnforcer:
        raise TypeError("pass_enforcer must be a PassEnforcer")
    if type(buffer) is not BoundedChunkBuffer:
        raise TypeError("buffer must be a BoundedChunkBuffer")
    return ExecutionObservation(
        adapter=adapter,
        engine_version=__version__,
        replayability=plan.replayability,
        required_passes=plan.required_passes,
        passes=pass_enforcer.observation,
        buffer=buffer.observation,
        spool=spool,
    )


def checkpoint_observation_from_resume(
    resume: PublicResumeMetadata,
    *,
    accumulator_schema_version: str,
    final_generation: int,
    retry_count: int,
    commit_count: int,
    store_version: str,
    store_kind: CheckpointStoreKind = CheckpointStoreKind.IN_MEMORY_TEST_DOUBLE,
) -> CheckpointUsed:
    """Project only safe format/generation facts from internal resume metadata.

    The bridge from a :class:`~veridist.engine.resume.PublicResumeMetadata`
    to the schema 1 :class:`CheckpointUsed` record.  It keeps the resume
    generation as ``initial_generation``, marks the record ``resumed=True``,
    and takes the remaining facts from the caller.  The private parts of the
    resume record (source revision, committed ranges, plan digest) are never
    read, so they cannot reach the evidence.

    :param resume: the public resume metadata; must be exactly
        :class:`~veridist.engine.resume.PublicResumeMetadata`.
    :param accumulator_schema_version: token naming the accumulator schema.
    :param final_generation: the generation at the end of the run; the
        record enforces ``final_generation - resume.generation ==
        commit_count``.
    :param retry_count: non-negative retry count of the run.
    :param commit_count: non-negative commit count of the run.
    :param store_version: token naming the store build.
    :param store_kind: the store; defaults to
        :attr:`CheckpointStoreKind.IN_MEMORY_TEST_DOUBLE`.
    :returns: a frozen :class:`CheckpointUsed` with ``resumed=True``.
    :raises TypeError: when ``resume`` is not the exact type.

    Example::

        >>> from veridist.engine.provenance import checkpoint_observation_from_resume
        >>> from veridist.engine.resume import PublicResumeMetadata
        >>> resume = PublicResumeMetadata(
        ...     format_version=1,
        ...     source_id="s",
        ...     source_schema="1",
        ...     reducer_id="r",
        ...     accumulator_schema="sum-v1",
        ...     plan_digest="d",
        ...     cursor=1,
        ...     committed_ranges=((0, 1),),
        ...     generation=7,
        ... )
        >>> checkpoint = checkpoint_observation_from_resume(
        ...     resume,
        ...     accumulator_schema_version="sum-v1",
        ...     final_generation=8,
        ...     retry_count=2,
        ...     commit_count=1,
        ...     store_version="1",
        ... )
        >>> (checkpoint.resumed, checkpoint.initial_generation, checkpoint.commit_count)
        (True, 7, 1)
    """

    if type(resume) is not PublicResumeMetadata:
        raise TypeError("resume must be PublicResumeMetadata")
    return CheckpointUsed(
        resumed=True,
        checkpoint_schema_version=str(resume.format_version),
        accumulator_schema_version=accumulator_schema_version,
        initial_generation=resume.generation,
        final_generation=final_generation,
        retry_count=retry_count,
        commit_count=commit_count,
        store_kind=store_kind,
        store_version=store_version,
    )


def failure_record_from_error(
    error: EngineContractError,
    stage: FailureStage,
) -> FailureRecord:
    """Project only the typed code from an error; its context is never traversed.

    The bridge from a raised :class:`~veridist.engine.errors.EngineContractError`
    to the context-free :class:`~veridist.engine.outcome.FailureRecord`.
    Only ``error.code`` is read; the error's context mapping -- which may
    carry paths, digests or other sensitive values -- is deliberately not
    inspected, so nothing from it can reach the evidence.

    :param error: the engine error; must be an :class:`EngineContractError`
        instance (subclasses accepted).
    :param stage: the :class:`~veridist.engine.outcome.FailureStage` at
        which the failure occurred; must be exactly that type.
    :returns: a :class:`~veridist.engine.outcome.FailureRecord` holding
        ``(error.code, stage)``.
    :raises TypeError: when ``error`` is not an :class:`EngineContractError`
        or ``stage`` is not a :class:`FailureStage`.

    Example::

        >>> from veridist.engine.errors import EngineContractError, FailureCode
        >>> from veridist.engine.provenance import failure_record_from_error
        >>> record = failure_record_from_error(
        ...     EngineContractError(FailureCode.CANCELLED), FailureStage.CANCELLATION
        ... )
        >>> (record.code.value, record.stage.value)
        ('CANCELLED', 'cancellation')
    """

    if not isinstance(error, EngineContractError):
        raise TypeError("error must be an EngineContractError")
    if type(stage) is not FailureStage:
        raise TypeError("stage must be a FailureStage")
    return FailureRecord(error.code, stage)


def _range_value(value: RowRange) -> list[int]:
    """Project one :class:`~veridist.engine.outcome.RowRange` to ``[start, stop]``.

    The canonical JSON form of a range is the two-integer list; the tuple
    structure never reaches the wire.
    """
    return [value.start, value.stop]


def _coverage_value(value: KnownCoverage | UnknownMissingRanges) -> dict[str, object]:
    """Project a coverage object to its canonical dict.

    Both coverage kinds share ``accepted_chunk_count``,
    ``empty_chunk_count``, ``processed_ranges`` (as ``[start, stop]`` pairs)
    and ``processed_row_count``.  A :class:`KnownCoverage` adds ``extent``,
    ``kind: "known"``, ``missing_ranges`` and ``missing_row_count``; an
    :class:`UnknownMissingRanges` instead carries ``kind:
    "unknown_missing_ranges"`` and the typed ``reason`` code -- it has no
    extent because the final extent was never learned.  Key order here is
    irrelevant: the serializer sorts keys at dump time.
    """
    common: dict[str, object] = {
        "accepted_chunk_count": value.accepted_chunk_count,
        "empty_chunk_count": value.empty_chunk_count,
        "processed_ranges": [_range_value(item) for item in value.processed_ranges],
        "processed_row_count": value.processed_row_count,
    }
    if type(value) is UnknownMissingRanges:
        return {
            **common,
            "kind": "unknown_missing_ranges",
            "reason": value.reason.value,
        }
    known = cast(KnownCoverage, value)
    return {
        **common,
        "extent": [known.extent.start, known.extent.stop],
        "kind": "known",
        "missing_ranges": [_range_value(item) for item in known.missing_ranges],
        "missing_row_count": known.missing_row_count,
    }


def _source_value(value: SourceProvenance) -> dict[str, object]:
    """Project a :class:`SourceProvenance` to its canonical dict.

    The disclosure arm is tagged: ``{"algorithm", "kind": "hash", "value"}``
    for a :class:`SourceHash`, ``{"kind": "redacted", "reason"}`` for a
    :class:`SourceRedaction`.  Only the opaque pseudonym, the source schema
    tag and the typed disclosure reach the wire -- never a path or a URI.
    """
    disclosure: dict[str, object]
    if type(value.disclosure) is SourceHash:
        disclosure = {
            "algorithm": value.disclosure.algorithm.value,
            "kind": "hash",
            "value": value.disclosure.value,
        }
    else:
        redaction = cast(SourceRedaction, value.disclosure)
        disclosure = {"kind": "redacted", "reason": redaction.reason.value}
    return {
        "disclosure": disclosure,
        "mutation_status": value.mutation_status.value,
        "public_source_id": value.public_source_id.value,
        "schema_version": value.schema_version,
    }


def _spool_value(value: SpoolProvenance) -> dict[str, object]:
    """Project a spool record to its canonical dict.

    ``SpoolNotUsed`` becomes ``{"kind": "not_used"}``; a
    :class:`SpoolObservation` becomes ``{"kind": "used", "disk_budget_bytes",
    "retention", "cleanup_status"}``.  No path is ever projected.
    """
    if type(value) is SpoolNotUsed:
        return {"kind": "not_used"}
    used = cast(SpoolObservation, value)
    return {
        "cleanup_status": used.cleanup_status.value,
        "disk_budget_bytes": used.disk_budget_bytes,
        "kind": "used",
        "retention": used.retention.value,
    }


def _execution_value(value: ExecutionObservation) -> dict[str, object]:
    """Project an :class:`ExecutionObservation` to its canonical dict.

    The nested shapes are fixed: ``adapter`` as ``{kind, version}``,
    ``buffer`` with the five byte-bound counters, ``passes`` with
    ``{actual_pass_count, max_passes}`` and ``spool`` via :func:`_spool_value`.
    Enum members are projected to their ``.value`` strings.
    """
    return {
        "adapter": {"kind": value.adapter.kind.value, "version": value.adapter.version},
        "buffer": {
            "backpressure_event_count": value.buffer.backpressure_event_count,
            "chunk_bytes": value.buffer.chunk_bytes,
            "largest_retained_chunk_bytes": value.buffer.largest_retained_chunk_bytes,
            "max_inflight_bytes": value.buffer.max_inflight_bytes,
            "peak_inflight_bytes": value.buffer.peak_inflight_bytes,
        },
        "engine_version": value.engine_version,
        "passes": {
            "actual_pass_count": value.passes.actual_pass_count,
            "max_passes": value.passes.max_passes,
        },
        "replayability": value.replayability.value,
        "required_passes": value.required_passes,
        "spool": _spool_value(value.spool),
    }


def _rng_value(value: RngProvenance) -> dict[str, object]:
    """Project an :class:`RngProvenance` to its canonical dict.

    ``seed`` appears only under ``EXPLICIT_SEED``; the other policies omit
    the key entirely rather than encoding ``null``, so the wire form states
    exactly which policy applied.
    """
    result: dict[str, object] = {
        "algorithm_id": value.algorithm_id,
        "policy": value.policy.value,
    }
    if value.seed is not None:
        result["seed"] = value.seed
    return result


def _approximation_value(value: ApproximationProvenance) -> dict[str, object]:
    """Project an approximation arm to its canonical dict.

    ``ExactComputation`` becomes ``{"kind": "exact", "method_id"}``;
    :class:`ApproximateComputation` adds ``error_contract_id`` and tags
    ``kind: "approximate"``.
    """
    if type(value) is ExactComputation:
        return {"kind": "exact", "method_id": value.method_id}
    approximate = cast(ApproximateComputation, value)
    return {
        "error_contract_id": approximate.error_contract_id,
        "kind": "approximate",
        "method_id": approximate.method_id,
    }


def _checkpoint_value(value: CheckpointProvenance) -> dict[str, object]:
    """Project a checkpoint record to its canonical dict.

    ``CheckpointNotUsed`` becomes ``{"kind": "not_used"}``; a
    :class:`CheckpointUsed` is projected field by field with the store kind
    as its ``.value`` string.  The generation facts are projected, never the
    private resume state behind them.
    """
    if type(value) is CheckpointNotUsed:
        return {"kind": "not_used"}
    used = cast(CheckpointUsed, value)
    return {
        "accumulator_schema_version": used.accumulator_schema_version,
        "checkpoint_schema_version": used.checkpoint_schema_version,
        "commit_count": used.commit_count,
        "final_generation": used.final_generation,
        "initial_generation": used.initial_generation,
        "kind": "used",
        "resumed": used.resumed,
        "retry_count": used.retry_count,
        "store_kind": used.store_kind.value,
        "store_version": used.store_version,
    }


def to_canonical_json_bytes(report: ExecutionReport) -> bytes:
    """Encode the closed report schema as deterministic compact UTF-8 JSON.

    The schema 1 wire form.  Top-level keys are ``approximation``,
    ``checkpoint``, ``complete``, ``coverage``, ``estimator``, ``execution``,
    ``rng``, ``run_id``, ``schema_version``, ``source`` and ``status``;
    ``failure`` (``{code, stage}``) is added exactly for
    :class:`~veridist.engine.outcome.PartialOutcome` and
    :class:`~veridist.engine.outcome.FailedOutcome`.  Canonical order comes
    from ``sort_keys=True`` at dump time; compact separators,
    ``ensure_ascii=False`` and ``allow_nan=False`` make the bytes stable:
    equal reports always encode to equal bytes, any changed fact changes the
    bytes, and non-finite floats are refused instead of silently encoded.

    :param report: the closed :class:`ExecutionReport`; must be exactly that
        type, so an open mapping (for example a plan's provenance mapping)
        can never be encoded.
    :returns: the UTF-8 encoded canonical JSON.
    :raises TypeError: when ``report`` is not an :class:`ExecutionReport`.

    Example::

        >>> import json
        >>> from veridist.engine.data_source import Replayability
        >>> from veridist.engine.delivery import AdapterKind, BufferObservation
        >>> from veridist.engine.outcome import (
        ...     CompleteOutcome, KnownCoverage, KnownExtent, RowRange,
        ... )
        >>> from veridist.engine.pass_budget import PassObservation
        >>> from veridist.engine.provenance import (
        ...     AdapterProvenance, CheckpointNotUsed, EstimatorProvenance,
        ...     ExecutionObservation, ExecutionProvenance, ExecutionReport,
        ...     ExactComputation, PublicSourceId, RngPolicy, RngProvenance,
        ...     SourceMutationStatus, SourceProvenance, SourceRedaction,
        ...     SourceRedactionReason, SpoolNotUsed, to_canonical_json_bytes,
        ... )
        >>> metadata = ExecutionProvenance(
        ...     "1",
        ...     "run_" + "0" * 32,
        ...     SourceProvenance(
        ...         PublicSourceId("src_" + "0" * 32),
        ...         "schema-v1",
        ...         SourceRedaction(SourceRedactionReason.POLICY),
        ...         SourceMutationStatus.NOT_CHECKED,
        ...     ),
        ...     ExecutionObservation(
        ...         AdapterProvenance(AdapterKind.CSV, "1.2.3"),
        ...         "engine-v1",
        ...         Replayability.REPLAYABLE,
        ...         1,
        ...         PassObservation(2, 1),
        ...         BufferObservation(1024, 2048, 1024, 0, 0),
        ...         SpoolNotUsed(),
        ...     ),
        ...     EstimatorProvenance("exponential", "mle", "1", "a" * 64),
        ...     RngProvenance(RngPolicy.NO_RANDOMNESS, "none", None),
        ...     ExactComputation("streaming-sum-v1"),
        ...     CheckpointNotUsed(),
        ... )
        >>> report = ExecutionReport(
        ...     CompleteOutcome(KnownCoverage(KnownExtent(0, 4), (RowRange(0, 4),), 2, 0)),
        ...     metadata,
        ... )
        >>> data = to_canonical_json_bytes(report)
        >>> data == to_canonical_json_bytes(report)
        True
        >>> data.startswith(b'{"approximation":{"kind":"exact","method_id":"streaming-sum-v1"}')
        True
        >>> json.loads(data)["status"], json.loads(data)["coverage"]["kind"]
        ('complete', 'known')
    """

    if type(report) is not ExecutionReport:
        raise TypeError("report must be an ExecutionReport")
    outcome = report.outcome
    metadata = report.provenance
    value: dict[str, object] = {
        "approximation": _approximation_value(metadata.approximation),
        "checkpoint": _checkpoint_value(metadata.checkpoint),
        "complete": outcome.complete,
        "coverage": _coverage_value(outcome.coverage),
        "estimator": {
            "estimator_id": metadata.estimator.estimator_id,
            "family_id": metadata.estimator.family_id,
            "settings_sha256": metadata.estimator.settings_sha256,
            "version": metadata.estimator.estimator_version,
        },
        "execution": _execution_value(metadata.execution),
        "rng": _rng_value(metadata.rng),
        "run_id": metadata.run_id,
        "schema_version": metadata.schema_version,
        "source": _source_value(metadata.source),
        "status": outcome.status.value,
    }
    if type(outcome) in {PartialOutcome, FailedOutcome}:
        incomplete = cast(PartialOutcome | FailedOutcome, outcome)
        value["failure"] = {
            "code": incomplete.failure.code.value,
            "stage": incomplete.failure.stage.value,
        }
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ScalePartitionProvenance:
    """One partition of a scale source: its identity, size and fingerprint.

    ``fingerprint`` is ``None`` exactly when ``fingerprint_level`` is ``"none"``;
    such a partition is not resumable. The identifier is whatever the source calls
    the partition and, for a file source, names the file, so it is a locator.

    Validation (``__post_init__``): ``partition_id`` must be a non-empty
    ``str`` (``TypeError`` otherwise); ``ordinal`` and, when not ``None``,
    ``rows`` must be non-negative integers; ``fingerprint_level`` must be one
    of ``"none"``, ``"metadata"`` or ``"content"``; level ``"none"`` forbids a
    fingerprint and every other level requires one matching
    ``sha256:[0-9a-f]{64}`` (``ValueError`` otherwise).  The fingerprint is a
    digest, not data: the record proves a partition's content was observed
    without retaining any of it.

    Example::

        >>> from veridist.engine.provenance import ScalePartitionProvenance
        >>> part = ScalePartitionProvenance(
        ...     "a.parquet#0", 0, 10, "sha256:" + "c" * 64, "metadata"
        ... )
        >>> (part.partition_id, part.ordinal, part.rows, part.fingerprint_level)
        ('a.parquet#0', 0, 10, 'metadata')
    """

    partition_id: str
    ordinal: int
    rows: int | None
    fingerprint: str | None
    fingerprint_level: str

    def __post_init__(self) -> None:
        """Enforce the identifier, count, level and fingerprint rules above.

        :raises TypeError: when ``partition_id`` is not a non-empty ``str``,
            or a count or fingerprint field has the wrong type.
        :raises ValueError: when a count is negative, the level is unknown,
            or the level/fingerprint pairing is violated.
        """
        if not isinstance(self.partition_id, str) or not self.partition_id:
            raise TypeError("partition ID must be a non-empty string")
        _require_non_negative_integer("ordinal", self.ordinal)
        if self.rows is not None:
            _require_non_negative_integer("rows", self.rows)
        if self.fingerprint_level not in _FINGERPRINT_LEVELS:
            raise ValueError("fingerprint level must be none, metadata or content")
        if self.fingerprint_level == "none":
            if self.fingerprint is not None:
                raise ValueError("a partition without a fingerprint level has no fingerprint")
        elif (
            not isinstance(self.fingerprint, str)
            or _FINGERPRINT.fullmatch(self.fingerprint) is None
        ):
            raise ValueError("fingerprint must be sha256: and 64 lowercase hex digits")


@dataclass(frozen=True, slots=True)
class ScaleStateProvenance:
    """The canonical state a scale fit was computed from: its type and its SHA-256.

    ``state_tag`` is an allowlisted token naming the state (for example
    ``"scale.normal"``), ``state_schema_version`` a positive integer naming
    the state format, and ``digest_sha256`` the bare lowercase SHA-256 of the
    state's canonical encoding.  The record proves which state the estimate
    was derived from without retaining the state itself.

    Example::

        >>> from veridist.engine.provenance import ScaleStateProvenance
        >>> state = ScaleStateProvenance("scale.normal", 1, "a" * 64)
        >>> (state.state_tag, state.state_schema_version, len(state.digest_sha256))
        ('scale.normal', 1, 64)
    """

    state_tag: str
    state_schema_version: int
    digest_sha256: str

    def __post_init__(self) -> None:
        """Require a token tag, a positive schema version and a bare digest.

        :raises TypeError: when any field has the wrong type.
        :raises ValueError: when the tag is not a token, the version is not
            positive, or the digest is not 64 lowercase hex digits.
        """
        _require_token("state tag", self.state_tag)
        _require_positive_integer("state schema version", self.state_schema_version)
        _require_sha256("state digest", self.digest_sha256)


@dataclass(frozen=True, slots=True)
class ScaleEnvironmentProvenance:
    """The numpy version and the digest of its log and exp results on a reference sample.

    ``numpy_version`` is an allowlisted token and ``digest_sha256`` the bare
    lowercase SHA-256 of the reference-sample results, so two environments
    producing different floating-point behaviour are distinguishable in the
    evidence without either environment's internals being retained.

    Example::

        >>> from veridist.engine.provenance import ScaleEnvironmentProvenance
        >>> environment = ScaleEnvironmentProvenance("2.5.4", "b" * 64)
        >>> (environment.numpy_version, len(environment.digest_sha256))
        ('2.5.4', 64)
    """

    numpy_version: str
    digest_sha256: str

    def __post_init__(self) -> None:
        """Require a token version and a bare digest.

        :raises TypeError: when either field has the wrong type.
        :raises ValueError: when the version is not a token or the digest is
            not 64 lowercase hex digits.
        """
        _require_token("numpy version", self.numpy_version)
        _require_sha256("environment digest", self.digest_sha256)


@dataclass(frozen=True, slots=True)
class ScalePassRecord:
    """One read of the source by a multi-pass fit or by inference from a fit.

    ``role`` is ``"statistics"`` (the first pass: the count, the exact sums and the
    extremes), ``"grid"`` (the initial grid of candidate parameter values),
    ``"expansion"`` (a further grid outward) or ``"iteration"`` (one Newton step, whose
    last one also carries the report). The passes of inference from a fit are
    ``"profile_window"`` (the nodes of the window of a profile likelihood),
    ``"profile_refinement"`` (further nodes of the same window),
    ``"profile_confirmation"`` (exact sums at the points the intervals are reported at) and
    ``"gof"`` (the counts of the goodness-of-fit pass, one parameter vector).
    ``points`` is the number of candidate parameter values the pass evaluated (zero for
    ``"statistics"``). ``log_low`` and ``log_high`` are the smallest and largest natural
    logarithm of a candidate of a pass over a range of candidates, and ``None`` for the
    other roles.

    Validation (``__post_init__``): the role must be one of the eight names
    above; ``points`` a non-negative integer; ``log_low``/``log_high`` either
    both ``None`` or both finite ``float`` (a ``bool`` or a non-finite value
    is a ``TypeError``) with ``log_low <= log_high``; a ranged role
    (``"grid"``, ``"expansion"``, ``"profile_window"``,
    ``"profile_refinement"``, ``"profile_confirmation"``) must carry the
    range and every other role must not; and ``role == "statistics"`` if and
    only if ``points == 0``.  The record holds no data value -- only roles,
    counts and candidate-coordinate ranges.

    Example::

        >>> from veridist.engine.provenance import ScalePassRecord
        >>> first = ScalePassRecord("statistics", 0, None, None)
        >>> grid = ScalePassRecord("grid", 8, -8.0, 8.0)
        >>> (first.role, first.points, grid.points, grid.log_low, grid.log_high)
        ('statistics', 0, 8, -8.0, 8.0)
    """

    role: str
    points: int
    log_low: float | None
    log_high: float | None

    def __post_init__(self) -> None:
        """Enforce the role/points/range matrix described above.

        :raises TypeError: when ``log_low`` or ``log_high`` is neither
            ``None`` nor a finite ``float``.
        :raises ValueError: when the role is unknown, a count is negative,
            the range is inverted or half-given, the range does not belong to
            the role, or the statistics/points equivalence is violated.
        """
        if self.role not in _SCALE_PASS_ROLES:
            raise ValueError("pass role is not one of the scale pass roles")
        _require_non_negative_integer("points", self.points)
        for name, value in (("log_low", self.log_low), ("log_high", self.log_high)):
            if value is not None and (type(value) is not float or not isfinite(value)):
                raise TypeError(f"{name} must be a finite float or None")
        if (self.log_low is None) != (self.log_high is None):
            raise ValueError("log_low and log_high are given together or not at all")
        if self.log_low is not None and self.log_high is not None and self.log_low > self.log_high:
            raise ValueError("log_low must not exceed log_high")
        if (self.role in _SCALE_RANGED_ROLES) != (self.log_low is not None):
            raise ValueError("only a pass over a range of candidates has a logarithmic range")
        if (self.role == "statistics") != (self.points == 0):
            raise ValueError("only the statistics pass has no candidate points")


@dataclass(frozen=True, slots=True)
class ScalePassProvenance:
    """The passes a multi-pass fit made over its source.

    ``pass_budget`` is the caller's budget, ``minimum_passes`` and ``maximum_passes`` the
    bounds the plan published before the first read, ``pass_count`` the number of reads
    the fit made and ``records`` one record per read in order. The record holds no data
    value.

    Validation (``__post_init__``): the three plan counts are positive
    integers and ``pass_count`` a non-negative one; ``minimum_passes <=
    maximum_passes``; ``pass_budget >= minimum_passes``; ``records`` must be
    a ``tuple`` of :class:`ScalePassRecord`; ``pass_count == len(records)``;
    and ``pass_count <= min(pass_budget, maximum_passes)``.

    Example::

        >>> from veridist.engine.provenance import ScalePassProvenance, ScalePassRecord
        >>> plan = ScalePassProvenance(
        ...     8,
        ...     3,
        ...     17,
        ...     2,
        ...     (
        ...         ScalePassRecord("statistics", 0, None, None),
        ...         ScalePassRecord("grid", 8, -8.0, 8.0),
        ...     ),
        ... )
        >>> (plan.pass_budget, plan.minimum_passes, plan.maximum_passes, plan.pass_count)
        (8, 3, 17, 2)
    """

    pass_budget: int
    minimum_passes: int
    maximum_passes: int
    pass_count: int
    records: tuple[ScalePassRecord, ...]

    def __post_init__(self) -> None:
        """Enforce the budget/bound/count consistency above.

        :raises TypeError: when a count has the wrong type or ``records`` is
            not a ``tuple`` of :class:`ScalePassRecord`.
        :raises ValueError: when the bounds are inverted, the budget is below
            the minimum, ``pass_count`` disagrees with ``records`` or exceeds
            the budget or the plan maximum.
        """
        _require_positive_integer("pass_budget", self.pass_budget)
        _require_positive_integer("minimum_passes", self.minimum_passes)
        _require_positive_integer("maximum_passes", self.maximum_passes)
        _require_non_negative_integer("pass_count", self.pass_count)
        if self.minimum_passes > self.maximum_passes:
            raise ValueError("minimum_passes must not exceed maximum_passes")
        if self.pass_budget < self.minimum_passes:
            raise ValueError("pass_budget must not be below minimum_passes")
        if type(self.records) is not tuple or any(
            type(item) is not ScalePassRecord for item in self.records
        ):
            raise TypeError("records must be a tuple of pass records")
        if self.pass_count != len(self.records):
            raise ValueError("pass_count must equal the number of records")
        if self.pass_count > min(self.pass_budget, self.maximum_passes):
            raise ValueError("pass_count must not exceed the budget or the plan maximum")


@dataclass(frozen=True, slots=True)
class ScaleSpoolPartitionProvenance:
    """What a local spool holds of one partition: its row count and content digest.

    ``ordinal`` is the partition's place in the source's canonical order (the same
    ordinal as its :class:`ScalePartitionProvenance`), ``rows`` the number of values
    written and ``digest_sha256`` the SHA-256 of those values as little-endian binary64,
    in the order they were written. The record holds no path and no data value.

    Validation (``__post_init__``): ``ordinal`` and ``rows`` non-negative
    integers, ``digest_sha256`` 64 lowercase hex digits.

    Example::

        >>> from veridist.engine.provenance import ScaleSpoolPartitionProvenance
        >>> spooled = ScaleSpoolPartitionProvenance(0, 10, "a" * 64)
        >>> (spooled.ordinal, spooled.rows, len(spooled.digest_sha256))
        (0, 10, 64)
    """

    ordinal: int
    rows: int
    digest_sha256: str

    def __post_init__(self) -> None:
        """Require non-negative counts and a bare SHA-256 digest.

        :raises TypeError: when a count is not an ``int`` or the digest is
            not a ``str``.
        :raises ValueError: when a count is negative or the digest is not 64
            lowercase hex digits.
        """
        _require_non_negative_integer("ordinal", self.ordinal)
        _require_non_negative_integer("rows", self.rows)
        _require_sha256("spool digest", self.digest_sha256)


@dataclass(frozen=True, slots=True)
class ScaleSpoolProvenance:
    """A fit used a local spool: the rows it holds and the digest of each partition.

    ``row_count`` is the total of the partition rows and ``partitions`` has one record
    per partition in canonical order. Every read of the spool was checked against these
    digests.

    Validation (``__post_init__``): ``row_count`` a non-negative integer;
    ``partitions`` a ``tuple`` of :class:`ScaleSpoolPartitionProvenance`; and
    ``row_count == sum(item.rows for item in partitions)`` -- the total is
    derived from the records, never trusted separately.

    Example::

        >>> from veridist.engine.provenance import (
        ...     ScaleSpoolPartitionProvenance, ScaleSpoolProvenance,
        ... )
        >>> spool = ScaleSpoolProvenance(
        ...     10, (ScaleSpoolPartitionProvenance(0, 10, "a" * 64),)
        ... )
        >>> (spool.row_count, spool.partitions[0].ordinal)
        (10, 0)
    """

    row_count: int
    partitions: tuple[ScaleSpoolPartitionProvenance, ...]

    def __post_init__(self) -> None:
        """Enforce the record type and the row-total identity above.

        :raises TypeError: when ``row_count`` is not an ``int`` or
            ``partitions`` is not a ``tuple`` of spool partition records.
        :raises ValueError: when ``row_count`` is negative or disagrees with
            the total of the partition rows.
        """
        _require_non_negative_integer("row_count", self.row_count)
        if type(self.partitions) is not tuple or any(
            type(item) is not ScaleSpoolPartitionProvenance for item in self.partitions
        ):
            raise TypeError("partitions must be a tuple of spool partition provenance")
        if self.row_count != sum(item.rows for item in self.partitions):
            raise ValueError("row_count must equal the total of the partition rows")


@dataclass(frozen=True, slots=True)
class ScaleExecutionPassProvenance:
    """How one data pass of a scale fit was executed.

    ``executor`` is what read the partitions (``"serial"``, ``"threads"`` or
    ``"processes"``) and ``workers`` how many threads or processes did (1 when serial).
    ``tasks`` is the number of partitions and ``retries`` how many times a partition was read
    again after a transient error. ``downgrade`` is the reason the pass was read serially
    though the fit asked for threads or processes, and ``None`` when it was not.

    Validation (``__post_init__``): ``executor`` one of the three names;
    ``workers`` positive; ``tasks`` and ``retries`` non-negative; ``downgrade``
    ``None`` or one of the six known reasons (``single_partition``,
    ``single_use_source``, ``engine_managed``, ``in_memory_data``,
    ``undeclared_source``, ``spool_first_pass``); a serial pass has exactly one
    worker; and only a serial pass may carry a downgrade.

    Example::

        >>> from veridist.engine.provenance import ScaleExecutionPassProvenance
        >>> item = ScaleExecutionPassProvenance("threads", 4, 6, 1, None)
        >>> (item.executor, item.workers, item.tasks, item.retries, item.downgrade)
        ('threads', 4, 6, 1, None)
    """

    executor: str
    workers: int
    tasks: int
    retries: int
    downgrade: str | None

    def __post_init__(self) -> None:
        """Enforce the executor vocabulary and the serial/downgrade rules above.

        :raises TypeError: when a count has the wrong type.
        :raises ValueError: when the executor or downgrade name is unknown, a
            count is out of range, a serial pass has more than one worker, or a
            non-serial pass carries a downgrade.
        """
        if self.executor not in _SCALE_EXECUTORS:
            raise ValueError("executor must be serial, threads or processes")
        _require_positive_integer("workers", self.workers)
        _require_non_negative_integer("tasks", self.tasks)
        _require_non_negative_integer("retries", self.retries)
        if self.downgrade is not None and self.downgrade not in _SCALE_DOWNGRADES:
            raise ValueError("downgrade must be a known reason or None")
        if self.executor == "serial" and self.workers != 1:
            raise ValueError("a serial pass has one worker")
        if self.downgrade is not None and self.executor != "serial":
            raise ValueError("only a serial pass was downgraded")


@dataclass(frozen=True, slots=True)
class ScaleExecutionProvenance:
    """The executor a scale fit was given and what each of its data passes did with it.

    ``executor`` and ``requested_workers`` are the request (``"serial"`` and 1 for the serial
    executor). ``passes`` has one record per data pass in order; for a multi-pass fit they
    are the passes of ``ScaleProvenance.passes`` and for a one-pass fit there is one.
    ``effective_workers`` is the most workers any pass used, ``retries`` the re-reads of all
    passes and ``downgrade`` the reason of the first downgraded pass, if any. A request is
    capped by the cores of the host and by the number of partitions, so the effective count
    can be lower without a downgrade. The record holds no data value and no path.

    Validation (``__post_init__``): the executor vocabulary and positive
    ``requested_workers`` as above; the serial executor has one worker;
    ``passes`` is a ``tuple`` of :class:`ScaleExecutionPassProvenance`; no
    pass used more workers than were requested; a pass without a downgrade
    used the requested executor; and the serial executor never downgrades.

    Example::

        >>> from veridist.engine.provenance import (
        ...     ScaleExecutionPassProvenance, ScaleExecutionProvenance,
        ... )
        >>> execution = ScaleExecutionProvenance(
        ...     "threads", 8, (ScaleExecutionPassProvenance("threads", 4, 6, 1, None),)
        ... )
        >>> (execution.effective_workers, execution.retries, execution.downgrade)
        (4, 1, None)
    """

    executor: str
    requested_workers: int
    passes: tuple[ScaleExecutionPassProvenance, ...]

    def __post_init__(self) -> None:
        """Enforce the request vocabulary and the per-pass consistency above.

        :raises TypeError: when a count has the wrong type or ``passes`` is
            not a ``tuple`` of execution pass records.
        :raises ValueError: when the executor name or ``requested_workers``
            is invalid, the serial rules are violated, a pass exceeded the
            requested workers, an un-downgraded pass used a different
            executor, or the serial executor carried a downgrade.
        """
        if self.executor not in _SCALE_EXECUTORS:
            raise ValueError("executor must be serial, threads or processes")
        _require_positive_integer("requested_workers", self.requested_workers)
        if self.executor == "serial" and self.requested_workers != 1:
            raise ValueError("the serial executor has one worker")
        if type(self.passes) is not tuple or any(
            type(item) is not ScaleExecutionPassProvenance for item in self.passes
        ):
            raise TypeError("passes must be a tuple of execution pass provenance")
        for item in self.passes:
            if item.workers > self.requested_workers:
                raise ValueError("a pass cannot use more workers than were requested")
            if item.downgrade is None and item.executor != self.executor:
                raise ValueError("a pass that was not downgraded used the requested executor")
            if self.executor == "serial" and item.downgrade is not None:
                raise ValueError("the serial executor is not downgraded")

    @property
    def effective_workers(self) -> int:
        """The most workers any pass used; ``1`` when there are no passes."""
        return max((item.workers for item in self.passes), default=1)

    @property
    def retries(self) -> int:
        """The total transient re-reads across all passes."""
        return sum(item.retries for item in self.passes)

    @property
    def downgrade(self) -> str | None:
        """The reason of the first downgraded pass, or ``None``."""
        return next((item.downgrade for item in self.passes if item.downgrade is not None), None)


@dataclass(frozen=True, slots=True)
class ScaleCheckpointPassProvenance:
    """What one data pass of a checkpointed fit did with the partition-state store.

    ``partitions`` is the number of partitions of the pass and ``pass_index`` its place in
    the fit. ``replayed`` says the whole pass was taken from the pass ledger: nothing was
    read, and ``reused`` is then every partition. Otherwise ``reused`` partitions had a
    committed state that was used without reading them and ``read`` partitions were read
    and committed in this run (fewer than the rest when the run ended with a failure).

    Validation (``__post_init__``): ``pass_index``, ``partitions``, ``reused``
    and ``read`` non-negative integers; ``replayed`` a ``bool``;
    ``reused + read <= partitions``; and a replayed pass reuses every
    partition and reads none.

    Example::

        >>> from veridist.engine.provenance import ScaleCheckpointPassProvenance
        >>> step = ScaleCheckpointPassProvenance(0, 2, False, 1, 1)
        >>> (step.pass_index, step.partitions, step.reused, step.read)
        (0, 2, 1, 1)
    """

    pass_index: int
    partitions: int
    replayed: bool
    reused: int
    read: int

    def __post_init__(self) -> None:
        """Enforce the counts, the bool and the replay rules above.

        :raises TypeError: when a count is not an ``int`` or ``replayed`` is
            not a ``bool``.
        :raises ValueError: when a count is negative, ``reused + read``
            exceeds ``partitions``, or a replayed pass did not reuse every
            partition and read none.
        """
        _require_non_negative_integer("pass_index", self.pass_index)
        _require_non_negative_integer("partitions", self.partitions)
        _require_non_negative_integer("reused", self.reused)
        _require_non_negative_integer("read", self.read)
        if type(self.replayed) is not bool:
            raise TypeError("replayed must be a bool")
        if self.reused + self.read > self.partitions:
            raise ValueError("reused and read partitions cannot exceed the partitions")
        if self.replayed and (self.read != 0 or self.reused != self.partitions):
            raise ValueError("a replayed pass reuses every partition and reads none")


@dataclass(frozen=True, slots=True)
class ScaleCheckpointProvenance:
    """A scale fit used a partition-state store: the job, and what it reused and read.

    ``store_kind`` and ``store_format_version`` name the store and ``job_digest_sha256`` is
    the digest of the identity of the job. ``resumed`` says the store already held the job.
    ``incremental`` repeats the request; ``added_partitions`` and ``removed_partitions``
    count the partitions that joined or left the source since the job was started (accepted
    by an incremental fit), ``recomputed_partitions`` the partitions that had changed and
    were read again, and ``restarted`` says the stored passes of a multi-pass fit were
    discarded because of that. ``passes`` has one record per data pass in order. The record
    holds no path, partition identifier, fingerprint or state.

    Validation (``__post_init__``): ``store_kind`` a token and
    ``store_format_version`` a positive integer; ``job_digest_sha256`` a bare
    SHA-256; ``resumed``, ``incremental`` and ``restarted`` ``bool``; the three
    partition-change counts non-negative; ``passes`` a ``tuple`` of
    :class:`ScaleCheckpointPassProvenance` numbered from zero in order; a job
    that was started (``resumed`` false) has nothing to reuse or amend;
    added/removed partitions require an incremental fit; and a restart
    follows from at least one recomputed partition.

    Example::

        >>> from veridist.engine.provenance import (
        ...     ScaleCheckpointPassProvenance, ScaleCheckpointProvenance,
        ... )
        >>> checkpoint = ScaleCheckpointProvenance(
        ...     "sqlite_partition", 2, "a" * 64, True, False, 0, 0, 0, False,
        ...     (ScaleCheckpointPassProvenance(0, 2, False, 1, 1),),
        ... )
        >>> (checkpoint.reused_partitions, checkpoint.read_partitions, checkpoint.replayed_passes)
        (1, 1, 0)
    """

    store_kind: str
    store_format_version: int
    job_digest_sha256: str
    resumed: bool
    incremental: bool
    added_partitions: int
    removed_partitions: int
    recomputed_partitions: int
    restarted: bool
    passes: tuple[ScaleCheckpointPassProvenance, ...]

    def __post_init__(self) -> None:
        """Enforce the store identity, the flags and the reuse rules above.

        :raises TypeError: when a field has the wrong type (including a
            non-``bool`` flag or a ``passes`` that is not a tuple of
            checkpoint pass records).
        :raises ValueError: when the store version is not positive, the
            digest is not a bare SHA-256, a count is negative, the pass
            indexes are not ``0..n-1`` in order, a fresh job claims reuse or
            amendments, added/removed partitions appear without an
            incremental fit, or a restart has no recomputed partition.
        """
        _require_token("store kind", self.store_kind)
        _require_positive_integer("store_format_version", self.store_format_version)
        _require_sha256("job digest", self.job_digest_sha256)
        for name in ("resumed", "incremental", "restarted"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        _require_non_negative_integer("added_partitions", self.added_partitions)
        _require_non_negative_integer("removed_partitions", self.removed_partitions)
        _require_non_negative_integer("recomputed_partitions", self.recomputed_partitions)
        if type(self.passes) is not tuple or any(
            type(item) is not ScaleCheckpointPassProvenance for item in self.passes
        ):
            raise TypeError("passes must be a tuple of checkpoint pass provenance")
        if tuple(item.pass_index for item in self.passes) != tuple(range(len(self.passes))):
            raise ValueError("pass records are numbered from zero in order")
        if not self.resumed and (
            self.added_partitions
            or self.removed_partitions
            or self.recomputed_partitions
            or self.restarted
            or any(item.replayed or item.reused for item in self.passes)
        ):
            raise ValueError("a job that was started has nothing to reuse or amend")
        if (self.added_partitions or self.removed_partitions) and not self.incremental:
            raise ValueError("partitions are added or removed by an incremental fit only")
        if self.restarted and not self.recomputed_partitions:
            raise ValueError("a restart follows from a recomputed partition")

    @property
    def reused_partitions(self) -> int:
        """The partitions whose committed state was used, over all passes."""

        return sum(item.reused for item in self.passes)

    @property
    def read_partitions(self) -> int:
        """The partitions read and committed in this run, over all passes."""

        return sum(item.read for item in self.passes)

    @property
    def replayed_passes(self) -> int:
        """The passes taken from the pass ledger."""

        return sum(item.replayed for item in self.passes)


@dataclass(frozen=True, slots=True)
class ScaleProvenance:
    """Closed facts about a fit computed from a scale source (provenance schema 2).

    ``partitions`` is the source's partition list in canonical order and
    ``partition_count`` its length. ``row_count`` is the number of rows the fit
    read, ``max_rows`` the cap on the rows of one batch, ``state`` the state the
    estimate was derived from (``None`` only when no state exists because the data
    were refused) and ``environment`` the numeric environment the logarithms were
    evaluated in. ``passes`` is the pass record of a multi-pass fit and ``None`` for a
    fit that reads its source once. ``spool`` is the record of the local spool a fit
    used and ``None`` for a fit that used none; its partitions are those of
    ``partitions``. ``execution`` is the record of the executor a fit was given and ``None``
    for a fit that was given none. The record holds no data value and no path.

    Version compatibility: ``schema_version`` must be exactly
    :data:`SCALE_PROVENANCE_SCHEMA_VERSION` (``"2"``); the schema 1
    :class:`ExecutionProvenance` refuses ``"2"`` and this record refuses
    ``"1"``, so the two evidence families can never be confused.

    Validation (``__post_init__``) beyond the nested records' own checks:
    ``source_kind`` a token; ``partitions`` a ``tuple`` of
    :class:`ScalePartitionProvenance` with unique ``partition_id``;
    ``partition_count == len(partitions)``; ``row_count`` non-negative;
    ``max_rows`` positive; ``state`` and ``environment`` typed (``state`` may
    be ``None``); ``passes`` typed or ``None``; a spool without a checkpoint
    holds exactly the source's partitions (same ordinals, same row total) and
    with a checkpoint holds source partitions each at most once; and the
    execution and checkpoint records each have one entry per data pass (one
    when ``passes`` is ``None``), with no checkpoint pass covering more
    partitions than the source has.

    Example::

        >>> from veridist.engine.provenance import (
        ...     ScaleEnvironmentProvenance, ScalePartitionProvenance,
        ...     ScaleProvenance, ScaleStateProvenance,
        ... )
        >>> record = ScaleProvenance(
        ...     "2",
        ...     "parquet",
        ...     (
        ...         ScalePartitionProvenance(
        ...             "a.parquet#0", 0, 10, "sha256:" + "c" * 64, "metadata"
        ...         ),
        ...     ),
        ...     1,
        ...     10,
        ...     4096,
        ...     ScaleStateProvenance("scale.normal", 1, "a" * 64),
        ...     ScaleEnvironmentProvenance("2.5.4", "b" * 64),
        ... )
        >>> (record.schema_version, record.partition_count, record.row_count)
        ('2', 1, 10)
    """

    schema_version: str
    source_kind: str
    partitions: tuple[ScalePartitionProvenance, ...]
    partition_count: int
    row_count: int
    max_rows: int
    state: ScaleStateProvenance | None
    environment: ScaleEnvironmentProvenance
    passes: ScalePassProvenance | None = None
    spool: ScaleSpoolProvenance | None = None
    execution: ScaleExecutionProvenance | None = None
    checkpoint: ScaleCheckpointProvenance | None = None

    def __post_init__(self) -> None:
        """Pin schema 2 and enforce the cross-record consistency above.

        :raises ValueError: when ``schema_version`` is not ``"2"``, the
            partition list disagrees with ``partition_count`` or repeats an
            identifier, a count or cap is out of range, the spool does not
            match the source's partitions or rows, or the execution or
            checkpoint records disagree with the pass count or the partition
            count.
        :raises TypeError: when ``source_kind`` is not a ``str``, a nested
            record has the wrong type, or one of the optional records is
            present with the wrong type.
        """
        if self.schema_version != SCALE_PROVENANCE_SCHEMA_VERSION:
            raise ValueError("unsupported scale provenance schema version")
        _require_token("source kind", self.source_kind)
        if type(self.partitions) is not tuple or any(
            type(item) is not ScalePartitionProvenance for item in self.partitions
        ):
            raise TypeError("partitions must be a tuple of partition provenance")
        _require_non_negative_integer("partition_count", self.partition_count)
        if self.partition_count != len(self.partitions):
            raise ValueError("partition_count must equal the number of partitions")
        if len({item.partition_id for item in self.partitions}) != len(self.partitions):
            raise ValueError("partition IDs must be unique")
        _require_non_negative_integer("row_count", self.row_count)
        _require_positive_integer("max_rows", self.max_rows)
        if self.state is not None and type(self.state) is not ScaleStateProvenance:
            raise TypeError("state provenance must be typed or None")
        if type(self.environment) is not ScaleEnvironmentProvenance:
            raise TypeError("environment provenance must be typed")
        if self.passes is not None and type(self.passes) is not ScalePassProvenance:
            raise TypeError("pass provenance must be typed or None")
        if self.spool is not None:
            if type(self.spool) is not ScaleSpoolProvenance:
                raise TypeError("spool provenance must be typed or None")
            spooled = tuple(item.ordinal for item in self.spool.partitions)
            if self.checkpoint is None:
                if spooled != tuple(item.ordinal for item in self.partitions):
                    raise ValueError("a spool holds exactly the partitions of the source")
                if self.spool.row_count != self.row_count:
                    raise ValueError("the spool must hold exactly the rows the fit read")
            elif len(set(spooled)) != len(spooled) or not set(spooled) <= {
                item.ordinal for item in self.partitions
            }:
                raise ValueError("a spool holds partitions of the source, each once")
        if self.execution is not None:
            if type(self.execution) is not ScaleExecutionProvenance:
                raise TypeError("execution provenance must be typed or None")
            expected = 1 if self.passes is None else self.passes.pass_count
            if len(self.execution.passes) != expected:
                raise ValueError("an execution record has one entry per data pass")
        if self.checkpoint is not None:
            if type(self.checkpoint) is not ScaleCheckpointProvenance:
                raise TypeError("checkpoint provenance must be typed or None")
            expected = 1 if self.passes is None else self.passes.pass_count
            if len(self.checkpoint.passes) != expected:
                raise ValueError("a checkpoint record has one entry per data pass")
            if any(item.partitions > self.partition_count for item in self.checkpoint.passes):
                raise ValueError("a pass cannot cover more partitions than the source has")


def scale_provenance_to_canonical_json_bytes(record: ScaleProvenance) -> bytes:
    """Encode a schema 2 scale record as deterministic compact UTF-8 JSON.

    The schema 2 wire form.  Always-present keys: ``environment``,
    ``max_rows``, ``partition_count``, ``partitions``, ``row_count``,
    ``schema_version``, ``source_kind`` and ``state`` (``null`` when the data
    were refused).  Optional keys -- ``passes``, ``spool``, ``checkpoint``,
    ``execution`` -- appear exactly when the corresponding record is present,
    so an absent feature leaves no trace in the bytes.  As in schema 1,
    canonical order comes from ``sort_keys=True``, separators are compact,
    ``ensure_ascii=False`` keeps non-ASCII identifiers as UTF-8 and
    ``allow_nan=False`` refuses non-finite floats; equal records always
    encode to equal bytes.

    :param record: the closed :class:`ScaleProvenance`; must be exactly that
        type, so a schema 1 :class:`ExecutionProvenance` or an open mapping
        can never be encoded here.
    :returns: the UTF-8 encoded canonical JSON.
    :raises TypeError: when ``record`` is not a :class:`ScaleProvenance`.

    Example::

        >>> import json
        >>> from veridist.engine.provenance import (
        ...     ScaleEnvironmentProvenance, ScalePartitionProvenance,
        ...     ScaleProvenance, ScaleStateProvenance,
        ...     scale_provenance_to_canonical_json_bytes,
        ... )
        >>> record = ScaleProvenance(
        ...     "2",
        ...     "parquet",
        ...     (
        ...         ScalePartitionProvenance(
        ...             "a.parquet#0", 0, 10, "sha256:" + "c" * 64, "metadata"
        ...         ),
        ...     ),
        ...     1,
        ...     10,
        ...     4096,
        ...     ScaleStateProvenance("scale.normal", 1, "a" * 64),
        ...     ScaleEnvironmentProvenance("2.5.4", "b" * 64),
        ... )
        >>> data = scale_provenance_to_canonical_json_bytes(record)
        >>> data.startswith(b'{"environment":{"digest_sha256":"')
        True
        >>> data == scale_provenance_to_canonical_json_bytes(record)
        True
        >>> json.loads(data)["source_kind"], json.loads(data)["state"]["state_tag"]
        ('parquet', 'scale.normal')
    """

    if type(record) is not ScaleProvenance:
        raise TypeError("record must be a ScaleProvenance")
    state: dict[str, object] | None = None
    if record.state is not None:
        state = {
            "digest_sha256": record.state.digest_sha256,
            "state_schema_version": record.state.state_schema_version,
            "state_tag": record.state.state_tag,
        }
    value: dict[str, object] = {
        "environment": {
            "digest_sha256": record.environment.digest_sha256,
            "numpy_version": record.environment.numpy_version,
        },
        "max_rows": record.max_rows,
        "partition_count": record.partition_count,
        "partitions": [
            {
                "fingerprint": item.fingerprint,
                "fingerprint_level": item.fingerprint_level,
                "ordinal": item.ordinal,
                "partition_id": item.partition_id,
                "rows": item.rows,
            }
            for item in record.partitions
        ],
        "row_count": record.row_count,
        "schema_version": record.schema_version,
        "source_kind": record.source_kind,
        "state": state,
    }
    if record.passes is not None:
        value["passes"] = {
            "maximum_passes": record.passes.maximum_passes,
            "minimum_passes": record.passes.minimum_passes,
            "pass_budget": record.passes.pass_budget,
            "pass_count": record.passes.pass_count,
            "records": [
                {
                    "log_high": item.log_high,
                    "log_low": item.log_low,
                    "points": item.points,
                    "role": item.role,
                }
                for item in record.passes.records
            ],
        }
    if record.spool is not None:
        value["spool"] = {
            "partitions": [
                {
                    "digest_sha256": item.digest_sha256,
                    "ordinal": item.ordinal,
                    "rows": item.rows,
                }
                for item in record.spool.partitions
            ],
            "row_count": record.spool.row_count,
        }
    if record.checkpoint is not None:
        value["checkpoint"] = {
            "added_partitions": record.checkpoint.added_partitions,
            "incremental": record.checkpoint.incremental,
            "job_digest_sha256": record.checkpoint.job_digest_sha256,
            "passes": [
                {
                    "partitions": item.partitions,
                    "pass_index": item.pass_index,
                    "read": item.read,
                    "replayed": item.replayed,
                    "reused": item.reused,
                }
                for item in record.checkpoint.passes
            ],
            "recomputed_partitions": record.checkpoint.recomputed_partitions,
            "removed_partitions": record.checkpoint.removed_partitions,
            "restarted": record.checkpoint.restarted,
            "resumed": record.checkpoint.resumed,
            "store_format_version": record.checkpoint.store_format_version,
            "store_kind": record.checkpoint.store_kind,
        }
    if record.execution is not None:
        value["execution"] = {
            "downgrade": record.execution.downgrade,
            "effective_workers": record.execution.effective_workers,
            "executor": record.execution.executor,
            "passes": [
                {
                    "downgrade": item.downgrade,
                    "executor": item.executor,
                    "retries": item.retries,
                    "tasks": item.tasks,
                    "workers": item.workers,
                }
                for item in record.execution.passes
            ],
            "requested_workers": record.execution.requested_workers,
            "retries": record.execution.retries,
        }
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "SCALE_PROVENANCE_SCHEMA_VERSION",
    "AdapterProvenance",
    "ApproximateComputation",
    "ApproximationProvenance",
    "CheckpointNotUsed",
    "CheckpointProvenance",
    "CheckpointStoreKind",
    "CheckpointUsed",
    "EstimatorProvenance",
    "ExactComputation",
    "ExecutionObservation",
    "ExecutionProvenance",
    "ExecutionReport",
    "PublicSourceId",
    "RngPolicy",
    "RngProvenance",
    "ScaleCheckpointPassProvenance",
    "ScaleCheckpointProvenance",
    "ScaleEnvironmentProvenance",
    "ScaleExecutionPassProvenance",
    "ScaleExecutionProvenance",
    "ScalePartitionProvenance",
    "ScalePassProvenance",
    "ScalePassRecord",
    "ScaleProvenance",
    "ScaleSpoolPartitionProvenance",
    "ScaleSpoolProvenance",
    "ScaleStateProvenance",
    "SourceDisclosure",
    "SourceHash",
    "SourceHashAlgorithm",
    "SourceMutationStatus",
    "SourceProvenance",
    "SourceRedaction",
    "SourceRedactionReason",
    "SpoolCleanupStatus",
    "SpoolNotUsed",
    "SpoolObservation",
    "SpoolProvenance",
    "SpoolRetention",
    "checkpoint_observation_from_resume",
    "failure_record_from_error",
    "scale_provenance_to_canonical_json_bytes",
    "snapshot_execution_observation",
    "to_canonical_json_bytes",
]