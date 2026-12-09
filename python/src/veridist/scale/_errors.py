"""Typed failures of the scale engine, public through :mod:`veridist.scale`.

Programmer errors (a wrong container, dtype or shape) are the built-in
``TypeError`` and ``ValueError``, as elsewhere in the package. Failures that
depend on the data or on a stored state are a :class:`ScaleStateError` with a
closed code. Failures of a data source (a missing column, an unsupported type, a
null, a missing optional dependency, a spool that is required, full, changed or
unusable) are a :class:`ScaleSourceError` with its own closed code. Neither the message
nor the attributes ever carry a data value or a path. Both classes pickle, so a failure
raised in a worker process reaches the parent as the same typed error.
"""

from __future__ import annotations

from enum import StrEnum

from veridist.engine.errors import VeridistError


class ScaleStateErrorCode(StrEnum):
    """Closed, locale-neutral failure codes of the data-dependent and stored-state failures.

    Each member names the exact condition that produced it:

    ``NON_FINITE_VALUE``
        a value being folded is NaN or either infinity (the state input gate of
        :mod:`veridist.scale._kernels`).
    ``VALUE_OUT_OF_SUPPORT``
        a value outside the support of the family being folded: below zero for
        the exponential family, not strictly positive for the gamma and lognormal
        families. The fits of ``gamma``, ``lognormal`` and ``weibull_min`` report
        the family failure ``INVALID_SUPPORT`` instead of propagating this code.
    ``STATUS_VALUE_INVALID``
        a status value of a censored batch outside ``{0, 1}`` (0 = independent
        right censoring, 1 = exact event); left censoring (2), interval censoring
        (3) and every other value are refused at scale until their fits exist.
    ``OBSERVATION_LIMIT_EXCEEDED``
        an exact state update or merge whose observation count would pass
        ``2**64 - 1``; the count is capped, never wrapped around.
    ``TOTAL_NOT_REPRESENTABLE``
        an exact total that rounds beyond the finite binary64 range.
    ``INCOMPATIBLE_STATE``
        a merge of two states of different tags or schema versions (for a
        goodness-of-fit state, of different bin exponents).
    ``STATE_BYTES_INVALID``
        stored state bytes that are not a sound frame of
        :mod:`veridist.scale._codec`: bad magic, truncation, checksum mismatch,
        malformed integer encoding or trailing bytes.
    ``STATE_TAG_MISMATCH``
        the frame carries another tag than the one the state was asked for.
    ``STATE_VERSION_UNSUPPORTED``
        the frame carries another schema version than the one expected; an
        unknown version is refused, never migrated.
    """

    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    VALUE_OUT_OF_SUPPORT = "VALUE_OUT_OF_SUPPORT"
    STATUS_VALUE_INVALID = "STATUS_VALUE_INVALID"
    OBSERVATION_LIMIT_EXCEEDED = "OBSERVATION_LIMIT_EXCEEDED"
    TOTAL_NOT_REPRESENTABLE = "TOTAL_NOT_REPRESENTABLE"
    INCOMPATIBLE_STATE = "INCOMPATIBLE_STATE"
    STATE_BYTES_INVALID = "STATE_BYTES_INVALID"
    STATE_TAG_MISMATCH = "STATE_TAG_MISMATCH"
    STATE_VERSION_UNSUPPORTED = "STATE_VERSION_UNSUPPORTED"


class ScaleStateError(VeridistError, ValueError):
    """A data-dependent or stored-state failure identified only by its code.

    The message is the code alone: neither the message nor an attribute ever
    carries a data value. The error pickles, so a failure raised in a worker
    process reaches the parent as the same typed error.

    Example::

        >>> import pickle
        >>> from veridist.scale._errors import ScaleStateError, ScaleStateErrorCode
        >>> error = ScaleStateError(ScaleStateErrorCode.NON_FINITE_VALUE)
        >>> str(error)
        'NON_FINITE_VALUE'
        >>> error.code is ScaleStateErrorCode.NON_FINITE_VALUE
        True
        >>> pickle.loads(pickle.dumps(error)).code is error.code
        True
    """

    def __init__(self, code: ScaleStateErrorCode | str) -> None:
        """A failure identified by ``code``; the message is the code alone.

        :param code: the :class:`ScaleStateErrorCode`, or its string value.
        :raises ValueError: when ``code`` is not one of the closed codes (the
            enum refuses an unknown string).
        """
        resolved = ScaleStateErrorCode(code)
        super().__init__(resolved.value)
        self.code = resolved

    def __reduce__(self) -> tuple[type[ScaleStateError], tuple[ScaleStateErrorCode]]:
        """Rebuild from the code alone, so the error survives a worker boundary."""
        return (type(self), (self.code,))


class ScaleSourceErrorCode(StrEnum):
    """Closed, locale-neutral failure codes of the data-source layer.

    Each member names the exact condition that produced it:

    ``OPTIONAL_DEPENDENCY_MISSING``
        the first use of an optional dependency (``pyarrow``, ``polars`` or
        ``duckdb``) and it is absent; the hint names the extra that provides it.
    ``COLUMN_NOT_FOUND``
        the projected column is absent from the schema, or not unique in it.
    ``UNSUPPORTED_DTYPE``
        an Arrow array type that is not a float or an integer type, or a float
        other than float32 and float64 (a DuckDB ``DECIMAL``, ``HUGEINT``,
        ``VARCHAR`` or ``BOOLEAN`` column arrives as one).
    ``LOSSY_CAST``
        widening an integer array to float64 would round: a value whose
        magnitude is beyond ``2**53``.
    ``NULL_VALUE``
        a null in the projected column.
    ``NAN_VALUE``
        a NaN in the projected column.
    ``NON_FINITE_VALUE``
        an infinity in the projected column.
    ``CENSORED_FIT_UNAVAILABLE``
        a source that carries a status column was given to a family without a
        censored fit; the exponential family is the only one that fits
        right-censored data at scale so far. The refusal comes before any read.
    ``SOURCE_NOT_FOUND``
        a Parquet path that is neither a file nor a directory, a list of paths
        that holds no Parquet file, or an empty list of paths.
    ``SOURCE_UNREADABLE``
        an operating-system or Arrow failure while reading: a missing file, a
        malformed input, a failing expression, a content-hash read that returns
        a short block, a Polars plan failure, a DuckDB error.
    ``SOURCE_CONSUMED``
        a second read of a source that can be read once only (an Arrow reader or
        stream object); an exhausted stream would otherwise look like an empty one.
    ``PARTITION_CHANGED``
        a partition's fingerprint or row count differs from the descriptor at
        read time, or a committed state was computed from different bytes than
        the partition now has.
    ``SPOOL_REQUIRED``
        a multi-pass computation over a source that can be read once only, with
        no spool requested; the hint names the spool remedy.
    ``SPOOL_LIMIT_EXCEEDED``
        a spool write that would pass the directory's byte budget.
    ``SPOOL_CHANGED``
        a spool file whose verified pieces differ from what was written: a
        missing, truncated or altered file included.
    ``SPOOL_UNAVAILABLE``
        a spool directory that cannot be created, written or deleted when
        nothing else is in flight.
    """

    OPTIONAL_DEPENDENCY_MISSING = "OPTIONAL_DEPENDENCY_MISSING"
    COLUMN_NOT_FOUND = "COLUMN_NOT_FOUND"
    UNSUPPORTED_DTYPE = "UNSUPPORTED_DTYPE"
    LOSSY_CAST = "LOSSY_CAST"
    NULL_VALUE = "NULL_VALUE"
    NAN_VALUE = "NAN_VALUE"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    CENSORED_FIT_UNAVAILABLE = "CENSORED_FIT_UNAVAILABLE"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"
    SOURCE_UNREADABLE = "SOURCE_UNREADABLE"
    SOURCE_CONSUMED = "SOURCE_CONSUMED"
    PARTITION_CHANGED = "PARTITION_CHANGED"
    SPOOL_REQUIRED = "SPOOL_REQUIRED"
    SPOOL_LIMIT_EXCEEDED = "SPOOL_LIMIT_EXCEEDED"
    SPOOL_CHANGED = "SPOOL_CHANGED"
    SPOOL_UNAVAILABLE = "SPOOL_UNAVAILABLE"


class ScaleSourceError(VeridistError, ValueError):
    """A data-source failure identified by its code and, at most, a fixed hint.

    The hint is a constant sentence that tells the caller what to do (for a
    missing optional dependency, which extra to install; for a source that can be
    read once, that a spool must be requested). It never contains a path, a column
    name or a data value. The error pickles, so it crosses a worker boundary
    unchanged.

    Example::

        >>> from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode
        >>> error = ScaleSourceError(
        ...     ScaleSourceErrorCode.OPTIONAL_DEPENDENCY_MISSING,
        ...     'install the optional "arrow" extra',
        ... )
        >>> str(error)
        'OPTIONAL_DEPENDENCY_MISSING: install the optional "arrow" extra'
        >>> error.hint == 'install the optional "arrow" extra'
        True
    """

    def __init__(self, code: ScaleSourceErrorCode | str, hint: str | None = None) -> None:
        """A failure identified by ``code`` and, at most, a fixed ``hint``.

        :param code: the :class:`ScaleSourceErrorCode`, or its string value.
        :param hint: the constant sentence that tells the caller what to do, or
            ``None``; the message is then the code alone.
        :raises ValueError: when ``code`` is not one of the closed codes.
        """
        resolved = ScaleSourceErrorCode(code)
        super().__init__(resolved.value if hint is None else f"{resolved.value}: {hint}")
        self.code = resolved
        self.hint = hint

    def __reduce__(
        self,
    ) -> tuple[type[ScaleSourceError], tuple[ScaleSourceErrorCode, str | None]]:
        """Rebuild from the code and the hint, so the error survives a worker boundary."""
        return (type(self), (self.code, self.hint))


class ScaleCheckpointErrorCode(StrEnum):
    """Closed, locale-neutral failure codes of partition-level checkpoints.

    A failure of a partition whose fingerprint changed is the ``PARTITION_CHANGED`` of
    :class:`ScaleSourceErrorCode`; the codes here are those of the store, of the identity
    of a job and of the partitions it covers. Each member names the exact condition
    that produced it:

    ``SOURCE_REVISION_UNAVAILABLE``
        a partition of the source has no fingerprint (an Arrow stream, a Polars
        plan, a DuckDB relation): it cannot be recognised again, so nothing can be
        checkpointed over it.
    ``INCREMENTAL_UNSUPPORTED``
        an incremental request on a multi-pass family: a new partition changes the
        sums of every pass.
    ``JOB_EXISTS``
        ``resume=False`` over a store that already holds a job; an existing job is
        never overwritten.
    ``JOB_MISMATCH``
        the job of the resume differs from the stored one; ``components`` names the
        components that differ.
    ``PARTITION_MISSING``
        a partition of the stored manifest is gone from the source and
        ``allow_removed`` is not set.
    ``PARTITION_ADDED``
        the source holds a partition the job was started without and
        ``incremental`` is not set.
    ``PARTITION_STATE_CONFLICT``
        a commit of a partition state or of a pass under a key whose stored bytes
        differ; nothing is changed.
    ``LEDGER_MISMATCH``
        the ledger holds a pass whose parameters differ from the ones the planner
        derives for it.
    ``STORE_FORMAT_UNSUPPORTED``
        a database that is not the checkpoint format of
        :mod:`veridist.scale._partition_store`, or of another version of it.
    ``STORE_DECODE_FAILED``
        a stored row that is not a sound record: a field of the wrong type, a pair
        without its separator.
    ``STORE_DIGEST_MISMATCH``
        a stored digest that does not match the record it belongs to; the value is
        never used.
    ``STORE_STORAGE_FAILED``
        an SQLite failure that is not one of the codes below, or a database that
        does not exist when it must; the symbolic name is in ``detail`` (for
        example ``SQLITE_BUSY``).
    ``STORE_COMMIT_UNCERTAIN``
        the acknowledgement of a commit was lost and the store cannot confirm
        whether the transaction was applied; the outcome of the run is unknown.
    """

    SOURCE_REVISION_UNAVAILABLE = "SOURCE_REVISION_UNAVAILABLE"
    INCREMENTAL_UNSUPPORTED = "INCREMENTAL_UNSUPPORTED"
    JOB_EXISTS = "JOB_EXISTS"
    JOB_MISMATCH = "JOB_MISMATCH"
    PARTITION_MISSING = "PARTITION_MISSING"
    PARTITION_ADDED = "PARTITION_ADDED"
    PARTITION_STATE_CONFLICT = "PARTITION_STATE_CONFLICT"
    LEDGER_MISMATCH = "LEDGER_MISMATCH"
    STORE_FORMAT_UNSUPPORTED = "STORE_FORMAT_UNSUPPORTED"
    STORE_DECODE_FAILED = "STORE_DECODE_FAILED"
    STORE_DIGEST_MISMATCH = "STORE_DIGEST_MISMATCH"
    STORE_STORAGE_FAILED = "STORE_STORAGE_FAILED"
    STORE_COMMIT_UNCERTAIN = "STORE_COMMIT_UNCERTAIN"


class ScaleCheckpointError(VeridistError, ValueError):
    """A checkpoint failure identified by its code and, at most, names of components.

    ``components`` names the parts of the identity of a job that differ from the stored
    one (``JOB_MISMATCH``) and is empty otherwise; ``detail`` is the symbolic name of a
    storage error (for example ``SQLITE_BUSY``) when the store has one. Neither the
    message nor an attribute ever carries a path, a partition identifier, a fingerprint,
    a state or a value, and the error pickles.

    Example::

        >>> from veridist.scale._errors import ScaleCheckpointError, ScaleCheckpointErrorCode
        >>> error = ScaleCheckpointError(
        ...     ScaleCheckpointErrorCode.JOB_MISMATCH, ("family", "max_rows")
        ... )
        >>> str(error)
        'JOB_MISMATCH (family, max_rows)'
        >>> error.components
        ('family', 'max_rows')
        >>> error.detail is None
        True
    """

    def __init__(
        self,
        code: ScaleCheckpointErrorCode | str,
        components: tuple[str, ...] = (),
        detail: str | None = None,
    ) -> None:
        """A failure identified by ``code``, with optional ``components`` and ``detail``.

        :param code: the :class:`ScaleCheckpointErrorCode`, or its string value.
        :param components: the names of the job components that differ (only for
            ``JOB_MISMATCH``); empty otherwise.
        :param detail: the symbolic name of a storage error when the store has one.
        :raises ValueError: when ``code`` is not one of the closed codes.
        """
        resolved = ScaleCheckpointErrorCode(code)
        text = resolved.value
        if components:
            text += f" ({', '.join(components)})"
        if detail is not None:
            text += f" [{detail}]"
        super().__init__(text)
        self.code = resolved
        self.components = components
        self.detail = detail

    def __reduce__(
        self,
    ) -> tuple[
        type[ScaleCheckpointError],
        tuple[ScaleCheckpointErrorCode, tuple[str, ...], str | None],
    ]:
        """Rebuild from the code, the components and the detail; the error pickles."""
        return (type(self), (self.code, self.components, self.detail))


class ScaleInferenceErrorCode(StrEnum):
    """Closed, locale-neutral failure codes of inference from a scale fit.

    Each member names the exact condition that produced it:

    ``FIT_NOT_PROFILABLE``
        the fit is not a successful fit of a multi-pass family that kept its
        information: a failure, another family, or a result that was not made by
        the scale fit.
    ``PROFILE_NOT_CONVERGED``
        the likelihood could not be represented to the accuracy the interval needs
        within the plan.
    ``PROFILE_UNBOUNDED``
        the likelihood region reaches the edge of the search domain of the fit, so
        the interval has no finite end there.
    ``PROFILE_NOT_COMPUTABLE``
        the profile likelihood could not be evaluated (a non-finite sum).
    ``GOF_FIT_NOT_AVAILABLE``
        the fit is a failure, so there is no fitted distribution to compare the
        data with.
    ``GOF_NOT_REPRESENTABLE``
        the fitted distribution function is not a probability at some observation.
    ``GOF_RESOLUTION_UNSUPPORTED``
        the declared evaluation error of the fitted distribution function is too
        large for that many bins (the strips around the bin edges would overlap).
    """

    FIT_NOT_PROFILABLE = "FIT_NOT_PROFILABLE"
    PROFILE_NOT_CONVERGED = "PROFILE_NOT_CONVERGED"
    PROFILE_UNBOUNDED = "PROFILE_UNBOUNDED"
    PROFILE_NOT_COMPUTABLE = "PROFILE_NOT_COMPUTABLE"
    GOF_FIT_NOT_AVAILABLE = "GOF_FIT_NOT_AVAILABLE"
    GOF_NOT_REPRESENTABLE = "GOF_NOT_REPRESENTABLE"
    GOF_RESOLUTION_UNSUPPORTED = "GOF_RESOLUTION_UNSUPPORTED"


class ScaleInferenceError(VeridistError, ValueError):
    """An inference failure identified only by its code; it never carries a data value.

    The message is the code alone. The error pickles, so it crosses a worker
    boundary unchanged.

    Example::

        >>> from veridist.scale._errors import ScaleInferenceError, ScaleInferenceErrorCode
        >>> error = ScaleInferenceError(ScaleInferenceErrorCode.PROFILE_UNBOUNDED)
        >>> str(error)
        'PROFILE_UNBOUNDED'
        >>> error.code is ScaleInferenceErrorCode.PROFILE_UNBOUNDED
        True
    """

    def __init__(self, code: ScaleInferenceErrorCode | str) -> None:
        """A failure identified by ``code``; the message is the code alone.

        :param code: the :class:`ScaleInferenceErrorCode`, or its string value.
        :raises ValueError: when ``code`` is not one of the closed codes.
        """
        resolved = ScaleInferenceErrorCode(code)
        super().__init__(resolved.value)
        self.code = resolved

    def __reduce__(self) -> tuple[type[ScaleInferenceError], tuple[ScaleInferenceErrorCode]]:
        """Rebuild from the code alone, so the error survives a worker boundary."""
        return (type(self), (self.code,))
