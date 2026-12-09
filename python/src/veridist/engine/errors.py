"""Typed, localization-independent failures for engine contracts.

Every runtime contract violation this package raises for a data condition is
a :class:`VeridistError` subclass carrying a stable :class:`FailureCode` (or
:class:`CapabilityCode` for a declared-but-unsupported capability) and, where
useful, a frozen diagnostic context. The taxonomy is localization-independent:
codes are stable strings that survive serialization, logs and locale changes
unchanged; context is frozen at construction and screened for sensitive key
names; and exception text replaces anything that is not a code-shaped token.
Programmer errors (``TypeError``/``ValueError``) are deliberately left as
built-ins and are never wrapped.

Example::

    >>> from veridist.engine.errors import EngineContractError, FailureCode
    >>> try:
    ...     raise EngineContractError(FailureCode.CANCELLED)
    ... except EngineContractError as exc:
    ...     print(exc.code.value, str(exc))
    CANCELLED CANCELLED
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum, StrEnum
from math import isfinite
from types import MappingProxyType
from typing import cast


class FailureCode(StrEnum):
    """Stable machine-readable failure codes exposed by the execution engine.

    Every member name and value is the identical stable string, so a code
    survives serialization, logs and locale unchanged. The taxonomy below
    states the exact trigger each code has; codes marked *(adapter)* or
    *(scale)* are raised by those layers but share this classification.

    Delivery and buffering (:mod:`veridist.engine.delivery`):

    ``SOURCE_MISMATCH``
        a delivered chunk names a source other than the validator's.
    ``DUPLICATE_CHUNK``
        a chunk's sequence number is older than the next expected one.
    ``OUT_OF_ORDER_CHUNK``
        a chunk's sequence number is ahead of the next expected one, or its
        row range overlaps or precedes the accepted prefix.
    ``MISSING_CHUNK``
        a chunk starts beyond the next expected row offset (a gap), or the
        terminal extent/chunk count is not fully covered at ``finish``.
    ``INVALID_RETAINED_BYTES``
        a chunk queued into a bounded buffer reports ``byte_size <= 0``.
    ``CHUNK_TOO_LARGE``
        a chunk's ``byte_size`` exceeds the buffer's per-chunk bound; the CSV
        adapter also raises it for an oversized source chunk.
    ``BUFFER_TIMEOUT``
        a bounded-buffer ``put``/``get`` wait deadline elapsed before
        capacity or an item became available.
    ``CANCELLED``
        a buffer operation was attempted after ``BoundedChunkBuffer.cancel``.

    Checkpoint store (:mod:`veridist.engine.checkpoint`):

    ``CHECKPOINT_NOT_FOUND``
        a read found no database file, or no singleton row in an existing one.
    ``CHECKPOINT_ALREADY_EXISTS``
        ``SQLiteCheckpointStore.create`` claimed a file or row that already
        exists; the existing store is never opened, written or removed.
    ``CHECKPOINT_STORAGE_FAILED``
        an ``OSError`` or sqlite failure on checkpoint I/O (connect, create,
        read, compare-and-swap).
    ``CHECKPOINT_CONFLICT``
        a compare-and-swap generation mismatch: stale expected generation,
        candidate generation not adjacent to the expected one, or a
        reconciliation whose observed generation moved past the base.
    ``CHECKPOINT_CHECKSUM_MISMATCH``
        a derived or stored checksum differs from the canonical record (CAS
        encode, store decode, in-memory CAS, retry/resume load validation).
    ``CHECKPOINT_DECODE_FAILED``
        a stored payload cannot be decoded into a valid record: bad JSON,
        missing keys, wrong column types, or a header/payload mismatch.
    ``CHECKPOINT_FORMAT_UNSUPPORTED``
        a record's ``format_version`` differs from the supported checkpoint
        format version (store decode, resume validation).
    ``CHECKPOINT_REQUIRED``
        a multi-pass ``CHECKPOINT_REPLAYABLE`` source has no checkpoint
        metadata (planner), or an ``IterableDataSource`` was declared for
        ``CHECKPOINT_REPLAYABLE`` (streaming).
    ``CHECKPOINT_SOURCE_ID_MISMATCH``
        a checkpoint candidate's ``source_id`` differs from the source's
        (planner preflight).
    ``CHECKPOINT_SCHEMA_MISMATCH``
        a checkpoint candidate's ``schema_version`` differs from the source's
        declared ``checkpoint_schema_version`` (planner preflight).
    ``SPOOL_REQUIRED``
        a multi-pass ``SINGLE_PASS`` source has no enabled spool policy
        (planner preflight).

    Retry, reducer and sink (:mod:`veridist.engine.retry`):

    ``PAYLOAD_CHECKSUM_MISMATCH``
        the declared ``payload_sha256`` differs from ``sha256(payload)``.
    ``OPERATION_DIGEST_CONFLICT``
        a retry reuses an ``operation_token`` with a different
        ``operation_digest``.
    ``RANGE_MISMATCH``
        an update range does not begin at the checkpoint cursor, or the
        cursor and committed ranges disagree (retry, resume, checkpointed
        execution).
    ``REDUCER_FAILURE``
        a non-typed exception escaped reducer ``decode_state``/``reduce``/
        ``encode_state``; a typed ``VeridistError`` keeps its own type and
        code and is never relabelled.
    ``REDUCER_MISMATCH``
        a reducer's ``reducer_id`` differs from the checkpoint's.
    ``ACCUMULATOR_SCHEMA_MISMATCH``
        a reducer's ``accumulator_schema`` differs from the checkpoint's or
        the expectation's.
    ``RETRY_EXHAUSTED``
        checkpoint compare-and-swap reconciliation attempts exhausted.
    ``RETRY_NOT_ADMISSIBLE``
        a reducer or sink does not implement the admission protocol
        (``PureReducer`` / ``IdempotentSink``).
    ``SINK_FAILURE``
        a sink raised a non-typed exception, or returned a result outside
        ``{APPLIED, ALREADY_APPLIED}``.

    Resume validation (:mod:`veridist.engine.resume`):

    ``SOURCE_ID_MISMATCH``
        a loaded checkpoint's ``source_id`` differs from the expected one.
    ``SOURCE_SCHEMA_MISMATCH``
        a loaded checkpoint's ``source_schema`` differs from the expected one.
    ``SOURCE_REVISION_MISMATCH``
        a loaded checkpoint's ``source_revision`` differs from the current
        revision (also raised by retry load validation).
    ``SOURCE_REVISION_UNAVAILABLE``
        resume requires a source revision but none was supplied; the CSV
        adapter also raises it when no stable revision can be derived.
    ``PLAN_MISMATCH``
        a loaded checkpoint's ``plan_digest`` differs from the expected one.

    Source adapters (:mod:`veridist.adapters`):

    ``SOURCE_OPEN_FAILED``
        *(adapter)* the source could not be opened.
    ``SOURCE_DECODE_FAILED``
        *(adapter)* source payload could not be decoded.
    ``SOURCE_SCHEMA_INVALID``
        *(adapter)* the source schema failed validation.
    ``SOURCE_ROW_INVALID``
        *(adapter)* a source row failed validation.

    Pass budgets and outcomes:

    ``PASS_BUDGET_EXCEEDED``
        more source passes were acquired than the declared budget
        (``PassEnforcer``), or a single-pass ``IterableDataSource`` was
        acquired a second time.
    ``PASS_BUDGET_INSUFFICIENT``
        *(scale)* the declared ``pass_budget`` is below the planner's
        minimum.
    ``MISSING_RANGE_UNKNOWN``
        the label :class:`~veridist.engine.outcome.UnknownMissingRanges`
        carries: the failure prevented learning the source's final extent, so
        the missing ranges are exactly unknown.
    """

    ACCUMULATOR_SCHEMA_MISMATCH = "ACCUMULATOR_SCHEMA_MISMATCH"
    BUFFER_TIMEOUT = "BUFFER_TIMEOUT"
    CANCELLED = "CANCELLED"
    CHECKPOINT_CHECKSUM_MISMATCH = "CHECKPOINT_CHECKSUM_MISMATCH"
    CHECKPOINT_CONFLICT = "CHECKPOINT_CONFLICT"
    CHECKPOINT_DECODE_FAILED = "CHECKPOINT_DECODE_FAILED"
    CHECKPOINT_FORMAT_UNSUPPORTED = "CHECKPOINT_FORMAT_UNSUPPORTED"
    CHECKPOINT_ALREADY_EXISTS = "CHECKPOINT_ALREADY_EXISTS"
    CHECKPOINT_NOT_FOUND = "CHECKPOINT_NOT_FOUND"
    CHECKPOINT_REQUIRED = "CHECKPOINT_REQUIRED"
    CHECKPOINT_SCHEMA_MISMATCH = "CHECKPOINT_SCHEMA_MISMATCH"
    CHECKPOINT_SOURCE_ID_MISMATCH = "CHECKPOINT_SOURCE_ID_MISMATCH"
    CHECKPOINT_STORAGE_FAILED = "CHECKPOINT_STORAGE_FAILED"
    CHUNK_TOO_LARGE = "CHUNK_TOO_LARGE"
    DUPLICATE_CHUNK = "DUPLICATE_CHUNK"
    INVALID_RETAINED_BYTES = "INVALID_RETAINED_BYTES"
    MISSING_CHUNK = "MISSING_CHUNK"
    MISSING_RANGE_UNKNOWN = "MISSING_RANGE_UNKNOWN"
    OPERATION_DIGEST_CONFLICT = "OPERATION_DIGEST_CONFLICT"
    OUT_OF_ORDER_CHUNK = "OUT_OF_ORDER_CHUNK"
    PASS_BUDGET_EXCEEDED = "PASS_BUDGET_EXCEEDED"
    PASS_BUDGET_INSUFFICIENT = "PASS_BUDGET_INSUFFICIENT"
    PAYLOAD_CHECKSUM_MISMATCH = "PAYLOAD_CHECKSUM_MISMATCH"
    PLAN_MISMATCH = "PLAN_MISMATCH"
    RANGE_MISMATCH = "RANGE_MISMATCH"
    REDUCER_FAILURE = "REDUCER_FAILURE"
    REDUCER_MISMATCH = "REDUCER_MISMATCH"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"
    RETRY_NOT_ADMISSIBLE = "RETRY_NOT_ADMISSIBLE"
    SINK_FAILURE = "SINK_FAILURE"
    SOURCE_DECODE_FAILED = "SOURCE_DECODE_FAILED"
    SOURCE_ID_MISMATCH = "SOURCE_ID_MISMATCH"
    SOURCE_MISMATCH = "SOURCE_MISMATCH"
    SOURCE_OPEN_FAILED = "SOURCE_OPEN_FAILED"
    SOURCE_ROW_INVALID = "SOURCE_ROW_INVALID"
    SOURCE_REVISION_MISMATCH = "SOURCE_REVISION_MISMATCH"
    SOURCE_REVISION_UNAVAILABLE = "SOURCE_REVISION_UNAVAILABLE"
    SOURCE_SCHEMA_INVALID = "SOURCE_SCHEMA_INVALID"
    SOURCE_SCHEMA_MISMATCH = "SOURCE_SCHEMA_MISMATCH"
    SPOOL_REQUIRED = "SPOOL_REQUIRED"


_SENSITIVE_CONTEXT_KEY_PARTS = frozenset(
    {
        "checksum",
        "credential",
        "digest",
        "dsn",
        "exception",
        "message",
        "password",
        "path",
        "payload",
        "query",
        "revision",
        "token",
        "traceback",
        "uri",
    }
)


# Strings are shown in exception text only when they look like a code-defined
# token (a stage, operation or library error name). Anything else - a path, a
# URI, free text - is replaced, because values are not otherwise screened.
_DISPLAYABLE_TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}")
_REDACTED_TEXT = "<redacted>"


def _display_context_value(value: object) -> str:
    """Render one frozen context value for exception text without leaking data.

    ``None``, ``bool``, ``int`` and finite ``float`` render as ``str(value)``;
    a string renders only when it fully matches the code-shaped token pattern
    :data:`_DISPLAYABLE_TEXT`, otherwise it becomes ``<redacted>``; tuples and
    mappings recurse; every other shape (including non-finite floats, which
    cannot reach here because freezing rejects them) renders as ``<redacted>``.

    :param value: one already-frozen context value.
    :returns: the display text for that value, screened as described above.
    """

    if value is None or type(value) in {bool, int, float}:
        return str(value)
    if type(value) is str:
        return value if _DISPLAYABLE_TEXT.fullmatch(value) else _REDACTED_TEXT
    if type(value) is tuple:
        return "(" + ", ".join(_display_context_value(item) for item in value) + ")"
    if isinstance(value, Mapping):
        return "{" + _display_pairs(value) + "}"
    return _REDACTED_TEXT


def _display_pairs(context: Mapping[str, object]) -> str:
    """Render a frozen context as sorted ``key=value`` pairs for display.

    :param context: the frozen context mapping of one error.
    :returns: the pairs joined with ``,`` in key-sorted order, so the text is
        deterministic regardless of insertion order.
    """

    return ", ".join(
        f"{key}={_display_context_value(context[key])}" for key in sorted(context)
    )


def _freeze_context_value(value: object) -> object:
    """Recursively freeze a context value, rejecting unsafe shapes and keys.

    This is a **key-name allowlist**, not data redaction: a mapping key is
    rejected only when one of its ``_``-separated parts matches
    :data:`_SENSITIVE_CONTEXT_KEY_PARTS` exactly (so ``file_path`` is
    rejected but ``filepath``, having one undivided part, is not). Values are
    never inspected, so a caller that stores a sensitive value under an
    unlisted key (or an unsplit key) is not protected by this function; the
    callers in this package are expected to use only narrow, reviewed key
    names (see ``tests/contract/test_context_key_redaction.py``).

    Enum members collapse to their underlying value; non-finite floats are
    rejected because they are not JSON-representable; only ``None``, ``bool``,
    ``int``, finite ``float``, ``str``, tuple and mapping shapes survive, and
    mappings become read-only :class:`~types.MappingProxyType` instances.

    :param value: the raw context value to freeze.
    :returns: the frozen, read-only equivalent.
    :raises TypeError: when a float is not finite, a mapping key is not a
        string, a mapping key intersects the sensitive-key set, or the value
        has an unsafe type.
    """

    if isinstance(value, Enum):
        return _freeze_context_value(value.value)
    if type(value) is float:
        if not isfinite(value):
            raise TypeError("failure context floats must be finite")
        return value
    if type(value) in {str, int, bool, type(None)}:
        return value
    if type(value) is tuple:
        return tuple(_freeze_context_value(item) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("failure context mapping keys must be strings")
            key_parts = frozenset(key.casefold().split("_"))
            if key_parts & _SENSITIVE_CONTEXT_KEY_PARTS:
                raise TypeError("failure context contains a sensitive key")
            frozen[key] = _freeze_context_value(item)
        return MappingProxyType(frozen)
    raise TypeError("failure context contains an unsafe value type")


class VeridistError(Exception):
    """Common base of every exception class that veridist defines.

    Catch this to handle any typed veridist failure without enumerating the
    individual classes. Built-in exceptions raised for programmer errors
    (``TypeError``, ``ValueError``) are deliberately not wrapped.

    Example::

        >>> from veridist.engine.errors import VeridistError
        >>> from veridist.engine.pass_budget import PassBudgetError
        >>> issubclass(PassBudgetError, VeridistError)
        True
    """


class EngineContractError(VeridistError):
    """A typed engine failure with immutable diagnostic context.

    Carries a :class:`FailureCode` and an optional context mapping. The
    context is frozen at construction: values are recursively restricted to
    ``None``/``bool``/``int``/finite ``float``/``str``/tuple/mapping shapes,
    enum members collapse to their values, and mappings become read-only
    :class:`~types.MappingProxyType` instances. A mapping key whose
    ``_``-separated parts intersect the sensitive-key set (``path``, ``token``,
    ``checksum``, ...) is rejected with ``TypeError``; values are never
    screened, so callers must use only reviewed key names.

    :param code: the stable failure code; must be a :class:`FailureCode`.
    :param context: optional diagnostic mapping; frozen as described above.
    :raises TypeError: when ``code`` is not a ``FailureCode``, when
        ``context`` is not a mapping, when a context key is sensitive, or
        when a context value has an unsafe type (including non-finite floats).

    Example::

        >>> from veridist.engine.errors import EngineContractError, FailureCode
        >>> error = EngineContractError(
        ...     FailureCode.BUFFER_TIMEOUT, {"operation": "put"}
        ... )
        >>> str(error)
        'BUFFER_TIMEOUT (operation=put)'
        >>> error.context["operation"]
        'put'
    """

    def __init__(self, code: FailureCode, context: Mapping[str, object] | None = None) -> None:
        """Store the failure code and the frozen, key-screened diagnostic context.

        :param code: the stable failure code.
        :param context: optional diagnostic mapping, frozen as described on
            the class docstring.
        :raises TypeError: on a non-``FailureCode`` code, a non-mapping
            context, a sensitive key, or an unsafe value type.
        """

        if not isinstance(code, FailureCode):
            raise TypeError("code must be a FailureCode")
        if context is not None and not isinstance(context, Mapping):
            raise TypeError("failure context must be a mapping")
        super().__init__(code.value)
        self.code = code
        self.context = cast(Mapping[str, object], _freeze_context_value(context or {}))

    def __str__(self) -> str:
        """Render the code alone, or the code with a ``key=value`` context list.

        Context strings that do not look like a code-defined token (a stage,
        operation or library error name) are replaced by ``<redacted>``;
        values are never inspected beyond that shape screen.
        """

        if not self.context:
            return self.code.value
        return f"{self.code.value} ({_display_pairs(self.context)})"

    def __repr__(self) -> str:
        """Render a deterministic constructor-shaped representation.

        Uses the same screened display as :meth:`__str__` for context values,
        so a repr can be logged or shown without leaking data.
        """

        if not self.context:
            return f"{type(self).__name__}(code={self.code.value})"
        pairs = _display_pairs(self.context)
        return f"{type(self).__name__}(code={self.code.value}, context={{{pairs}}})"


class CapabilityCode(StrEnum):
    """Stable capability cells deliberately not admitted by the current API.

    Each member names a statistical capability the API has considered and
    declared out of scope rather than silently unsupported; the member value
    is the stable string exposed to callers.
    """

    ANALYTIC_WEIGHTS_UNSUPPORTED = "ANALYTIC_WEIGHTS_UNSUPPORTED"
    DATA_KIND_FIT_UNAVAILABLE = "DATA_KIND_FIT_UNAVAILABLE"
    INTERVAL_CENSORING_UNSUPPORTED = "INTERVAL_CENSORING_UNSUPPORTED"
    LEFT_CENSORING_UNSUPPORTED = "LEFT_CENSORING_UNSUPPORTED"
    TRUNCATION_UNSUPPORTED = "TRUNCATION_UNSUPPORTED"


class CapabilityError(VeridistError):
    """Typed request for a declared but unsupported statistical capability.

    ``str(error)`` is the stable ``code`` alone, or the code followed by a colon and the
    explanation when one was given; ``message`` is that explanation (``None`` without one).
    The code always comes first and is the stable part, and neither ever contains a data value.

    :param code: the stable capability cell; must be a :class:`CapabilityCode`.
    :param message: optional human-readable explanation; must be a ``str`` or
        ``None`` and never contains a data value.
    :raises TypeError: when ``code`` is not exactly a ``CapabilityCode`` or
        ``message`` is neither a ``str`` nor ``None``.

    Example::

        >>> from veridist.engine.errors import CapabilityCode, CapabilityError
        >>> error = CapabilityError(
        ...     CapabilityCode.LEFT_CENSORING_UNSUPPORTED, "not yet admitted"
        ... )
        >>> str(error)
        'LEFT_CENSORING_UNSUPPORTED: not yet admitted'
        >>> error.code is CapabilityCode.LEFT_CENSORING_UNSUPPORTED
        True
    """

    def __init__(self, code: CapabilityCode, message: str | None = None) -> None:
        """Store the capability code and explanation, and build the exception text.

        :param code: the stable capability cell.
        :param message: optional explanation (``None`` when absent).
        :raises TypeError: when ``code`` is not exactly a ``CapabilityCode``
            or ``message`` is neither a ``str`` nor ``None``.
        """

        if type(code) is not CapabilityCode:
            raise TypeError("code must be a CapabilityCode")
        if message is not None and type(message) is not str:
            raise TypeError("message must be a string or None")
        super().__init__(code.value if message is None else f"{code.value}: {message}")
        self.code = code
        self.message = message


def safe_exception_type(exc: Exception) -> str:
    """Return an allowlist-safe type label without exposing exception text.

    Used to record *what kind* of failure escaped a reducer or sink without
    copying the exception's message (which may embed data) into a typed
    failure context.

    :param exc: the caught exception.
    :returns: the class name when the class is defined in ``builtins``, and
        the opaque label ``"Exception"`` for every other class, so a
        third-party or veridist exception's name never leaks.

    Example::

        >>> from veridist.engine.errors import (
        ...     EngineContractError,
        ...     FailureCode,
        ...     safe_exception_type,
        ... )
        >>> safe_exception_type(ValueError("boom"))
        'ValueError'
        >>> safe_exception_type(EngineContractError(FailureCode.CANCELLED))
        'Exception'
    """

    return type(exc).__name__ if type(exc).__module__ == "builtins" else "Exception"