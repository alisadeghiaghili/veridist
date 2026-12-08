"""Typed refusals of the log-probability kernels.

The kernels of :mod:`veridist.statistics._logprob` and
:mod:`veridist.statistics._loggamma` never return a silent NaN.  A request they cannot
serve is an exception that carries a closed, locale-neutral code and, where it helps, the
region of the parameter space it concerns (a range of the gamma shape), never a value
taken from the data.
"""

from __future__ import annotations

from enum import StrEnum

from veridist.engine.errors import VeridistError


class LogProbabilityErrorCode(StrEnum):
    """Closed codes of a refused log-probability evaluation.

    The set is closed and locale-neutral: every refusal of
    :mod:`veridist.statistics._logprob` and :mod:`veridist.statistics._loggamma`
    carries exactly one of these, so callers can branch on the code without
    matching message text.  As :class:`str` values, members compare equal to
    their plain strings.

    Example::

        >>> from veridist.statistics._logerrors import LogProbabilityErrorCode
        >>> LogProbabilityErrorCode.NONFINITE_INPUT == "nonfinite_input"
        True
    """

    NONFINITE_INPUT = "nonfinite_input"
    """A point or window end is NaN (the kernels refuse NaN rather than propagate it)."""

    INVALID_WINDOW = "invalid_window"
    """A window request has ``lower >= upper``."""

    GAMMA_SHAPE_REFUSED = "gamma_shape_refused"
    """A gamma shape above ``GAMMA_MAX_SHAPE`` was requested (the series cannot
    converge within the iteration bound there)."""

    GAMMA_NONCONVERGENCE = "gamma_nonconvergence"
    """A single element of a batch did not converge within ``GAMMA_MAX_ITERATIONS``."""


class LogProbabilityError(VeridistError, ArithmeticError):
    """A log-probability evaluation that is refused, with its code and shape region.

    The message is the code value alone, or ``"<code> (<region>)"`` when a region
    is given — never a value taken from the data.  It is both a
    :class:`~veridist.engine.errors.VeridistError` (the repository's error root)
    and an ``ArithmeticError``, so ``except ArithmeticError`` also catches it.

    Example::

        >>> from veridist.statistics._logerrors import (
        ...     LogProbabilityError,
        ...     LogProbabilityErrorCode,
        ... )
        >>> error = LogProbabilityError(
        ...     LogProbabilityErrorCode.GAMMA_SHAPE_REFUSED, "shape above 3900"
        ... )
        >>> str(error)
        'gamma_shape_refused (shape above 3900)'
        >>> error.code is LogProbabilityErrorCode.GAMMA_SHAPE_REFUSED, error.region
        (True, 'shape above 3900')
    """

    def __init__(self, code: LogProbabilityErrorCode, region: str | None = None) -> None:
        """Build a refusal from a closed code and an optional region description.

        :param code: the :class:`LogProbabilityErrorCode` of the refusal; anything
            else (a bare string included) is a programming error.
        :param region: optional closed description of the parameter region the
            refusal concerns (e.g. a gamma shape range); ``None`` keeps the message
            to the code alone.
        :raises TypeError: when ``code`` is not exactly a :class:`LogProbabilityErrorCode`.

        Example::

            >>> from veridist.statistics._logerrors import LogProbabilityError
            >>> LogProbabilityError("nonfinite_input")
            Traceback (most recent call last):
                ...
            TypeError: code must be a LogProbabilityErrorCode
        """
        if type(code) is not LogProbabilityErrorCode:
            raise TypeError("code must be a LogProbabilityErrorCode")
        message = code.value if region is None else f"{code.value} ({region})"
        super().__init__(message)
        self.code = code
        self.region = region


__all__ = ["LogProbabilityError", "LogProbabilityErrorCode"]
