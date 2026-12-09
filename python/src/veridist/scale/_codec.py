"""Canonical, versioned byte framing of exact integer states.

A frame is::

    magic (4) | tag length (1) | tag (ASCII) | schema version (2, big endian)
    | observation count (8, big endian) | integer count (1)
    | per integer: sign (1: 0 or 1) | magnitude length (4) | magnitude (big endian)
    | SHA-256 of every preceding byte (32)

A magnitude has no leading zero byte, zero is the empty magnitude with sign 0,
and a frame has no trailing bytes, so one state has exactly one encoding.
Decoding checks the magic, the tag and the schema version first (an unknown
version is refused, never migrated), then the checksum, then the structure.
"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from hmac import compare_digest
from typing import Final

from veridist.scale._errors import ScaleStateError, ScaleStateErrorCode

MAGIC: Final = b"VDSS"
CHECKSUM_BYTES: Final = 32
_COUNT_BYTES: Final = 8
_VERSION_BYTES: Final = 2
_LENGTH_BYTES: Final = 4


def _invalid() -> ScaleStateError:
    """The one refusal for every structural defect: ``STATE_BYTES_INVALID``.

    :returns: a :class:`ScaleStateError` whose message is the code alone; no
        decoded content ever reaches it.
    """
    return ScaleStateError(ScaleStateErrorCode.STATE_BYTES_INVALID)


def encode_frame(tag: str, version: int, count: int, integers: Sequence[int]) -> bytes:
    """Encode trusted state facts; callers have already bounded every value.

    The layout is the one of the module documentation: magic, tag, schema version,
    observation count, one signed magnitude per integer, and the SHA-256 of every
    preceding byte. A magnitude has no leading zero byte, zero is the empty
    magnitude with sign 0, and the frame has no trailing bytes, so one state has
    exactly one encoding.

    :param tag: the ASCII state tag (for example ``"scale.exponential"``).
    :param version: the schema version, stored as two big-endian bytes.
    :param count: the observation count, stored as eight big-endian bytes.
    :param integers: the exact state integers, one signed magnitude each.
    :returns: the frame bytes, checksum included.

    Example::

        >>> from veridist.scale._codec import encode_frame
        >>> frame = encode_frame("t", 1, 2, (7, -3, 0))
        >>> frame[:4], len(frame)
        (b'VDSS', 66)
        >>> encode_frame("t", 1, 2, (7, -3, 0)) == frame  # one state, one encoding
        True
    """

    tag_bytes = tag.encode("ascii")
    body = bytearray(MAGIC)
    body.append(len(tag_bytes))
    body += tag_bytes
    body += version.to_bytes(_VERSION_BYTES, "big")
    body += count.to_bytes(_COUNT_BYTES, "big")
    body.append(len(integers))
    for value in integers:
        size = abs(value)
        magnitude = size.to_bytes((size.bit_length() + 7) // 8, "big")
        body.append(1 if value < 0 else 0)
        body += len(magnitude).to_bytes(_LENGTH_BYTES, "big")
        body += magnitude
    return bytes(body) + sha256(body).digest()


class _Cursor:
    """A bounded reader over the checksummed part of a frame.

    It reads big-endian integers of fixed width and byte chunks of requested
    length, and it can never read past ``end`` (the checksum never belongs to it).
    """

    def __init__(self, data: bytes, position: int, end: int) -> None:
        """A cursor at ``position`` over ``data``, bounded at ``end`` (exclusive)."""
        self._data = data
        self._position = position
        self._end = end

    def take(self, size: int) -> bytes:
        """The next ``size`` bytes, advancing the cursor.

        :raises ScaleStateError: with ``STATE_BYTES_INVALID`` when fewer than
            ``size`` bytes remain before the end.
        """
        stop = self._position + size
        if stop > self._end:
            raise _invalid()
        chunk = self._data[self._position : stop]
        self._position = stop
        return chunk

    def number(self, size: int) -> int:
        """The next ``size`` bytes as a big-endian unsigned integer."""
        return int.from_bytes(self.take(size), "big")

    def finished(self) -> bool:
        """Whether the cursor reached the end: the structure was consumed exactly."""
        return self._position == self._end


def decode_frame(
    data: object, *, tag: str, version: int, integer_count: int
) -> tuple[int, tuple[int, ...]]:
    """Strictly decode one frame into ``(observation count, integers)``.

    The magic, the tag and the schema version are checked first (an unknown
    version is refused, never migrated), then the checksum, then the structure:
    a leading zero byte in a magnitude, a negative sign on an empty magnitude or
    any byte left over is a refusal. One state has exactly one encoding, so a
    frame that decodes is the one that was encoded.

    :param data: the frame bytes (``bytes`` or ``bytearray``).
    :param tag: the ASCII state tag the frame must carry.
    :param version: the schema version the frame must carry.
    :param integer_count: the number of integers the frame must hold.
    :returns: the observation count and the integers, as a tuple.
    :raises TypeError: for a non-bytes argument.
    :raises ScaleStateError: with ``STATE_BYTES_INVALID``, ``STATE_TAG_MISMATCH``
        or ``STATE_VERSION_UNSUPPORTED`` for every other refusal. No message
        carries decoded content.

    Example::

        >>> from veridist.scale._codec import decode_frame, encode_frame
        >>> frame = encode_frame("t", 1, 2, (7, -3, 0))
        >>> decode_frame(frame, tag="t", version=1, integer_count=3)
        (2, (7, -3, 0))
        >>> decode_frame(frame, tag="other", version=1, integer_count=3)
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: STATE_TAG_MISMATCH
        >>> decode_frame(frame, tag="t", version=2, integer_count=3)
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: STATE_VERSION_UNSUPPORTED
        >>> decode_frame(frame + b"x", tag="t", version=1, integer_count=3)
        Traceback (most recent call last):
            ...
        veridist.scale._errors.ScaleStateError: STATE_BYTES_INVALID
    """

    if not isinstance(data, bytes | bytearray):
        raise TypeError("state data must be bytes")
    raw = bytes(data)
    tag_bytes = tag.encode("ascii")
    tag_field = bytes([len(tag_bytes)]) + tag_bytes
    tag_end = len(MAGIC) + len(tag_field)
    header = tag_end + _VERSION_BYTES
    if raw[: len(MAGIC)] != MAGIC or len(raw) < header + CHECKSUM_BYTES:
        raise _invalid()
    if raw[len(MAGIC) : tag_end] != tag_field:
        raise ScaleStateError(ScaleStateErrorCode.STATE_TAG_MISMATCH)
    if raw[tag_end:header] != version.to_bytes(_VERSION_BYTES, "big"):
        raise ScaleStateError(ScaleStateErrorCode.STATE_VERSION_UNSUPPORTED)
    end = len(raw) - CHECKSUM_BYTES
    if not compare_digest(sha256(raw[:end]).digest(), raw[end:]):
        raise _invalid()
    cursor = _Cursor(raw, header, end)
    count = cursor.number(_COUNT_BYTES)
    if cursor.number(1) != integer_count:
        raise _invalid()
    integers: list[int] = []
    for _ in range(integer_count):
        sign = cursor.number(1)
        magnitude = cursor.take(cursor.number(_LENGTH_BYTES))
        if sign > 1 or magnitude[:1] == b"\x00" or (sign == 1 and not magnitude):
            raise _invalid()
        value = int.from_bytes(magnitude, "big")
        integers.append(-value if sign else value)
    if not cursor.finished():
        raise _invalid()
    return count, tuple(integers)
