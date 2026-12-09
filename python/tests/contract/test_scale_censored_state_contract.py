"""Contract of the right-censored exponential state: pairs, errors, finalization.

The censored state folds ``(times, status)`` batch pairs instead of plain
arrays, so its battery mirrors :mod:`tests.contract.test_scale_state_contract`
with pair semantics.
"""

from __future__ import annotations

import pickle
import unittest
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar

import numpy as np

from tests.unit.scale_oracle import MAX_FLOAT, frame_body, seal
from veridist.scale._errors import ScaleStateError, ScaleStateErrorCode
from veridist.scale._kernels import require_status_values
from veridist.scale._one_pass import (
    ExactStatistic,
    ExponentialCensoredState,
    ExponentialState,
)
from veridist.statistics.log_likelihood import MAX_OBSERVATION_COUNT

CODES = ScaleStateErrorCode


@dataclass(frozen=True, slots=True)
class _CensoredOtherTag(ExponentialCensoredState):
    STATE_TAG: ClassVar[str] = "scale.censored.other"


@dataclass(frozen=True, slots=True)
class _CensoredNextVersion(ExponentialCensoredState):
    SCHEMA_VERSION: ClassVar[int] = 2


def refused(case: unittest.TestCase, code: ScaleStateErrorCode, call: object) -> ScaleStateError:
    with case.assertRaises(ScaleStateError) as caught:
        call()  # type: ignore[operator]
    case.assertEqual(caught.exception.code, code)
    return caught.exception


class IdentityTests(unittest.TestCase):
    def test_tags_version_and_sum_counts(self) -> None:
        self.assertEqual(ExponentialCensoredState.STATE_TAG, "scale.exponential.censored")
        self.assertEqual(ExponentialCensoredState.SCHEMA_VERSION, 1)
        self.assertEqual(ExponentialCensoredState.SUM_COUNT, 2)
        empty = ExponentialCensoredState.empty()
        self.assertEqual(empty.count, 0)
        self.assertEqual(empty.sums, (0, 0))

    def test_subclasses_refuse_other_tags_and_versions(self) -> None:
        data = ExponentialCensoredState.empty().to_bytes()
        refused(
            self, CODES.STATE_TAG_MISMATCH, lambda: _CensoredOtherTag.from_bytes(data)
        )
        refused(
            self,
            CODES.STATE_VERSION_UNSUPPORTED,
            lambda: _CensoredNextVersion.from_bytes(data),
        )
        refused(
            self,
            CODES.INCOMPATIBLE_STATE,
            lambda: ExponentialCensoredState.empty().merge(
                _CensoredOtherTag.empty()  # type: ignore[arg-type]
            ),
        )
        refused(
            self,
            CODES.INCOMPATIBLE_STATE,
            lambda: ExponentialCensoredState.empty().merge(
                _CensoredNextVersion.empty()  # type: ignore[arg-type]
            ),
        )


class UpdateTests(unittest.TestCase):
    def test_valid_pair_updates_counts_and_exact_sums(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([0.5, 2.0, 1.5]), np.array([1.0, 0.0, 1.0]))
        )
        self.assertEqual(state.count, 3)
        # sums[0] = total time on test, sums[1] = event count, both exact.
        self.assertEqual(state.sums[0], 4 * (1 << 1074))
        self.assertEqual(state.sums[1], 2 * (1 << 1074))
        statistics = state.finalize()
        self.assertEqual((statistics.count, statistics.event_count), (3, 2))
        self.assertEqual(statistics.total_time, ExactStatistic(Fraction(4), 4.0))

    def test_updates_merge_to_the_same_state(self) -> None:
        left = ExponentialCensoredState.empty().update(
            (np.array([1.0, 2.0]), np.array([1.0, 0.0]))
        )
        right = ExponentialCensoredState.empty().update(
            (np.array([3.0]), np.array([1.0]))
        )
        whole = ExponentialCensoredState.empty().update(
            (np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 1.0]))
        )
        self.assertEqual(left.merge(right), whole)
        self.assertEqual(right.merge(left), whole)

    def test_non_pair_batches_are_type_errors(self) -> None:
        state = ExponentialCensoredState.empty()
        with self.assertRaises(TypeError):
            state.update([np.array([1.0]), np.array([1.0])])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            state.update((np.array([1.0]), np.array([1.0]), np.array([1.0])))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            state.update((np.array([1.0], dtype=np.float32), np.array([1.0])))  # type: ignore[arg-type]

    def test_length_mismatch_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ExponentialCensoredState.empty().update(
                (np.array([1.0, 2.0]), np.array([1.0]))
            )

    def test_non_finite_values_are_refused(self) -> None:
        refused(
            self,
            CODES.NON_FINITE_VALUE,
            lambda: ExponentialCensoredState.empty().update(
                (np.array([1.0, np.nan]), np.array([1.0, 1.0]))
            ),
        )
        refused(
            self,
            CODES.NON_FINITE_VALUE,
            lambda: ExponentialCensoredState.empty().update(
                (np.array([1.0]), np.array([np.inf]))
            ),
        )

    def test_negative_times_are_out_of_support(self) -> None:
        refused(
            self,
            CODES.VALUE_OUT_OF_SUPPORT,
            lambda: ExponentialCensoredState.empty().update(
                (np.array([1.0, -1.0]), np.array([1.0, 1.0]))
            ),
        )

    def test_statuses_outside_zero_one_are_refused(self) -> None:
        for status in (2.0, -1.0, 0.5):
            refused(
                self,
                CODES.STATUS_VALUE_INVALID,
                lambda status=status: ExponentialCensoredState.empty().update(
                    (np.array([1.0]), np.array([status]))
                ),
            )

    def test_kernel_refuses_invalid_statuses_directly(self) -> None:
        self.assertIsNone(require_status_values(np.array([0.0, 1.0])))
        with self.assertRaises(ScaleStateError) as caught:
            require_status_values(np.array([0.0, 3.0]))
        self.assertIs(caught.exception.code, CODES.STATUS_VALUE_INVALID)

    def test_observation_limit_is_enforced(self) -> None:
        near = ExponentialCensoredState(MAX_OBSERVATION_COUNT - 1, (0, 0))
        full = ExponentialCensoredState(MAX_OBSERVATION_COUNT, (0, 0))
        one = ExponentialCensoredState.empty().update(
            (np.array([1.0]), np.array([1.0]))
        )
        refused(self, CODES.OBSERVATION_LIMIT_EXCEEDED, lambda: full.update(
            (np.array([1.0]), np.array([1.0]))
        ))
        refused(self, CODES.OBSERVATION_LIMIT_EXCEEDED, lambda: full.merge(one))
        refused(self, CODES.OBSERVATION_LIMIT_EXCEEDED, lambda: one.merge(full))
        self.assertEqual(near.merge(one).count, MAX_OBSERVATION_COUNT)
        merged_empty = near.merge(ExponentialCensoredState.empty())
        self.assertEqual(merged_empty.count, MAX_OBSERVATION_COUNT - 1)


class MergeRefusalTests(unittest.TestCase):
    def test_merging_an_exact_state_is_incompatible(self) -> None:
        refused(
            self,
            CODES.INCOMPATIBLE_STATE,
            lambda: ExponentialCensoredState.empty().merge(  # type: ignore[arg-type]
                ExponentialState.empty()
            ),
        )
        refused(
            self,
            CODES.INCOMPATIBLE_STATE,
            lambda: ExponentialState.empty().merge(  # type: ignore[arg-type]
                ExponentialCensoredState.empty()
            ),
        )

    def test_merging_a_non_state_is_a_type_error(self) -> None:
        with self.assertRaises(TypeError):
            ExponentialCensoredState.empty().merge(object())  # type: ignore[arg-type]


class SerializationTests(unittest.TestCase):
    def test_round_trip_restores_an_equal_state(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([0.5, 2.0, 1.5]), np.array([1.0, 0.0, 1.0]))
        )
        restored = ExponentialCensoredState.from_bytes(state.to_bytes())
        self.assertEqual(restored, state)
        self.assertEqual(restored.finalize(), state.finalize())

    def test_pickling_round_trips(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([1.0]), np.array([0.0]))
        )
        restored = pickle.loads(pickle.dumps(state))
        self.assertEqual(restored, state)

    def test_wrong_tag_and_truncated_bytes_are_refused(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([1.0]), np.array([1.0]))
        )
        data = state.to_bytes()
        refused(self, CODES.STATE_TAG_MISMATCH, lambda: ExponentialState.from_bytes(data))
        refused(
            self,
            CODES.STATE_BYTES_INVALID,
            lambda: ExponentialCensoredState.from_bytes(data[:-1]),
        )
        with self.assertRaises(TypeError):
            ExponentialCensoredState.from_bytes("text")  # type: ignore[arg-type]

    def test_frames_that_decode_to_invalid_states_are_invalid_bytes(self) -> None:
        zeros = ((0, b""), (0, b""))
        body = frame_body(
            tag=b"scale.exponential.censored", count=0, integers=zeros
        )
        self.assertEqual(
            ExponentialCensoredState.from_bytes(seal(body)),
            ExponentialCensoredState.empty(),
        )
        broken = ((1, b"\x01"), (0, b""))
        refused(
            self,
            CODES.STATE_BYTES_INVALID,
            lambda: ExponentialCensoredState.from_bytes(
                seal(frame_body(tag=b"scale.exponential.censored", count=0, integers=broken))
            ),
        )


class FinalizeTests(unittest.TestCase):
    def test_empty_state_finalizes_to_zeros(self) -> None:
        statistics = ExponentialCensoredState.empty().finalize()
        self.assertEqual(statistics.count, 0)
        self.assertEqual(statistics.event_count, 0)
        self.assertEqual(statistics.total_time, ExactStatistic(Fraction(0), 0.0))

    def test_event_count_is_the_sum_of_exact_indicators(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.0, 0.0, 1.0]))
        )
        statistics = state.finalize()
        self.assertEqual((statistics.count, statistics.event_count), (4, 2))
        self.assertEqual(statistics.total_time, ExactStatistic(Fraction(10), 10.0))

    def test_a_total_beyond_the_float_range_is_refused(self) -> None:
        state = ExponentialCensoredState.empty().update(
            (np.array([MAX_FLOAT, MAX_FLOAT]), np.array([1.0, 1.0]))
        )
        with self.assertRaises(ScaleStateError) as caught:
            state.finalize()
        self.assertIs(caught.exception.code, CODES.TOTAL_NOT_REPRESENTABLE)


if __name__ == "__main__":
    unittest.main()