"""Unit tests for patches/aligner_contract.py (issue #12: NaN for repaired timestamps)."""

import math

import numpy as np

from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import ForceAlignProcessor
from patches.aligner_contract import _is_same_timestamp


def _parse(words, raw):
    """Run the patched parse_timestamp on a real ForceAlignProcessor."""
    return ForceAlignProcessor().parse_timestamp(words, np.asarray(raw, dtype=float))


def _rewritten_indices(raw):
    """Timestamp indices that upstream fix_timestamp() changes (case precondition)."""
    fixed = ForceAlignProcessor().fix_timestamp(np.asarray(raw, dtype=float))
    return {i for i, (r, f) in enumerate(zip(raw, fixed)) if r != f}


def _assert_nan(item):
    assert math.isnan(item["start_time"]), item
    assert math.isnan(item["end_time"]), item


def _assert_measured(item, start, end):
    assert item["start_time"] == start, item
    assert item["end_time"] == end, item


# ---------------------------------------------------------------------------
# Test: patches/aligner_contract.py — parse_timestamp NaN marking
# ---------------------------------------------------------------------------

class TestParseTimestampNaNMarking:
    """Items whose start or end was rewritten by fix_timestamp() become NaN."""

    def test_no_rewrite_keeps_all_values(self):
        """Monotonic timestamps → nothing rewritten, no NaN anywhere."""
        raw = [0, 100, 100, 200]
        assert _rewritten_indices(raw) == set()

        out = _parse(["a", "b"], raw)
        _assert_measured(out[0], 0, 100)
        _assert_measured(out[1], 100, 200)

    def test_single_anomaly_marks_only_its_item(self):
        """One out-of-order value → only the word containing it is NaN."""
        raw = [0, 100, 200, 300, 50, 400, 500, 600]
        assert _rewritten_indices(raw) == {4}

        out = _parse(["a", "b", "c", "d"], raw)
        _assert_measured(out[0], 0, 100)
        _assert_measured(out[1], 200, 300)
        _assert_nan(out[2])  # start (index 4) rewritten, end (index 5) measured
        _assert_measured(out[3], 500, 600)

    def test_two_anomaly_run_nearest_neighbour(self):
        """Run of <= 2 anomalies → rewritten by nearest neighbour, owning item NaN."""
        raw = [0, 100, 900, 800, 200, 300, 400, 500]
        assert _rewritten_indices(raw) == {2, 3}

        out = _parse(["a", "b", "c", "d"], raw)
        _assert_measured(out[0], 0, 100)
        _assert_nan(out[1])  # both indices 2 and 3 rewritten
        _assert_measured(out[2], 200, 300)
        _assert_measured(out[3], 400, 500)

    def test_long_run_linear_interpolation(self):
        """Run of > 2 anomalies → linear interpolation, every owning item NaN."""
        raw = [0, 100, 900, 800, 700, 600, 200, 300, 400, 500]
        assert _rewritten_indices(raw) == {2, 3, 4, 5}

        out = _parse(["a", "b", "c", "d", "e"], raw)
        _assert_measured(out[0], 0, 100)
        _assert_nan(out[1])
        _assert_nan(out[2])
        _assert_measured(out[3], 200, 300)
        _assert_measured(out[4], 400, 500)

    def test_anomaly_at_head(self):
        """Out-of-order first timestamp → first item NaN, rest untouched."""
        raw = [900, 100, 200, 300, 400, 500]
        assert _rewritten_indices(raw) == {0}

        out = _parse(["a", "b", "c"], raw)
        _assert_nan(out[0])
        _assert_measured(out[1], 200, 300)
        _assert_measured(out[2], 400, 500)

    def test_anomaly_at_tail(self):
        """Out-of-order last timestamp → last item NaN, rest untouched."""
        raw = [0, 100, 200, 300, 400, 50]
        assert _rewritten_indices(raw) == {5}

        out = _parse(["a", "b", "c"], raw)
        _assert_measured(out[0], 0, 100)
        _assert_measured(out[1], 200, 300)
        _assert_nan(out[2])


# ---------------------------------------------------------------------------
# Test: patches/aligner_contract.py — NaN-aware equality
# ---------------------------------------------------------------------------

class TestIsSameTimestamp:
    """_is_same_timestamp treats NaN as equal only to NaN."""

    def test_equal_numbers(self):
        assert _is_same_timestamp(1.0, 1) is True

    def test_different_numbers(self):
        assert _is_same_timestamp(1.0, 2) is False

    def test_both_nan(self):
        assert _is_same_timestamp(float("nan"), float("nan")) is True

    def test_nan_versus_number(self):
        assert _is_same_timestamp(float("nan"), 3) is False
        assert _is_same_timestamp(3, float("nan")) is False
