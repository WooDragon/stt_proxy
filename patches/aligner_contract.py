"""Monkey-patch: mark ForcedAligner timestamps rewritten by fix_timestamp() as NaN.

Upstream ForceAlignProcessor.parse_timestamp() feeds predicted timestamps through
fix_timestamp(), which repairs out-of-order values (nearest neighbour for runs of
<= 2 anomalies, linear interpolation for longer runs) without leaving a marker.
issue #12 requires clients to be able to tell measured timestamps from
reconstructed ones: every item whose start or end (or both) was rewritten gets
NaN; sanitize_for_json() turns NaN into JSON null.

Hits: mlx-audio 0.6.13 (ForceAlignProcessor.parse_timestamp).
"""

import numpy as np

from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import ForceAlignProcessor

_original_parse_timestamp = ForceAlignProcessor.parse_timestamp


def _is_same_timestamp(a, b) -> bool:
    """NaN-aware equality for timestamp values."""
    a_nan = a != a
    b_nan = b != b
    if a_nan or b_nan:
        return a_nan and b_nan
    return a == b


def _parse_timestamp_patched(self, word_list, timestamp):
    out = _original_parse_timestamp(self, word_list, timestamp)
    raw = np.asarray(timestamp, dtype=float).ravel().tolist()
    fixed = list(self.fix_timestamp(timestamp))
    repaired = {
        i for i in range(min(len(raw), len(fixed)))
        if not _is_same_timestamp(raw[i], fixed[i])
    }
    for i, item in enumerate(out):
        if (2 * i) in repaired or (2 * i + 1) in repaired:
            item["start_time"] = float("nan")
            item["end_time"] = float("nan")
    return out


ForceAlignProcessor.parse_timestamp = _parse_timestamp_patched
