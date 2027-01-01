"""Monkey-patch: mlx-audio audio_io AMR/AWB format routing.

Bug:  mlx-audio only routes .m4a/.aac extensions to ffmpeg; .amr/.awb fall
      through to miniaudio which cannot decode AMR → DecodeError.
Fix:  read() wrapper routes _FFMPEG_EXTS to _decode_ffmpeg before falling
      through to the original implementation. Upstream keyword arguments
      (sample_rate, nchannels, duration) are forwarded unchanged.
Drop: when upstream read() adds native AMR/AWB support.

Removed: the M4A/AAC pipe-seek patch (mlx-audio <= 0.3.1). Upstream 0.6.x
      already writes bytes to a tempfile inside _decode_ffmpeg, and the old
      wrapper rejected the keyword arguments upstream passes to it.
"""

from pathlib import Path

import numpy as np

import mlx_audio.audio_io as _audio_io

# Extensions that need ffmpeg but mlx-audio's read() doesn't route to it.
_FFMPEG_EXTS = frozenset(("amr", "awb"))

_original_read = _audio_io.read


def _read_patched(file, always_2d=False, dtype="float64", sample_rate=None,
                  nchannels=None, duration=None):
    """Wrap read(): route .amr/.awb extensions to ffmpeg.

    mlx-audio's read() only routes .m4a/.aac to ffmpeg; AMR/AWB would fall
    through to miniaudio which cannot decode them.  We intercept file-path
    inputs with known AMR extensions and call _decode_ffmpeg directly.

    BytesIO inputs for AMR are not currently used by this project and are
    left to the original implementation (will raise DecodeError → 422).

    Args:
        file: Path to the audio file or a BytesIO object.
        always_2d: If True, always return a 2D array (samples, channels).
        dtype: Data type for the output array ('float32', 'float64', 'int16').
        sample_rate: Optional target sample rate (forwarded to ffmpeg).
        nchannels: Optional target channel count (forwarded to ffmpeg).
        duration: Optional seconds to read from the start (forwarded to ffmpeg).

    Returns:
        Tuple of (audio_data, sample_rate).
    """
    if isinstance(file, (str, Path)):
        ext = Path(file).suffix.lstrip(".").lower()
        if ext in _FFMPEG_EXTS:
            samples, out_rate, out_channels = _audio_io._decode_ffmpeg(
                str(file),
                sample_rate=sample_rate,
                nchannels=nchannels,
                duration=duration,
            )
            if out_channels > 1:
                samples = samples.reshape(-1, out_channels)
            if dtype in ("float32", "float64"):
                samples = samples.astype(dtype) / 32768.0
            elif dtype != "int16":
                samples = samples.astype(dtype)
            if always_2d and samples.ndim == 1:
                samples = samples[:, np.newaxis]
            return samples, out_rate

    return _original_read(
        file,
        always_2d=always_2d,
        dtype=dtype,
        sample_rate=sample_rate,
        nchannels=nchannels,
        duration=duration,
    )


_audio_io.read = _read_patched