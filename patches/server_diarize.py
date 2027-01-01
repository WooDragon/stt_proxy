"""Endpoint wrapper: add speaker diarization + streaming tempfile to /v1/audio/transcriptions.

Replaces the original FastAPI route with a direct-to-model wrapper that:
    - Spools upload to tempfile (async chunked, with size limit → 413).
    - Calls model.generate(tempfile_path) directly — single decode, no re-encode.
    - diarize=false (default): generate → NDJSON response.
    - diarize=true: generate → diarize(tempfile) → JSONResponse with speakers.

Previous architecture delegated to the original handler (server.py stt_transcriptions),
which did decode→reencode→decode (double-decode, ~13GB peak for 200MB M4A).
Now: spool→generate(path) — single decode, ~6.6GB peak → ~2.5GB steady state.

Startup safety: inspect.signature() compares original handler parameters.
Mismatch → WARNING log (non-fatal, detects upstream API drift).
"""

import asyncio
import inspect
import json
import logging
import os
import tempfile
import threading

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from typing import Optional

from patches.speaker_diarization import SpeakerDiarizer, assign_speakers
from patches.vad_chunking import has_speech

logger = logging.getLogger("stt_proxy.diarize")

# ── Upload size limit ────────────────────────────────────────────────────
_MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))  # 500MB
_SPOOL_CHUNK_SIZE = 64 * 1024  # 64KB read chunks

# ── Forced aligner contract (issue #12) ──
_ALIGNER_MAX_DURATION_SEC = 300.0
_ALIGNER_SAMPLE_RATE = 16000
# 强制对齐分词固定为中英混合规则（CJK 按字，Latin/数字连续串为 token）。
# 上游 language=English 走空格分词，clean_token 会删除连字符与小数点
# （state-of-the-art → stateoftheart，3.5 → 35），items 不再是原文连续子串，
# 游标回指失效。客户端传入的 language 对对齐分词无效。
_ALIGNER_TOKENIZE_LANGUAGE = "Chinese"

# ── GPU 串行化锁 ──────────────────────────────────────────────────────────────
# Metal GPU 不支持并发 command buffer 编码，asyncio.Lock 串行所有 generate/diarize
# 调用。锁等待在 event loop 内完成（asyncio.wait_for），不消耗线程池 slot。
#
# 懒加载原因：asyncio.Lock() 必须在运行中的 event loop 内创建（Python 3.10+），
# 模块级直接实例化会在 import 阶段（uvicorn 未启动时）崩溃。
_GPU_LOCK_TIMEOUT_SEC: int = int(os.getenv("GPU_LOCK_TIMEOUT", "300"))
_gpu_lock: Optional[asyncio.Lock] = None


def _get_gpu_lock() -> asyncio.Lock:
    """获取 GPU 串行化锁，首次调用时在当前 event loop 内懒加载创建。

    必须从 async 上下文调用（event loop 运行中），确保 Lock 绑定到正确的 loop。
    """
    global _gpu_lock
    if _gpu_lock is None:
        _gpu_lock = asyncio.Lock()
    return _gpu_lock

# ── Audio decode error patterns (from mlx-audio audio_io.py) ──
# Service config errors: ffmpeg/ffprobe not installed (always 500)
_SERVICE_ERROR_MARKERS = ("ffmpeg not found", "ffprobe not found")
# Audio decode errors: bad/corrupt/unsupported file (422)
_AUDIO_RUNTIME_MARKERS = (
    "No audio streams found",
    "ffprobe failed:",
    "ffmpeg decoding failed:",
    "ffmpeg decoded no audio samples",
)
_AUDIO_VALUE_MARKERS = (
    "Unable to detect audio format",
    "Unsupported format:",
)


def _is_audio_decode_error(exc: Exception) -> bool:
    """Classify exception as client-side audio error (True → 422) vs service error (False → 500).

    Conservative: defaults to False (500) for any unrecognized pattern.
    Matches exact upstream message prefixes from mlx-audio audio_io.py.
    """
    # Duck-type miniaudio.DecodeError (avoid importing undeclared dependency)
    if type(exc).__name__ == "DecodeError":
        return True

    msg = str(exc)

    if isinstance(exc, RuntimeError):
        # Service config errors take priority
        if any(marker in msg for marker in _SERVICE_ERROR_MARKERS):
            return False
        return any(msg.startswith(marker) for marker in _AUDIO_RUNTIME_MARKERS)

    if isinstance(exc, ValueError):
        return any(msg.startswith(marker) for marker in _AUDIO_VALUE_MARKERS)

    return False


# Module-level singleton (lazy model load on first diarize=true request)
_diarizer = SpeakerDiarizer()

# Parameters that the original handler is expected to have.
# Used for startup signature validation.
_EXPECTED_ORIGINAL_PARAMS = {
    "file", "model", "language", "verbose", "max_tokens",
    "chunk_duration", "frame_threshold", "stream", "context",
    "prefill_step_size", "text",
}


# ── Helper functions ─────────────────────────────────────────────────────

async def _spool_to_tempfile(upload_file: UploadFile, max_bytes: int):
    """Async chunked spool: UploadFile → tempfile on disk.

    Reads upload in 64KB chunks via await (non-blocking event loop).
    Counts bytes in real time; exceeds max_bytes → delete remnant + HTTP 413.

    Args:
        upload_file: FastAPI UploadFile (async readable).
        max_bytes: Hard ceiling. 0 = unlimited.

    Returns:
        (tmp_path, file_size) — caller owns the tempfile, caller must clean up.
    """
    # Extract suffix from original filename for ffmpeg format hint
    suffix = ""
    if upload_file.filename:
        dot_idx = upload_file.filename.rfind(".")
        if dot_idx >= 0:
            suffix = upload_file.filename[dot_idx:]  # e.g. ".m4a"

    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    total = 0
    try:
        while True:
            chunk = await upload_file.read(_SPOOL_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes > 0 and total > max_bytes:
                os.close(fd)
                _safe_remove(tmp_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds {max_bytes} bytes limit",
                )
            os.write(fd, chunk)
        os.close(fd)
    except HTTPException:
        raise
    except Exception:
        # Clean up on unexpected errors during spool
        try:
            os.close(fd)
        except OSError:
            pass
        _safe_remove(tmp_path)
        raise

    return tmp_path, total


def _build_gen_kwargs(stt_model, form_params: dict) -> dict:
    """Build kwargs for stt_model.generate() from Form parameters.

    Filters by inspecting generate() signature — no hardcoded param names.
    Removes None values and non-generate keys (file, model, diarize, etc.).

    Args:
        stt_model: Loaded STT model instance with generate() method.
        form_params: Dict of all Form parameters from the endpoint.

    Returns:
        Dict of kwargs safe to pass to stt_model.generate().
    """
    # Keys that are endpoint-level, not model-level
    exclude_keys = {"file", "model", "diarize", "num_speakers", "min_speakers", "max_speakers"}

    # Filter out None values and endpoint-only keys
    candidates = {k: v for k, v in form_params.items()
                  if k not in exclude_keys and v is not None}

    # Intersect with generate() actual signature
    sig = inspect.signature(stt_model.generate)
    accepted = set(sig.parameters.keys())

    return {k: v for k, v in candidates.items() if k in accepted}


def _safe_remove(path: str):
    """Delete file silently. Idempotent — missing file is not an error."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _is_forced_aligner(stt_model) -> bool:
    """Duck-type check for upstream ForcedAlignerModel (exposes aligner_processor)."""
    return hasattr(stt_model, "aligner_processor")


def _decode_aligner_audio(path: str):
    """Decode up to _ALIGNER_MAX_DURATION_SEC + 1 s of mono 16 kHz float32 audio.

    Bounded memory: decoding stops at the limit, so >300 s uploads can be
    rejected without decoding the whole file.
    """
    from mlx_audio.audio_io import read as audio_read

    audio, _sr = audio_read(
        path,
        dtype="float32",
        sample_rate=_ALIGNER_SAMPLE_RATE,
        nchannels=1,
        duration=_ALIGNER_MAX_DURATION_SEC + 1,
    )
    return np.asarray(audio, dtype=np.float32).reshape(-1)


async def _acquire_gpu_or_503() -> None:
    """在 event loop 内获取 GPU 锁，超时则抛 HTTPException(503)。

    使用 asyncio.wait_for 等待，不占用线程池 slot。
    用于 stream / non-stream / diarize ASR 阶段（超时直接失败，无部分结果）。
    调用方负责释放：non-stream 与 diarize 在 finally 中 release；stream 由 worker 线程结束时的回调释放。
    """
    try:
        await asyncio.wait_for(_get_gpu_lock().acquire(), timeout=_GPU_LOCK_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=503,
            detail=f"GPU busy — request queued for over {_GPU_LOCK_TIMEOUT_SEC}s, retry later",
        )


async def _acquire_gpu_or_timeout() -> None:
    """在 event loop 内获取 GPU 锁，超时则抛 TimeoutError。

    使用 asyncio.wait_for 等待，不占用线程池 slot。
    用于 diarize speaker 阶段（ASR 已完成，超时 → 降级为纯 ASR + diarization_error）。
    调用方须在 finally 中调用 _get_gpu_lock().release()。
    """
    try:
        await asyncio.wait_for(_get_gpu_lock().acquire(), timeout=_GPU_LOCK_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        raise TimeoutError(
            f"GPU busy — diarization queued for over {_GPU_LOCK_TIMEOUT_SEC}s"
        )


def _prefetch_model(model_provider, model: str) -> None:
    """Download a missing model outside the GPU lock (network/disk only)."""
    if model in model_provider.models:
        return
    from mlx_audio.utils import get_model_path

    get_model_path(model)


async def _load_model_or_503(model_provider, model: str):
    """Load model off the event loop: prefetch outside the GPU lock, load inside it."""
    if model in model_provider.models:
        # Cache hit: plain dict lookup, no GPU work, no lock needed.
        return model_provider.load_model(model)
    await asyncio.to_thread(_prefetch_model, model_provider, model)
    await _acquire_gpu_or_503()
    try:
        return await asyncio.to_thread(model_provider.load_model, model)
    finally:
        _get_gpu_lock().release()


def _generate_stream(stt_model, tmp_path: str, gen_kwargs: dict):
    """Sync generator: call generate(stream=True) and yield NDJSON lines.

    Pure business logic — does NOT manage tempfile cleanup.
    Caller (_stream_ndjson worker) owns tempfile cleanup and the GPU lock.

    Args:
        stt_model: Loaded STT model.
        tmp_path: Path to audio tempfile.
        gen_kwargs: Kwargs for generate() (must include stream=True).
    """
    from mlx_audio.server import sanitize_for_json

    result = stt_model.generate(tmp_path, **gen_kwargs)

    # stream=True → generator; iterate and yield NDJSON
    if hasattr(result, "__iter__") and hasattr(result, "__next__"):
        accumulated_text = ""
        for chunk in result:
            if isinstance(chunk, str):
                accumulated_text += chunk
                chunk_data = {"text": chunk, "accumulated": accumulated_text}
            else:
                chunk_data = {
                    "text": chunk.text,
                    "start": getattr(chunk, "start_time", None),
                    "end": getattr(chunk, "end_time", None),
                    "is_final": getattr(chunk, "is_final", None),
                    "language": getattr(chunk, "language", None),
                }
            yield json.dumps(sanitize_for_json(chunk_data)) + "\n"
    else:
        # Shouldn't happen with stream=True, but handle gracefully
        yield json.dumps(sanitize_for_json(result)) + "\n"


async def _stream_ndjson(stt_model, tmp_path: str, gen_kwargs: dict):
    """Take the GPU lock and stream generate() as NDJSON lines (async iterator).

    A worker thread runs generate(stream=True) and owns the lock: it is released
    when the *thread* ends, not when the response is finalized. Starlette cancels
    (never closes) the body iterator on client disconnect, so tying release to
    generator finalization leaks the lock. The worker also removes tmp_path and
    stops early once the consumer is gone.
    """
    await _acquire_gpu_or_503()
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def put(item):
        loop.call_soon_threadsafe(lines.put_nowait, item)

    def work():
        try:
            for line in _generate_stream(stt_model, tmp_path, gen_kwargs):
                if stop.is_set():
                    return
                put(line)
        except Exception as exc:
            put(exc)
        finally:
            _safe_remove(tmp_path)
            put(None)

    loop.run_in_executor(None, work).add_done_callback(
        lambda _: _get_gpu_lock().release()
    )

    async def body():
        try:
            while (item := await lines.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()

    return body()


async def _handle_aligner_request(stt_model, tmp_path: str, text, gen_kwargs: dict):
    """Forced-aligner path (stream=false, diarize=false): validate and align.

    Response body is one JSON object: {"items": [{text, start_time, end_time}]}.
    start_time/end_time are null for items whose timestamps upstream repaired
    (NaN after patches/aligner_contract.py) and for all items when VAD finds no
    speech. Raises HTTPException(400) for contract violations.

    分词与 generate 均固定使用 _ALIGNER_TOKENIZE_LANGUAGE（中英混合规则），
    客户端传入的 language 对对齐分词无效。
    """
    from mlx_audio.server import sanitize_for_json

    # generate 内部同样以 language 选择分词规则，必须与分词调用保持一致
    gen_kwargs["language"] = _ALIGNER_TOKENIZE_LANGUAGE

    words = stt_model.aligner_processor.encode_timestamp(
        text or "", _ALIGNER_TOKENIZE_LANGUAGE
    )[0]
    if not words:
        raise HTTPException(
            status_code=400,
            detail="text is required for forced-aligner models and must contain at least one alignable token",
        )

    wav = await asyncio.to_thread(_decode_aligner_audio, tmp_path)
    if len(wav) > int(_ALIGNER_MAX_DURATION_SEC * _ALIGNER_SAMPLE_RATE):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Audio exceeds forced-aligner limit of {int(_ALIGNER_MAX_DURATION_SEC)}s; "
                "split into <=300s windows at ASR segment boundaries"
            ),
        )

    if not await asyncio.to_thread(has_speech, wav):
        payload = {
            "items": [
                {"text": w, "start_time": None, "end_time": None} for w in words
            ]
        }
    else:
        await _acquire_gpu_or_503()
        try:
            result = await asyncio.to_thread(stt_model.generate, wav, **gen_kwargs)
        finally:
            _get_gpu_lock().release()
        payload = sanitize_for_json(result)

    content = json.dumps(payload) + "\n"
    response = Response(content=content, media_type="application/x-ndjson")
    response.background = BackgroundTask(_safe_remove, tmp_path)
    return response


# ── Route setup ──────────────────────────────────────────────────────────

def setup(app: FastAPI):
    """Replace /v1/audio/transcriptions route with direct-to-model wrapper.

    Must be called AFTER patches.apply_all() and BEFORE uvicorn.run().
    """
    # 1. Find the original handler (for signature validation + route removal)
    original_handler = None
    route_index = None
    for i, route in enumerate(app.routes):
        if hasattr(route, "path") and route.path == "/v1/audio/transcriptions":
            if hasattr(route, "endpoint"):
                original_handler = route.endpoint
                route_index = i
                break

    if original_handler is None:
        logger.error("Cannot find /v1/audio/transcriptions route — diarization disabled")
        return

    # 2. Startup signature validation (detect upstream API drift)
    orig_sig = inspect.signature(original_handler)
    orig_params = set(orig_sig.parameters.keys())
    missing = _EXPECTED_ORIGINAL_PARAMS - orig_params
    extra = orig_params - _EXPECTED_ORIGINAL_PARAMS
    if missing:
        logger.warning(
            "Upstream handler REMOVED params %s — wrapper may be stale. "
            "Update server_diarize.py to match upstream.", missing
        )
    if extra:
        logger.warning(
            "Upstream handler ADDED params %s — these params won't be forwarded "
            "to generate(). Update server_diarize.py to match upstream.", extra
        )

    # 3. Remove old route (prevent it from receiving requests)
    app.routes.pop(route_index)

    # 4. Register new direct-to-model handler
    @app.post("/v1/audio/transcriptions")
    async def wrapped_transcriptions(
        file: UploadFile = File(...),
        model: str = Form(...),
        language: Optional[str] = Form(None),
        verbose: bool = Form(False),
        max_tokens: int = Form(8192),
        chunk_duration: float = Form(30.0),
        frame_threshold: int = Form(25),
        stream: bool = Form(False),
        context: Optional[str] = Form(None),
        prefill_step_size: int = Form(2048),
        text: Optional[str] = Form(None),
        # ── Diarization params ──
        diarize: str = Form("false"),
        num_speakers: Optional[int] = Form(None),
        min_speakers: Optional[int] = Form(None),
        max_speakers: Optional[int] = Form(None),
    ):
        """Transcribe audio, optionally with speaker diarization.

        Spools upload to tempfile → single model.generate(path) decode.
        No re-encoding, no double-decode.
        """
        from mlx_audio.server import model_provider, sanitize_for_json

        want_diarize = diarize.lower() in ("true", "1")

        if want_diarize and stream:
            raise HTTPException(
                status_code=400,
                detail="diarize=true is incompatible with stream=true",
            )

        # Spool upload to tempfile (async chunked + size limit)
        tmp_path, file_size = await _spool_to_tempfile(file, _MAX_UPLOAD_BYTES)

        try:
            stt_model = await _load_model_or_503(model_provider, model)

            is_aligner = _is_forced_aligner(stt_model)
            if is_aligner:
                if want_diarize:
                    raise HTTPException(
                        status_code=400,
                        detail="diarize=true is not supported for forced-aligner models",
                    )
                if stream:
                    raise HTTPException(
                        status_code=400,
                        detail="stream=true is not supported for forced-aligner models; use stream=false",
                    )

            # Build generate() kwargs from Form params (dynamic signature filter)
            form_params = dict(
                language=language, verbose=verbose, max_tokens=max_tokens,
                chunk_duration=chunk_duration, frame_threshold=frame_threshold,
                stream=stream, context=context, prefill_step_size=prefill_step_size,
                text=text,
            )
            gen_kwargs = _build_gen_kwargs(stt_model, form_params)

            if is_aligner:
                return await _handle_aligner_request(
                    stt_model, tmp_path, text, gen_kwargs
                )

            if not want_diarize:
                # ── Non-diarize path ──
                if stream:
                    # stream=true: worker thread owns the GPU lock and tmp_path
                    # (see _stream_ndjson); 503 is still raised here, before headers.
                    lines = await _stream_ndjson(stt_model, tmp_path, gen_kwargs)
                    return StreamingResponse(lines, media_type="application/x-ndjson")
                else:
                    # stream=false: GPU work in thread, lock held for duration
                    await _acquire_gpu_or_503()
                    try:
                        result = await asyncio.to_thread(
                            stt_model.generate, tmp_path, **gen_kwargs
                        )
                    finally:
                        _get_gpu_lock().release()

                    content = json.dumps(sanitize_for_json(result)) + "\n"
                    response = Response(
                        content=content, media_type="application/x-ndjson"
                    )
                    response.background = BackgroundTask(_safe_remove, tmp_path)
                    return response

            else:
                # ── Diarize path (stream already rejected above) ──
                # ASR phase: single decode via generate()
                asr_kwargs = {k: v for k, v in gen_kwargs.items() if k != "stream"}
                await _acquire_gpu_or_503()
                try:
                    result = await asyncio.to_thread(
                        stt_model.generate, tmp_path, **asr_kwargs
                    )
                finally:
                    _get_gpu_lock().release()

                asr_result = sanitize_for_json(result)

                # Diarize phase: timeout → graceful ASR-only fallback (not 503)
                try:
                    await _acquire_gpu_or_timeout()
                    try:
                        speaker_timeline = await asyncio.to_thread(
                            lambda: _diarizer.diarize(
                                tmp_path,
                                num_speakers=num_speakers,
                                min_speakers=min_speakers,
                                max_speakers=max_speakers,
                            )
                        )
                    finally:
                        _get_gpu_lock().release()

                    enriched = assign_speakers(asr_result, speaker_timeline)
                    return JSONResponse(enriched)

                except Exception as exc:
                    # Graceful degradation: ASR result + diarization error
                    logger.exception("Diarization failed, returning ASR-only result")
                    asr_result["diarization_error"] = str(exc)
                    return JSONResponse(asr_result)

                finally:
                    _safe_remove(tmp_path)

        except HTTPException:
            _safe_remove(tmp_path)
            raise
        except Exception as exc:
            _safe_remove(tmp_path)
            if _is_audio_decode_error(exc):
                raise HTTPException(
                    status_code=422,
                    detail=f"Audio decode failed: {exc}",
                ) from exc
            raise

    logger.info("Diarization endpoint registered at /v1/audio/transcriptions")
