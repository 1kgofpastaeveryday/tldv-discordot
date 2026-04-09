import os
import sys

# Add NVIDIA cuBLAS DLL path before importing CTranslate2/faster-whisper
_cublas_dir = os.path.join(
    sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "bin"
)
if os.path.isdir(_cublas_dir):
    os.add_dll_directory(_cublas_dir)
    os.environ["PATH"] = _cublas_dir + os.pathsep + os.environ.get("PATH", "")

import threading

from faster_whisper import WhisperModel
import config
import logging

log = logging.getLogger("tldv")

_model = None
_model_lock = threading.Lock()
# CTranslate2 GPU context is not thread-safe: serialise all inference calls.
_transcribe_lock = threading.Lock()


def get_model() -> WhisperModel:
    """Get the Whisper model (loads on first call)."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                log.info("Loading Whisper model: %s on %s...", config.WHISPER_MODEL, config.WHISPER_DEVICE)
                _model = WhisperModel(
                    config.WHISPER_MODEL,
                    device=config.WHISPER_DEVICE,
                    compute_type=config.WHISPER_COMPUTE_TYPE,
                )
                log.info("Whisper model loaded.")
    return _model


# Known hallucination phrases for kotoba-whisper-v2.2.
# (large-v3-turbo emitted "Thanks for watching"-style phrases;
#  kotoba's failure mode is repetition loops, caught below.)
_HALLUCINATION_PATTERNS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "Thanks for watching",
    "Thank you for watching",
}

_MAX_SEGMENT_CHARS = 200  # kotoba repetition loops produce very long segments


def transcribe(audio_path: str, initial_prompt: str = "") -> list[dict]:
    """Transcribe an audio file and return segments with timestamps.

    Returns a list of dicts: [{"start": float, "end": float, "text": str}, ...]
    """
    model = get_model()
    # Kotoba-whisper v2.2 needs a Japanese filler-word prompt to suppress
    # repetition loops (its primary failure mode vs. large-v3-turbo's
    # "Thanks for watching" style hallucinations).
    kotoba_primer = "っちゅう、っていう、っちゅうお話、っていうことで、っていうか、やっぱり、なんか、みたいな、みんな、ほんとに。"
    combined_prompt = f"{kotoba_primer} {initial_prompt}".strip() if initial_prompt else kotoba_primer

    with _transcribe_lock:
        segments_iter, info = model.transcribe(
            audio_path,
            language=config.WHISPER_LANGUAGE,
            beam_size=5,
            best_of=1,
            condition_on_previous_text=False,
            initial_prompt=combined_prompt,
            vad_filter=False,
            no_speech_threshold=0.6,
            temperature=0.0,
        )
        # Materialise segments inside the lock: faster-whisper returns a lazy
        # generator backed by the GPU context — iterating outside would allow
        # another thread to acquire the lock and start a second inference while
        # the first generator is still consuming GPU resources.
        segments = list(segments_iter)

    results = []
    for seg in segments:
        text = seg.text.strip()
        # Strip punctuation for hallucination check
        clean = text.rstrip("。、.!！?？…")
        if clean in _HALLUCINATION_PATTERNS:
            continue
        if seg.no_speech_prob > 0.5:
            continue
        # Kotoba repetition loop: segment is abnormally long
        if len(text) > _MAX_SEGMENT_CHARS:
            continue
        results.append({
            "start": seg.start,
            "end": seg.end,
            "text": text,
        })
    return results
