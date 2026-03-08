import os
import sys

# Add NVIDIA cuBLAS DLL path before importing CTranslate2/faster-whisper
_cublas_dir = os.path.join(
    sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "bin"
)
if os.path.isdir(_cublas_dir):
    os.add_dll_directory(_cublas_dir)
    os.environ["PATH"] = _cublas_dir + os.pathsep + os.environ.get("PATH", "")

from faster_whisper import WhisperModel
import config
import logging

log = logging.getLogger("tldv")

_model = None


def get_model() -> WhisperModel:
    """Get the Whisper model (loads on first call)."""
    global _model
    if _model is None:
        log.info("Loading Whisper model: %s on %s...", config.WHISPER_MODEL, config.WHISPER_DEVICE)
        _model = WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
        log.info("Whisper model loaded.")
    return _model


# Known Whisper hallucination phrases that appear on silence/noise segments
_HALLUCINATION_PATTERNS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "Thanks for watching",
    "Thank you for watching",
}


def transcribe(audio_path: str, initial_prompt: str = "") -> list[dict]:
    """Transcribe an audio file and return segments with timestamps.

    Returns a list of dicts: [{"start": float, "end": float, "text": str}, ...]
    """
    model = get_model()
    segments, info = model.transcribe(
        audio_path,
        language=config.WHISPER_LANGUAGE,
        beam_size=5,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt or None,
        vad_filter=False,
        no_speech_threshold=0.6,
    )

    results = []
    for seg in segments:
        text = seg.text.strip()
        # Strip punctuation for hallucination check
        clean = text.rstrip("。、.!！?？…")
        if clean in _HALLUCINATION_PATTERNS:
            continue
        if seg.no_speech_prob > 0.5:
            continue
        results.append({
            "start": seg.start,
            "end": seg.end,
            "text": text,
        })
    return results
