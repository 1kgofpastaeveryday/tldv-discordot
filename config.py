import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _default_whisper_device() -> str:
    if sys.platform == "win32":
        return "cuda"
    return "cpu"


def _default_compute_type(device: str) -> str:
    if device == "cuda":
        return "float16"
    return "int8"


DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")

# Whisper settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", _default_whisper_device())
WHISPER_COMPUTE_TYPE = os.getenv(
    "WHISPER_COMPUTE_TYPE",
    _default_compute_type(WHISPER_DEVICE),
)
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ja")  # None for auto-detect

# Recording settings
RECORDINGS_DIR = os.getenv("RECORDINGS_DIR", "recordings")

# Discord settings
GUILD_ID = _env_int("GUILD_ID", 651429181011394602)
KATALA_BOT_ID = _env_int("KATALA_BOT_ID", 1467001806197358602)

# Output mode default: "katala" (send to Katala bot) or "personal" (transcript file only)
OUTPUT_MODE = os.getenv("OUTPUT_MODE", "katala")


def get_guild_setting(guild_id: int, key: str):
    """Return per-guild override if set, else global default.

    Only keys in the explicit allowlist below can be resolved; any other key
    raises KeyError instead of falling through to globals() (which would expose
    secrets like DISCORD_BOT_TOKEN).
    """
    _defaults = {
        "output_mode": OUTPUT_MODE,
        "katala_bot_id": KATALA_BOT_ID,
    }
    if key not in _defaults:
        raise KeyError(f"Unknown guild setting: {key!r}")
    import storage  # deferred to avoid circular import at module load time

    val = storage.get_guild_config(guild_id).get(key)
    if val is not None:
        return val
    return _defaults[key]
