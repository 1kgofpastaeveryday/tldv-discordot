import os
from dotenv import load_dotenv

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
if not DISCORD_BOT_TOKEN:
    raise RuntimeError("DISCORD_BOT_TOKEN is not set in .env")

# Whisper settings
WHISPER_MODEL = r"D:\working\livenlm\models\kotoba-whisper-v2.2-ct2"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_LANGUAGE = "ja"

# Recording settings
RECORDINGS_DIR = "recordings"

# Discord settings
KATALA_BOT_ID = int(os.getenv("KATALA_BOT_ID", "0"))

# Output mode default: "katala" (send to Katala bot) or "personal" (transcript file only)
OUTPUT_MODE = os.getenv("OUTPUT_MODE", "katala")


def get_guild_setting(guild_id: int, key: str):
    """Return per-guild override if set, else global default.

    Only keys in the explicit allowlist below can be resolved; any other key
    raises KeyError instead of falling through to globals() (which would expose
    secrets like DISCORD_BOT_TOKEN).
    """
    # Explicit allowlist — do NOT use globals() here.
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
