import os
from dotenv import load_dotenv

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
if not DISCORD_BOT_TOKEN:
    raise RuntimeError("DISCORD_BOT_TOKEN is not set in .env")

# Whisper settings
WHISPER_MODEL = "large-v3-turbo"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_LANGUAGE = "ja"  # None for auto-detect

# Recording settings
RECORDINGS_DIR = "recordings"

# Discord settings
GUILD_ID = int(os.getenv("GUILD_ID", "0"))
KATALA_BOT_ID = int(os.getenv("KATALA_BOT_ID", "0"))
if GUILD_ID == 0:
    raise RuntimeError("GUILD_ID is not set in .env")
