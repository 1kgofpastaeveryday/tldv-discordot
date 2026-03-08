import os
from dotenv import load_dotenv

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")

# Whisper settings
WHISPER_MODEL = "large-v3-turbo"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_LANGUAGE = "ja"  # None for auto-detect

# Recording settings
RECORDINGS_DIR = "recordings"

# Discord settings
GUILD_ID = GUILD_ID_PLACEHOLDER
KATALA_BOT_ID = KATALA_BOT_ID_PLACEHOLDER
