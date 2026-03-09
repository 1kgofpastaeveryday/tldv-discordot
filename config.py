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
GUILD_ID = int(os.getenv("GUILD_ID", "0"))
KATALA_BOT_ID = int(os.getenv("KATALA_BOT_ID", "0"))
