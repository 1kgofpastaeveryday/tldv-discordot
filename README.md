# tldv-discordot

Discord voice channel recording & transcription bot. Joins a voice channel, records per-user audio, transcribes with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), and sends formatted transcripts to a summary bot.

## Features

- Per-user audio recording with DAVE E2EE decryption support
- Live transcription during calls (utterance-based chunking with VAD)
- Automatic silence timeout and auto-disconnect when all users leave
- Session log management with 3-day retention
- Slash commands for recording control, transcript preview, and sending

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA (for Whisper inference)
- Discord bot token with Voice and Message Content intents

## Setup

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   # or
   .venv\Scripts\activate     # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your values:
   ```bash
   cp .env.example .env
   ```

4. Run the bot:
   ```bash
   python bot.py
   ```
   On Windows, you can also use `start.bat`.

## Commands

| Command | Description |
|---------|-------------|
| `/tldv-join` | Join your voice channel and start recording |
| `/tldv-leave` | Stop recording and disconnect |
| `/tldv-send` | Send current transcript to summary bot (recording continues) |
| `/tldv-send [num]` | Send a past transcript by log number |
| `/tldv-show` | Preview current transcript without sending |
| `/tldv-show [num]` | Preview a past transcript by log number |
| `/tldv-log` | List unsent transcripts (last 3 days) |
| `/tldv-delete [num]` | Delete a transcript by log number |
| `/delete-all-tldv-log` | Delete all unsent transcripts |
| `!leave` | Text command fallback for `/tldv-leave` |

## Architecture

```
Discord VC ──▶ RecordingSession ──▶ Whisper ASR ──▶ Storage (JSON)
                 + DAVE decrypt      (GPU, live)
```

- **bot.py** — Discord bot, slash commands, session lifecycle
- **recorder.py** — Voice capture, DAVE patch, WAV sink, live transcript buffer
- **transcriber.py** — Whisper model loading and transcription
- **storage.py** — Session metadata persistence
- **config.py** — Environment variables and constants

## License

MIT
