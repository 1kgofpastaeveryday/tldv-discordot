# tldv-discordot Design Document

## Overview

Discord voice channel recorder bot. Joins a VC, records per-user audio, transcribes incrementally via Whisper (faster-whisper, GPU), and optionally sends summaries to Katala bot.

## Architecture

```
[Discord VC Audio Stream]
    │
    ▼
MultiUserWaveSink.write()           ← called per-packet from voice_recv thread
    │
    ├──▶ [WAV files on disk]        ← full recording per user (continuous)
    │
    ├──▶ [In-memory PCM buffers]    ← per-user bytearray, grows during call
    │         │
    │         └──▶ VAD (RMS-based)  ← detects utterance boundaries
    │                   │
    │                   ▼
    │         get_new_chunk_files()  ← exports completed utterances as temp WAVs
    │                   │
    │                   ▼  (background task, every 2s polling)
    │         transcriber.transcribe(chunk)
    │                   │
    │                   ▼
    │         LiveTranscriptBuffer  ← append-only, in-memory, thread-safe
    │                   │
    │                   ├──▶ Console log (new segments as they arrive)
    │                   ├──▶ /tldv-show reads from this buffer
    │                   └──▶ /tldv-send reads from this buffer
    │
    └──▶ [DAVE E2EE decryption]     ← monkey-patched into voice_recv reader
```

## Files

| File | Responsibility |
|------|---------------|
| `bot.py` | Discord bot, slash commands, session lifecycle, Whisper prompt building |
| `recorder.py` | Voice capture (DAVE patch, WAV sink, PCM buffers, VAD, live transcript buffer, session state) |
| `transcriber.py` | Whisper model loading + transcription, hallucination filtering |
| `storage.py` | Session metadata persistence (JSON file, 3-day retention) |
| `config.py` | Environment variables (.env) and constants |

## Commands

| Command | Action |
|---------|--------|
| `/tldv-join` | Connect to VC, start recording + live transcription |
| `/tldv-leave` | Stop recording, flush remaining speech, transcribe, disconnect |
| `/tldv-send` | Send current live transcript to Katala, clear buffer, cut segment (recording continues) |
| `/tldv-send [num]` | Send stored transcript from log to Katala |
| `/tldv-show` | Preview current live transcript (non-destructive, no cut) |
| `/tldv-show [num]` | Display stored transcript from log |
| `/tldv-log` | List unsent transcripts (last 3 days) |
| `/tldv-delete [num]` | Delete a transcript by log number |
| `/delete-all-tldv-log` | Delete all unsent transcripts for this guild |
| `!leave` | Text command fallback for `/tldv-leave` |

## Session Lifecycle

```
/tldv-join
    │
    ▼
RecordingSession created
    │  ← DAVE patch applied to voice_recv reader
    │  ← _live_transcribe_loop started as background asyncio task
    │
    │  ┌─── _live_transcribe_loop (every 2s) ──────────┐
    │  │  get_new_chunk_files()                         │
    │  │    → only returns chunks for completed         │
    │  │      utterances (silence > 1.5s)               │
    │  │  transcribe each chunk via asyncio.to_thread   │
    │  │  append results to LiveTranscriptBuffer        │
    │  │  log new segments to console                   │
    │  └────────────────────────────────────────────────┘
    │
    ├──── /tldv-show ──────▶ read live buffer → display as txt file
    │     (no side effects)    falls back to peek+transcribe if buffer empty
    │
    ├──── /tldv-send ──────▶ read live buffer → send to Katala
    │     (recording continues)  save to storage, mark sent, clear buffer, cut segment
    │                            falls back to cut+transcribe if buffer empty
    │
    ├──── on_message ──────▶ text chat captured into live buffer as "💬 User: text"
    │     (during recording)
    │
    ▼
/tldv-leave  OR  silence timeout (60min)  OR  all users left VC
    │
    ▼
flush_live_transcript()  ← transcribe any in-progress speech
stop()                   ← cancel live task, close WAV writers
disconnect from VC
transcribe full WAV files (batch)  ← fallback for completeness
save transcript + metadata to storage
cleanup segment directories
```

## Segment Model

Each `cut()` or `stop()` creates a segment on disk:

```
recordings/
  {guild_id}/
    session_{timestamp}/
      segment_0/                    ← first segment (join → first cut)
        user_123.wav
        user_456.wav
      segment_1/                    ← second segment (after first cut)
        user_123.wav
      transcript_cut_1741234567.txt
      transcript_final_1741234999.txt
```

`cut()` stops the current sink, closes WAV writers, creates a new segment directory, and restarts recording with a fresh sink. The DAVE patch is re-applied to the new reader.

## Live Transcription Pipeline

### Utterance-Based Chunking (VAD)

Instead of fixed-interval chunking, audio is chunked based on speech activity:

1. `MultiUserWaveSink.write()` receives PCM packets from voice_recv thread
2. RMS is calculated per packet; threshold = 300 (16-bit PCM scale)
3. When RMS exceeds threshold → user marked as speaking
4. When silence exceeds 1.5s → user marked as stopped; `_utterance_end` set to current buffer position
5. `_live_transcribe_loop` polls `get_new_chunk_files()` every 2s
6. `get_new_chunk_files()` exports completed utterances as temp WAV files
7. Chunks below RMS threshold or shorter than ~0.5s are discarded (noise filter)

### LiveTranscriptBuffer

```python
class LiveTranscriptBuffer:
    """Append-only transcript that grows during a call. Thread-safe."""
    segments: list[dict]    # [{"start": float, "end": float, "user": str, "text": str}]

    def append(self, new_segments)  # add + sort by start time
    def get_text(self) -> str       # formatted "[MM:SS] User: text"
    def get_participants() -> list  # unique speaker names
    def clear()                     # reset for next segment
    def __len__()                   # number of segments
```

Timestamps in segments are relative to session start: `chunk_wall_time - session.start_time`.

### Whisper Configuration

- Model: `large-v3-turbo` (CTranslate2 via faster-whisper)
- Device: CUDA, float16
- Language: Japanese (hardcoded)
- `condition_on_previous_text=False` — prevents hallucination loops on short chunks
- `vad_filter=False` — upstream VAD handles chunking instead
- `no_speech_threshold=0.6`
- `initial_prompt` — built from VC member display names + domain vocabulary hints (capped at 250 chars)
- Known hallucination phrases are filtered post-transcription (e.g., "ご視聴ありがとうございました")

## DAVE E2EE Decryption

Discord's DAVE (Discord Audio Video Encryption) adds an E2EE layer on top of the standard transport encryption (xsalsa/aead). The voice_recv extension handles transport decryption but not DAVE.

`_patch_reader_for_dave()` monkey-patches the AudioReader's socket callback to insert DAVE decryption between transport decryption and Opus decoding. This depends on private APIs:
- `voice_client._connection`
- `voice_client._reader`
- `voice_client._ssrc_to_id`
- `voice_client._get_id_from_ssrc`
- `dave_session.decrypt()`

Uses the `davey` library for DAVE protocol handling.

**Fragility**: Any discord.py or voice_recv update can silently break this. The patch logs diagnostics for the first 5 packets only.

## Storage

`sessions.json` in `recordings/` directory. Each entry:

```json
{
  "id": "uuid",
  "guild_id": 123,
  "channel_name": "General",
  "text_channel_id": 456,
  "transcript_path": "recordings/123/session_.../transcript_final_....txt",
  "start_time": 1741234567.0,
  "end_time": 1741234999.0,
  "participants": ["Alice", "Bob"],
  "sent": false
}
```

- Atomic writes via `os.replace` (temp file → rename)
- 3-day retention; `cleanup_old()` deletes expired sessions + their files
- `_delete_session_files()` walks up from transcript path to find and remove the `session_*` directory

## Known Issues and Limitations

### Confirmed Bugs (see CODE_REVIEW.md for details)

1. **`/tldv-send` live path crashes** — `wav_files` referenced before assignment after the live/fallback branch split (`bot.py:546`)
2. **PCM buffers grow unbounded** — `_pcm_buffers` only appends, never trims; ~11 MB/min/user (`recorder.py:196`)
3. **Concurrent Whisper calls** — `_live_transcribe_loop` not properly cancelled before `flush_live_transcript`; `WhisperModel` is not thread-safe (`recorder.py:566`, `bot.py:159`)
4. **Storage race condition** — no lock on JSON read-modify-write; concurrent async operations can lose data (`storage.py`)
5. **`mark_sent` fragile indexing** — uses tail of unsent list instead of returned UUID (`bot.py:536`)

### Architectural Limitations

- **DAVE patch fragility** — depends on private discord.py internals; may break on library updates
- **Single-guild design** — `config.GUILD_ID` is a single value; slash commands synced to one guild only
- **No Whisper concurrency guard** — no `asyncio.Lock` preventing simultaneous GPU inference calls
- **Timestamp drift** — after `cut()`, `segment_start_time` diverges from `start_time`; live transcript timestamps use session-relative origin but storage uses segment-relative start
- **Peek causes duplicates** — `peek_files()` doesn't advance `_transcribed_offset`, so live transcription re-processes overlapping audio
- **Speech loss on quick stop** — `cut()` creates a new sink; speech buffered in the old sink but not yet silence-timed-out is lost if session is immediately stopped
