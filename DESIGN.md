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
    │  │    → reads completed utterances and sustained  │
    │  │      30-second chunks from the WAV files       │
    │  │  transcribe each chunk via asyncio.to_thread   │
    │  │  append results to LiveTranscriptBuffer        │
    │  │  log new segments to console                   │
    │  └────────────────────────────────────────────────┘
    │
    ├──── /tldv-show ──────▶ read live buffer → display as txt file
    │     (no side effects)    falls back to peek+transcribe if buffer empty
    │
    ├──── /tldv-send ──────▶ finish live inference → cut the segment
    │     (recording continues)  save transcript → send to Katala → mark its UUID sent
    │                            transcribe the cut WAVs when the live buffer is empty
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
      transcript_final_1741234999.txt
    session_cut_{unique_id}/       ← one cut's separately managed transcript
      transcript_cut.txt
```

`cut()` stops the current sink, closes WAV writers, creates a new segment directory, and restarts recording with a fresh sink. The DAVE patch is re-applied to the new reader.

`cut()` returns the previous segment's start and end wall-clock times and sets `segment_start_time` for the new sink. `/tldv-send` stores those times with the transcript and formats live offsets from the exported segment's start. The WAV fallback reports sample offsets within each speaker's WAV. `/tldv-show` displays session-relative offsets when it uses the live buffer.

## Live Transcription Pipeline

### Utterance-Based Chunking (VAD)

Instead of fixed-interval chunking, audio is chunked based on speech activity:

1. `MultiUserWaveSink.write()` receives PCM packets from voice_recv thread
2. RMS is calculated per packet; threshold = 300 (16-bit PCM scale)
3. When RMS exceeds threshold → user marked as speaking
4. When silence exceeds 1.5s → user marked as stopped; `_utterance_end` set to the current WAV frame
5. `_live_transcribe_loop` polls `get_new_chunk_files()` every 2s
6. `get_new_chunk_files()` exports pending WAV ranges. A completed utterance or 30 seconds of pending audio is eligible for export.
7. Live inference skips low-energy chunks. It also skips chunks shorter than one second unless they end at a gap in packet delivery. Forced flush exports pending audio of any length, and the full recorded WAV remains available for batch transcription and preview.

The sink keeps frame positions and timing for each user. Live chunks, previews, and flushes copy WAV frames in bounded blocks, even when a user records for a long time without a speech pause. A gap in packet delivery starts a new timing anchor so recorded speech keeps its wall-clock position.

### LiveTranscriptBuffer

```python
class LiveTranscriptBuffer:
    """Append-only transcript that grows during a call. Thread-safe."""
    segments: list[dict]    # [{"start": float, "end": float, "user": str, "text": str}]

    def append(self, new_segments)  # add + sort by start time
    def get_text(self, origin=0.0) -> str  # formatted offsets from origin within the session
    def get_participants() -> list  # unique speaker names
    def clear()                     # reset for next segment
    def __len__()                   # number of segments
```

The live buffer stores offsets from the session start. For a cut transcript, the formatter subtracts `segment_start_time - session.start_time` using the segment being exported. The per-session lock lets an in-progress live chunk finish before a mid-session flush. The Whisper inference lock covers the model call and iteration over its results across sessions.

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

### Audio dependency updates

When changing `discord.py`, `discord-ext-voice-recv`, or `davey`, record the candidate versions and run these checks with consenting speakers in a test voice channel before deploying the update:

- Join a DAVE-enabled channel with `/tldv-join` and verify that each speaker has both non-silent audio and readable live text.
- Have a participant leave and rejoin. Verify that recording continues after the DAVE session changes and inspect the log for persistent SSRC or decryption drops.
- Run `/tldv-send`, speak again, and run `/tldv-leave`. Verify speech from both segments, the saved transcript, and the absence of reader or Opus errors.
- Keep the last verified dependency set available for rollback. Revisit the patch when `voice_recv` exposes documented DAVE receive support.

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
- One in-process lock protects session file reads and read-modify-write operations.
- `/tldv-send` adds the transcript as unsent before delivery, then marks the UUID returned by `add_session()` as sent. If delivery fails, `/tldv-log` lists the transcript for retry. Each cut has its own directory so deleting a cut preserves other transcripts and the active recording.
- 3-day retention; `cleanup_old()` deletes expired sessions + their files
- `_delete_session_files()` walks up from transcript path to find and remove the `session_*` directory

## Known Issues and Limitations

- Voice receive relies on private APIs. Follow the audio dependency checks above on each upgrade. [Issue #6](https://github.com/1kgofpastaeveryday/tldv-discordot/issues/6)

When a pull request resolves a reviewed issue, update this section with the current behavior or remove the resolved item in the same change. [CODE_REVIEW.md](CODE_REVIEW.md) describes the historical review at its listed commit.
