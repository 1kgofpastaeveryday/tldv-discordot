# tldv-discordot Design Document

## Current State (as-is)

### Overview

Discord voice channel recorder bot. Joins a VC, records per-user audio, transcribes via Whisper, and optionally sends summaries to Katala bot.

### Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌──────────────┐     ┌───────────┐
│  Discord VC │────▶│ RecordingSession  │────▶│  Whisper ASR  │────▶│  storage   │
│  (voice)    │     │  + DAVE decrypt   │     │ (batch, GPU)  │     │  (JSON)    │
└─────────────┘     └──────────────────┘     └──────────────┘     └───────────┘
                           │                         │
                    per-user WAV files         transcript text
                    (disk, continuous)         (on cut/stop only)
```

### Files

| File | Responsibility |
|------|---------------|
| `bot.py` | Discord bot, slash commands, session lifecycle |
| `recorder.py` | Voice capture (DAVE patch, WAV sink, session state) |
| `transcriber.py` | Whisper model loading + transcription |
| `storage.py` | Session metadata persistence (JSON file) |
| `config.py` | Environment and constants |

### Data Flow

```
[VC Audio Stream]
    │
    ▼
MultiUserWaveSink.write()        ← called per-packet, per-user
    │                               writes raw PCM to per-user WAV files
    ▼
[WAV files on disk]              ← recordings/{guild}/{session}/segment_N/user_{id}.wav
    │
    │  (triggered by cut() or stop())
    ▼
transcriber.transcribe()         ← batch process: entire WAV → segments
    │
    ▼
build_transcript()               ← format as "[MM:SS] User: text"
    │
    ▼
storage.add_session()            ← save metadata + transcript path to sessions.json
```

### Commands

| Command | Trigger | Action |
|---------|---------|--------|
| `/tldv-join` | User in VC | Connect to VC, start recording |
| `/tldv-leave` | Any time | Stop recording, transcribe, disconnect |
| `/tldv-send` | No arg | Cut current segment → transcribe → send to Katala |
| `/tldv-send [num]` | With arg | Send stored transcript from log to Katala |
| `/tldv-show` | No arg | Cut current segment → transcribe → display in chat |
| `/tldv-show [num]` | With arg | Display stored transcript from log |
| `/tldv-log` | Any time | List unsent transcripts (last 3 days) |
| `!leave` | Text fallback | Same as `/tldv-leave` |

### Session Lifecycle

```
/tldv-join
    │
    ▼
RecordingSession created
    │  ← audio packets flowing, WAV files growing
    │
    ├──── /tldv-send (no arg) ─────▶ cut() → transcribe → Katala
    │     (recording continues)         creates new segment, restarts sink
    │
    ├──── /tldv-show (no arg) ─────▶ cut() → transcribe → display
    │     (recording continues)         creates new segment, restarts sink
    │
    ▼
/tldv-leave  OR  silence timeout  OR  all users left
    │
    ▼
stop() → transcribe → storage → disconnect
```

### Segment Model

Each `cut()` or `stop()` creates a segment:
- Flushes current WAV files
- Creates a new segment directory
- Restarts the audio sink for the next segment
- Each segment is independently transcribed

```
recordings/
  {guild_id}/
    session_{timestamp}/
      segment_0/          ← first segment (from join until first cut)
        user_123.wav
        user_456.wav
      segment_1/          ← second segment (after first cut)
        user_123.wav
      transcript_cut_1741234567.txt
      transcript_final_1741234999.txt
```

---

## Problems in Current Design

### 1. No live transcript — "fire and forget" until cut/stop

Audio is recorded continuously but transcription only happens when explicitly triggered.
There is no way to see what's being said during a call without cutting a segment.

**Impact**: No real-time observability. Operator can't see if recording is working until they run `/tldv-show`.

### 2. Three separate transcript paths that don't share state

- `/tldv-send` (no arg): `cut() → transcribe → send to Katala + save`
- `/tldv-show` (no arg): `cut() → transcribe → display + save`
- `finalize_session`: `stop() → transcribe → save`

Each creates its own segment + transcription. If user runs `/tldv-show` then `/tldv-send`, they get two separate cuts — not the same transcript shown and then sent.

**Impact**: Confusing UX. "Show then send" workflow requires two separate transcriptions of different audio chunks.

### 3. VAD code added but disconnected from transcription

`MultiUserWaveSink` has RMS-based voice activity detection that logs start/stop speaking.
This doesn't feed into any transcript pipeline — it's purely console noise.

### 4. DAVE monkey-patch is fragile

`_patch_reader_for_dave()` replaces internal discord.py socket listeners.
Depends on private APIs (`_connection`, `_reader`, `_ssrc_to_id`, `_get_id_from_ssrc`).
Any discord.py update can silently break this.

### 5. Slash command deregistration bug (unresolved)

After joining VC, slash commands sometimes disappear from Discord entirely.
Root cause not confirmed. Diagnostic code accidentally masked the issue.
Workaround: `!leave` text command as fallback.

---

## Proposed Architecture (to-be)

### Core Change: Live Transcript Buffer

Instead of "record WAV → cut → batch transcribe", maintain a **rolling transcript buffer** that is incrementally updated during the call.

```
[VC Audio Stream]
    │
    ▼
MultiUserWaveSink.write()
    │
    ├──▶ [WAV files]          ← full recording (unchanged)
    │
    └──▶ [Chunk accumulator]  ← per-user, ~30s rolling chunks
              │
              ▼  (background task, every ~30s)
         transcriber.transcribe(chunk)
              │
              ▼
         LiveTranscriptBuffer   ← append-only, in-memory
              │
              ├──▶ Console output (new segments only)
              ├──▶ /tldv-show reads from this buffer
              └──▶ /tldv-send reads from this buffer
```

### LiveTranscriptBuffer

```python
class LiveTranscriptBuffer:
    """Append-only transcript that grows during a call."""
    segments: list[dict]         # [{"start": float, "end": float, "user": str, "text": str}]
    last_flush_time: float       # timestamp of last transcription

    def append(self, new_segments: list[dict])
    def get_text(self, since: float = 0) -> str    # formatted transcript
    def get_all_text(self) -> str                   # full transcript
    def save(self, path: str)                       # persist to file
```

### Revised Command Behavior

| Command | New Behavior |
|---------|-------------|
| `/tldv-show` (no arg) | Show current live buffer content (no cut needed) |
| `/tldv-show [num]` | Show stored transcript from log (unchanged) |
| `/tldv-send` (no arg) | Send current live buffer to Katala, mark as sent, reset buffer |
| `/tldv-send [num]` | Send stored transcript (unchanged) |
| `/tldv-leave` | Flush final chunk, save full transcript, disconnect |

### Key Differences

1. **`/tldv-show` no longer cuts the recording** — it reads from the live buffer
2. **`/tldv-send` reads the same buffer** — "show then send" shows and sends the same text
3. **Console gets incremental updates** — new transcript lines printed as they're recognized
4. **`cut()` is eliminated for user-facing commands** — only used internally by the periodic transcription task

### Revised Session Lifecycle

```
/tldv-join
    │
    ▼
RecordingSession created
    │
    │  ┌─── background task (every ~30s) ───┐
    │  │  read new audio chunks              │
    │  │  transcribe                         │
    │  │  append to LiveTranscriptBuffer     │
    │  │  print new lines to console         │
    │  └─────────────────────────────────────┘
    │
    ├──── /tldv-show ──────▶ read buffer → display (no side effects)
    │
    ├──── /tldv-send ──────▶ read buffer → send to Katala
    │                        save to storage, mark sent, reset buffer
    │
    ▼
/tldv-leave
    │
    ▼
flush final chunk → transcribe remainder → merge into buffer
save full transcript → storage → disconnect
```

### Implementation Steps

1. **Add LiveTranscriptBuffer class** to `recorder.py`
2. **Add chunk accumulator** to `MultiUserWaveSink` — periodically export intermediate WAVs without stopping the main recording
3. **Add periodic transcription task** to `RecordingSession` — runs every ~30s, transcribes new chunks, appends to buffer, prints to console
4. **Refactor `/tldv-show`** — read from buffer instead of cut+transcribe
5. **Refactor `/tldv-send`** — read from buffer instead of cut+transcribe
6. **Remove VAD code** from `MultiUserWaveSink` (replaced by actual transcript)
7. **Keep `cut()`/`stop()`** internally for the chunk accumulator, but don't expose to commands

### Open Questions

- **Chunk overlap**: Should consecutive 30s chunks overlap by a few seconds to avoid cutting words? (Whisper handles this reasonably with VAD filter, probably fine without)
- **GPU contention**: Periodic transcription runs on GPU. If user triggers `/tldv-send` while a periodic task is running, do we queue or skip? (Simplest: use an asyncio.Lock)
- **Buffer reset on send**: After `/tldv-send`, should the buffer clear and start fresh, or keep accumulating? (Propose: clear + start new segment in storage)
- **Memory**: For very long calls (hours), the buffer grows. Acceptable for text — a 2-hour call might produce ~50KB of transcript text.
