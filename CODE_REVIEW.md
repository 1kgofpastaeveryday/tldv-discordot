# Code Review — tldv-discordot

**Date:** 2026-03-09
**Commit:** `ef58f4a8dec9b084dd21e7b84f724295df4a0883`
**Scope:** Full codebase review (`bot.py`, `recorder.py`, `transcriber.py`, `config.py`, `storage.py`)
**Reviewed by:** Claude Opus 4.6 (4 independent review passes: bugs, concurrency, security/resources, logic/data flow)

---

## Critical Issues

### 1. `UnboundLocalError` on `wav_files` in `/tldv-send` live path

**File:** `bot.py:546`

When the live transcript buffer has content (`len(session.transcript) > 0`), the code takes the live path (lines 498-502) where `wav_files` is never assigned. After both branches rejoin, line 546 checks `if not wav_files:` — this raises `UnboundLocalError` at runtime, crashing the `/tldv-send` command every time the live path is used.

```python
# Line 498-502: live path — wav_files never assigned
if len(session.transcript) > 0:
    transcript_text = session.transcript.get_text()
    participants = session.transcript.get_participants()
    seg_start = session.segment_start_time
    seg_end = time.time()
else:
    wav_files, seg_start, seg_end = session.cut()  # only assigned here
    ...

# Line 546: crashes on live path
if not wav_files:       # <-- UnboundLocalError
    session.cut()
```

**Fix:** Use a boolean flag to track which branch ran:
```python
used_live_buffer = len(session.transcript) > 0
if used_live_buffer:
    ...
else:
    wav_files, seg_start, seg_end = session.cut()
    ...

# Later:
session.transcript.clear()
if used_live_buffer:
    session.cut()
```

---

### 2. `_pcm_buffers` grow without bound — ~11 MB/min/user in RAM

**File:** `recorder.py:139, 196-197`

`_pcm_buffers[uid]` is a `bytearray` that only `extend`s and is never trimmed. `_transcribed_offset` tracks how far has been consumed, but the underlying buffer's consumed prefix is never deleted.

At 48kHz stereo 16-bit = 192,000 bytes/sec = ~11 MB/min per user. A 60-minute call with 3 users accumulates ~2 GB of RAM. The 60-minute silence timeout is the only safety valve, and the data is never freed until the session object is garbage-collected.

```python
# Line 196-197: only ever grows
if uid not in self._pcm_buffers:
    self._pcm_buffers[uid] = bytearray()
self._pcm_buffers[uid].extend(data.pcm)
```

**Fix:** Compact the buffer after consuming chunks in `get_new_chunk_files()`:
```python
# After advancing _transcribed_offset[uid] = end:
self._pcm_buffers[uid] = self._pcm_buffers[uid][end:]
self._transcribed_offset[uid] = 0
```

Note: `peek_files()` reads the entire buffer, so compaction must only happen after chunks are consumed (not peeked). The existing `_pcm_lock` provides the needed synchronization.

---

### 3. `_live_transcribe_loop` not properly cancelled before `flush_live_transcript`

**File:** `recorder.py:566-569`, `bot.py:159-161`

In `finalize_session`, the call order is:
1. `await session.flush_live_transcript()` — calls `transcribe` via `asyncio.to_thread`
2. `session.stop()` — sets `_finished = True`, calls `_live_task.cancel()` (synchronously, no await)

Problems:
- `_live_transcribe_loop` may be mid-iteration inside `asyncio.to_thread(transcribe, ...)` when `flush_live_transcript` runs. Both call `transcribe` on different WAV files concurrently through different OS threads. `faster_whisper`'s `WhisperModel` shares internal CTranslate2 state and is **not thread-safe for concurrent calls** — this can crash or produce corrupted output.
- `stop()` calls `_live_task.cancel()` but doesn't `await` it, so the task may still be running after `stop()` returns, potentially appending segments to a transcript that has already been read.

```python
# bot.py lines 159-161: current order
await session.flush_live_transcript()  # may run concurrently with live loop
wav_files, seg_start, seg_end = session.stop()  # cancel not awaited
```

**Fix:** Cancel and await the live task first, then flush:
```python
# In finalize_session:
if session._live_task and not session._live_task.done():
    session._live_task.cancel()
    try:
        await session._live_task
    except asyncio.CancelledError:
        pass
await session.flush_live_transcript()
wav_files, seg_start, seg_end = session.stop()
```

---

### 4. `_cleanup_segment_dirs` races with live sink's open writers

**File:** `bot.py:541-548`

In the `/tldv-send` live path, `_cleanup_segment_dirs` (line 542) is called before `session.cut()` (line 548). The currently active sink's `output_dir` is a `segment_*` directory — `shutil.rmtree` will delete it while the sink's `wave.Wave_write` objects are still writing to it. This can cause `OSError` or data corruption.

In the fallback path, `cut()` was already called (line 504), which stops listening and closes writers via `get_files()`, making the cleanup safe. But in the live path, the sink is still active.

```python
# Line 541-548: live path order is wrong
_cleanup_segment_dirs(guild_id, session.start_time)  # deletes current sink's dir!
session.transcript.clear()
if not wav_files:       # (also crashes, see Bug #1)
    session.cut()       # too late — dir already deleted
```

**Fix:** Always call `session.cut()` first, then clean up:
```python
session.transcript.clear()
session.cut()  # stops old sink, starts new one in new dir
_cleanup_segment_dirs(guild_id, session.start_time)  # now safe
```

---

### 5. `storage.py` has no concurrency protection — JSON data loss on interleaved writes

**File:** `storage.py:13-25`

Every storage function does a load-modify-save cycle with no locking:
```python
def add_session(...):
    sessions = _load()       # read file
    sessions.append(entry)   # modify in memory
    _save(sessions)          # write file
```

Two coroutines can interleave at any `await` point between their respective `_load()` and `_save()` calls. Example race:
1. `finalize_session` does `_load()` → 5 sessions
2. User runs `/tldv-send` which does `_load()` → same 5 sessions
3. `finalize_session` appends + `_save()` → 6 sessions on disk
4. `/tldv-send` marks sent + `_save()` → overwrites with stale 5-session data, losing #3's addition

The atomic `os.replace` protects against torn writes but not against read-modify-write races.

**Fix:** Add a module-level `asyncio.Lock`:
```python
import asyncio
_storage_lock = asyncio.Lock()

# Wrap all public functions:
async def add_session(...):
    async with _storage_lock:
        sessions = _load()
        ...
        _save(sessions)
```

---

## High-Severity Issues

### 6. `mark_sent` uses fragile tail-index instead of returned UUID

**File:** `bot.py:536-539`

`add_session()` returns the entry dict including its `"id"`, but the return value is discarded. Instead, the code re-queries unsent sessions and blindly takes the last one:

```python
storage.add_session(...)                  # return value ignored
unsent = storage.get_unsent_sessions(guild_id)
if unsent:
    last_sid = unsent[-1][0]              # assumes new entry is last
    storage.mark_sent(last_sid)
```

If another session was added between `add_session` and `get_unsent_sessions` (or if sort order doesn't guarantee the newest is last), the wrong session gets marked as sent.

**Fix:**
```python
new_entry = storage.add_session(...)
storage.mark_sent(new_entry["id"])
```

---

### 7. Temp WAV files leaked on transcription exceptions

**File:** `bot.py:607-620` (tldv_show), `bot.py:504-517` (tldv_send fallback)

`peek_files()` and `cut()` create temp WAV files. If `transcribe_wavs` raises an exception, the cleanup loop never runs because there's no `finally` block:

```python
# tldv_show, lines 607-620
wav_files, seg_start, seg_end = session.peek()
# ... no try/finally ...
all_segments, participants = await transcribe_wavs(...)  # if this throws...
transcript_text = build_transcript(all_segments)
for path in wav_files.values():   # ...this cleanup never runs
    try:
        os.remove(path)
    except OSError:
        pass
```

**Fix:** Wrap in `try/finally`:
```python
wav_files, seg_start, seg_end = session.peek()
try:
    all_segments, participants = await transcribe_wavs(...)
    transcript_text = build_transcript(all_segments)
finally:
    for path in wav_files.values():
        try:
            os.remove(path)
        except OSError:
            pass
```

---

### 8. Segment WAV directories not cleaned up on transcription failure

**File:** `bot.py:176-204` (finalize_session)

`_cleanup_segment_dirs` is only called inside the `try` block after `transcribe_wavs`, `save_transcript`, and `storage.add_session` all succeed. If any of those throw, segment directories (`recordings/{guild}/session_{ts}/segment_*/`) remain on disk indefinitely with no retry or deferred cleanup.

```python
try:
    all_segments, participants = await transcribe_wavs(...)
    ...
    _cleanup_segment_dirs(guild_id, session.start_time)  # only on success
except Exception as e:
    log.error(...)
    # segment dirs are never cleaned up
```

**Fix:** Call cleanup unconditionally or in a `finally` block:
```python
try:
    all_segments, participants = await transcribe_wavs(...)
    ...
finally:
    _cleanup_segment_dirs(guild_id, session.start_time)
```

---

### 9. VAD state accessed without lock — races with voice_recv thread

**File:** `recorder.py:203-219`

In `write()` (called from the voice_recv reader thread), `_speaking`, `_last_voice_time` are read and written with no lock, while `_utterance_end` is written inside `_pcm_lock`. The `_speaking` state change happens *before* the locked block:

```python
# Line 213-217: race window
elif was_speaking and (now - self._last_voice_time.get(uid, 0)) > _VAD_SILENCE_TIMEOUT:
    self._speaking[uid] = False                          # no lock
    with self._pcm_lock:
        self._utterance_end[uid] = len(self._pcm_buffers.get(uid, b""))  # locked
```

Between `_speaking[uid] = False` and the locked `_utterance_end` assignment, another `write()` call (for a different packet or user) or `get_new_chunk_files()` could observe inconsistent state: `_speaking` is False but `_utterance_end` hasn't been set yet.

**Fix:** Move all VAD state mutations inside the same `_pcm_lock` scope:
```python
with self._pcm_lock:
    self._pcm_buffers[uid].extend(data.pcm)
    # ... VAD logic here too ...
    if rms > _VAD_RMS_THRESHOLD:
        self._last_voice_time[uid] = now
        self._speaking[uid] = True
    elif was_speaking and ...:
        self._speaking[uid] = False
        self._utterance_end[uid] = len(self._pcm_buffers[uid])
```

---

### 10. Exception messages forwarded to Discord channel — potential info leak

**File:** `bot.py:204, 433`

`str(e)` is sent directly to the text channel. Internal exceptions may contain file paths, stack details, GPU errors, or configuration fragments:

```python
# Line 204
await text_channel.send(f"文字起こし中にエラーが発生しました: {e}")

# Line 433
await interaction.followup.send(f"エラーが発生したよ: {e}")
```

**Fix:** Send a generic user-facing message and log details server-side only:
```python
log.error("Error: %s", e, exc_info=True)
await text_channel.send("エラーが発生しました。ログを確認してください。")
```

---

## Moderate Issues

### 11. `get_model()` not thread-safe in `transcriber.py`

**File:** `transcriber.py:21-32`

`get_model()` uses a plain `if _model is None:` check with no lock. It's called from `transcribe()` which runs via `asyncio.to_thread()`. The model is pre-loaded at startup (`bot.py:701`), mitigating this in practice, but if startup pre-loading is ever removed, two threads could both pass the `None` check and load the model twice (heavy GPU memory allocation).

```python
_model = None

def get_model() -> WhisperModel:
    global _model
    if _model is None:          # no lock — race condition
        _model = WhisperModel(...)
    return _model
```

**Fix:** Add double-checked locking:
```python
_model = None
_model_lock = threading.Lock()

def get_model() -> WhisperModel:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = WhisperModel(...)
    return _model
```

---

### 12. Timestamp mismatch between live transcript and storage in `/tldv-send`

**File:** `bot.py:501`, `recorder.py:433`

In the live path of `/tldv-send`, `seg_start` is set to `session.segment_start_time` (line 501). But the live transcript timestamps are computed as `chunk_wall_time - self.start_time` (recorder.py:433) — relative to the session start, not the segment start.

After one or more `cut()` calls, `segment_start_time` diverges from `start_time`. This means:
- Transcript lines show timestamps relative to session start (e.g., `[15:30]`)
- But `storage.add_session(start_time=seg_start)` stores the segment start time
- `/tldv-log` duration calculation (`end_time - start_time`) shows only the time since the last cut, not matching the actual transcript content

**Fix:** Either use `session.start_time` as `seg_start` for the live path, or reset the transcript timestamp origin when `transcript.clear()` is called.

---

### 13. Return type annotation incorrect on `transcribe_wavs`

**File:** `bot.py:91`

```python
async def transcribe_wavs(...) -> list[dict]:
    ...
    return all_segments, participants   # actually returns tuple[list[dict], list[str]]
```

Callers unpack correctly, but the annotation misleads tooling and future readers.

**Fix:** `-> tuple[list[dict], list[str]]`

---

### 14. `peek_files()` + live transcription can produce duplicate transcript entries

**File:** `bot.py:607-620`, `recorder.py:221-236`

`peek_files()` snapshots the entire `_pcm_buffers` without advancing `_transcribed_offset`. The temp WAVs are deleted after transcription, but the underlying buffer data is untouched. The next `get_new_chunk_files()` call in `_live_transcribe_loop` will re-process the same audio that crosses the utterance boundary, producing duplicate transcript entries.

This is partly intentional ("non-destructive preview"), but the duplication in the live buffer is a data integrity issue if `/tldv-show` is called while speech is ongoing.

---

### 15. Speech data loss after `cut()` when session is immediately stopped

**File:** `recorder.py:504-517`

`cut()` creates a brand-new `MultiUserWaveSink` with empty `_pcm_buffers`. The old sink's in-memory buffers are discarded. If a user calls `/tldv-send` (which calls `cut()`) and then immediately `/tldv-leave`, `flush_live_transcript` in `finalize_session` only sees data in the new (mostly empty) sink. Any speech buffered in the old sink that hadn't hit the silence timeout is permanently lost.

---

### 16. `wave.Wave_write` handles leaked if `stop_listening()` raises

**File:** `recorder.py:571`

`stop()` calls `self.voice_client.stop_listening()` before `self._sink.get_files()` (which calls `cleanup()` to close writers). If `stop_listening()` raises, the writers are never closed. On Windows, unclosed file handles can prevent `shutil.rmtree` from deleting the segment directories.

**Fix:** Wrap in try/finally:
```python
try:
    self.voice_client.stop_listening()
finally:
    wav_files = self._sink.get_files() if self._sink else {}
```

---

## Summary

| # | Severity | File | Issue |
|---|----------|------|-------|
| 1 | Critical | `bot.py:546` | `UnboundLocalError` on `wav_files` in live send path |
| 2 | Critical | `recorder.py:196` | PCM buffers grow unbounded (~11 MB/min/user) |
| 3 | Critical | `recorder.py:566` | Live transcribe loop not cancelled before flush — concurrent Whisper calls |
| 4 | Critical | `bot.py:542` | `_cleanup_segment_dirs` deletes active sink's directory |
| 5 | Critical | `storage.py:13` | No concurrency protection on JSON read-modify-write |
| 6 | High | `bot.py:536` | `mark_sent` uses fragile tail-index instead of returned UUID |
| 7 | High | `bot.py:616` | Temp WAV files leaked on transcription exception |
| 8 | High | `bot.py:195` | Segment dirs not cleaned on transcription failure |
| 9 | High | `recorder.py:203` | VAD state accessed without lock |
| 10 | High | `bot.py:204,433` | Exception details leaked to Discord channel |
| 11 | Moderate | `transcriber.py:21` | `get_model()` not thread-safe |
| 12 | Moderate | `bot.py:501` | Timestamp mismatch after `cut()` in live path |
| 13 | Moderate | `bot.py:91` | Wrong return type annotation |
| 14 | Moderate | `bot.py:607` | Peek + live transcription duplicate entries |
| 15 | Moderate | `recorder.py:504` | Speech data loss on immediate stop after cut |
| 16 | Moderate | `recorder.py:571` | Wave writers leaked if `stop_listening()` raises |
