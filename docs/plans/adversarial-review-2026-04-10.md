# Adversarial Design Review — 2026-04-10

## Review Configuration
- **Date:** 2026-04-10
- **Project:** D:\working\tldv-discordot
- **Focus:** General (full repository)
- **Reviewers:** 6 (2x Codex gpt-5.4, 4x Claude Opus)
- **Rounds:** 1
- **Review targets:** bot.py, recorder.py, transcriber.py, storage.py, config.py, DESIGN.md, CODE_REVIEW.md, README.md, requirements.txt, start.bat, .env

## Scoring Summary

| Reviewer | Focus | Correctness (3x) | Completeness (2x) | Implementability (2x) | Resilience (1x) | Weighted Avg |
|----------|-------|-----------------|-------------------|----------------------|-----------------|-------------|
| R1 (Codex) | Data Model & Schema | 3 | 4 | 5 | 2 | 3.6 |
| R2 (Codex) | Implementation & asyncio | 3 | 5 | 4 | 3 | 3.75 |
| R3 (Opus) | Cross-Document Consistency | 4 | 3 | 4 | 4 | 3.75 |
| R4 (Opus) | Operations & Resilience | 4 | 3 | 6 | 2 | 4.0 |
| R5 (Opus) | Security & Privacy | 4 | 3 | 7 | 4 | 4.5 |
| R6 (Opus) | Architecture & Scaling | 4 | 3 | 5 | 3 | 3.875 |
| **Average** | | **3.67** | **3.5** | **5.17** | **3.0** | **3.92** |

**RESULT: FAIL** — Correctness average 3.67, Resilience average 3.0. Multiple reviewers individually scored axes ≤ 3 (hard threshold). Fix rounds required before implementation continues.

---

## Cross-Model Convergence

### Issues identified by 4+ reviewers (highest priority)

| Issue | Reviewers | Tier | Confidence |
|-------|-----------|------|------------|
| Storage JSON race condition — no locking on read-modify-write | R1, R2, R3, R4, R5, R6 | 1 | HIGH |
| Concurrent Whisper / GPU inference without serialization | R2, R3, R4, R6 | 1 | HIGH |
| `mark_sent` uses fragile tail-index instead of returned UUID | R2, R3, R4 | 1→2 | HIGH |
| `config.get_guild_setting()` uses `globals()[key.upper()]` | R3, R5, R6 | 1 | HIGH |

### Issues identified by 2–3 reviewers

| Issue | Reviewers | Tier | Confidence |
|-------|-----------|------|------------|
| `_live_task.cancel()` not awaited before `flush_live_transcript` | R2, R3, R4 | 1 | HIGH |
| DAVE monkey-patch accesses private internals (breakage on lib update) | R2, R4, R6 | 2 | HIGH |
| Hardcoded absolute Windows path for Whisper model | R3, R5, R6 | 2 | HIGH |
| Exception messages (`str(e)`) sent to Discord channel | R3, R5 | 1 | HIGH |
| `_delete_session_files()` lacks path containment check | R1, R5 | 1 | HIGH |
| `delete_all_sessions()` applies retention cutoff — old sessions undeletable | R1, R3 | 1 | HIGH |
| `on_ready` per-guild `tree.sync()` hits rate limits on reconnect | R2, R6 | 2 | HIGH |
| No authorization checks on any slash command | R5 (others implied) | 1 | HIGH |
| GPU OOM crash unrecoverable — kills all transcription | R4, R6 | 1→3 | HIGH |
| Gateway reconnect leaves dead voice clients in active_sessions | R4, R6 | 2 | HIGH |

---

## Tier 1 — Immediate Fix Required

### [T1-1] Storage race condition — all JSON files unprotected — **Confidence: HIGH** (6 reviewers)
- **Files:** `storage.py:14-26`, all callers in `bot.py`
- **Issue:** Every operation is a bare `_load()` → modify → `_save()` cycle. Three separate JSON files each use a fixed `.tmp` path for atomic rename. Concurrent coroutines (finalize_session, silence_checker, on_voice_state_update, /tldv-send, /tldv-delete) can interleave between load and save, causing lost updates. The `os.replace()` rename is atomic but does NOT prevent the read-modify-write race. Additionally, two concurrent writers to `sessions.json` and `guild_config.json` can collide on the same `.tmp` file path simultaneously.
- **Fix:** Add a module-level `asyncio.Lock` wrapping all read-modify-write cycles. Long-term: migrate to SQLite.

### [T1-2] Concurrent Whisper inference on single GPU — undefined behavior — **Confidence: HIGH** (4 reviewers)
- **Files:** `recorder.py:480`, `recorder.py:579`, `bot.py:103`
- **Issue:** Three code paths call `asyncio.to_thread(transcribe, ...)`: `_live_transcribe_loop`, `flush_live_transcript`, and `transcribe_wavs`. With multi-guild support, multiple loops can dispatch simultaneously to different OS threads calling `model.transcribe()` on the same `WhisperModel` singleton. CTranslate2 GPU `inter_threads` is forced to 1 — concurrent GPU calls from multiple threads on the same model is not documented as safe.
- **Fix:** Add a `threading.Lock` inside `transcribe()` or a module-level `asyncio.Lock` that all call sites acquire before dispatching `asyncio.to_thread`.

### [T1-3] `_live_task.cancel()` not awaited — concurrent Whisper calls during finalize — **Confidence: HIGH** (3 reviewers)
- **Files:** `bot.py:163-164`, `recorder.py:612-613`
- **Issue:** `finalize_session` calls `flush_live_transcript()` (which dispatches `transcribe` via `asyncio.to_thread`) while `_live_transcribe_loop` may be mid-transcription in another thread. Then `stop()` calls `_live_task.cancel()` synchronously without `await` — the task may still be running after `stop()` returns, appending to a transcript already sent.
- **Fix:**
  ```python
  if session._live_task and not session._live_task.done():
      session._live_task.cancel()
      try:
          await session._live_task
      except asyncio.CancelledError:
          pass
  await session.flush_live_transcript()
  wav_files, seg_start, seg_end = session.stop()
  ```

### [T1-4] `config.get_guild_setting()` exposes entire config module namespace — **Confidence: HIGH** (3 reviewers)
- **File:** `config.py:32`
- **Issue:** `globals()[key.upper()]` resolves against config.py's entire global namespace, not just intended settings. Calling with `key="discord_bot_token"` returns the bot token. Calling with unknown key raises unhandled `KeyError`. Any future variable added to config.py (including secrets) is silently accessible.
- **Fix:**
  ```python
  _DEFAULTS = {"output_mode": OUTPUT_MODE, "katala_bot_id": KATALA_BOT_ID}
  def get_guild_setting(guild_id, key):
      import storage
      val = storage.get_guild_config(guild_id).get(key)
      if val is not None:
          return val
      if key not in _DEFAULTS:
          raise ValueError(f"Unknown guild setting: {key}")
      return _DEFAULTS[key]
  ```

### [T1-5] No authorization checks on any slash command — **Confidence: HIGH** (R5)
- **File:** `bot.py:388-790` (all commands)
- **Issue:** Every command runs without a Discord permission check. Any guild member can: start recording everyone in VC without consent, change server-wide output mode and Katala bot ID, delete all transcription logs, add Whisper vocab words. No `@app_commands.default_permissions()` decorator exists anywhere.
- **Fix:** Add `@app_commands.default_permissions(manage_guild=True)` to `/tldv-config-mode`, `/tldv-config-katala`, `/delete-all-tldv-log`, `/tldv-init-clear`. Consider restricting `/tldv-join` to users with `connect` permission.

### [T1-6] Exception messages (`str(e)`) sent to Discord — information leak — **Confidence: HIGH** (R3, R5)
- **Files:** `bot.py:209`, `bot.py:454`
- **Issue:** Raw Python exception text (file paths, CUDA errors, GPU stack traces, model path `D:\working\livenlm\models\...`) is sent directly to the Discord channel. CUDA OOM errors, for example, will expose the exact model path and machine structure.
- **Fix:** Log full exception internally, send generic message: `"内部エラーが発生しました。管理者に確認してください。"`

### [T1-7] `_delete_session_files()` lacks path containment check — arbitrary directory deletion risk — **Confidence: HIGH** (R1, R5)
- **File:** `storage.py:29-52`
- **Issue:** The function walks up from `transcript_path` and deletes any directory whose basename starts with `session_`. No check verifies the path is within `config.RECORDINGS_DIR`. A malformed or corrupted JSON entry could target any `session_*` directory on the filesystem.
- **Fix:** Validate with `os.path.realpath(session_dir).startswith(os.path.realpath(config.RECORDINGS_DIR))` before calling `shutil.rmtree`.

### [T1-8] Old sessions permanently undeletable — `delete_all_sessions()` applies retention cutoff — **Confidence: HIGH** (R1, R3)
- **File:** `storage.py:123-136`
- **Issue:** `delete_all_sessions()` only deletes sessions within the 3-day retention window. Sessions older than 3 days are invisible to `/tldv-log` AND excluded from `/delete-all-tldv-log`. They accumulate in `sessions.json` forever and can never be removed. This is backwards — the command says "delete ALL unsent logs."
- **Fix:** Remove the `cutoff` filter from `delete_all_sessions()`. The command should delete all unsent sessions for the guild regardless of age.

### [T1-9] `finalize_session` pops `active_sessions` before disconnect — zombie state on failure — **Confidence: HIGH** (R4)
- **File:** `bot.py:154-169`
- **Issue:** If disconnect fails (even with force=True), the voice client stays connected but the session is already removed from `active_sessions`. The user cannot run `/tldv-leave` again (early return at line 462). The silence_checker never sees the session. The bot is stuck in VC until restart.
- **Fix:** Pop from `active_sessions` inside a `finally` block after all cleanup attempts:
  ```python
  session = active_sessions.get(guild_id)
  if session is None:
      return
  try:
      # ... all cleanup ...
  finally:
      active_sessions.pop(guild_id, None)
  ```

### [T1-10] Race condition: simultaneous `/tldv-leave` and `/tldv-send` for same guild — **Confidence: HIGH** (R4)
- **File:** `bot.py:154`, `bot.py:508`, `bot.py:466`
- **Issue:** Both commands mutate the same session. If `/tldv-leave` calls `session.stop()` while `/tldv-send` is deferred mid-execution with a reference to the same session, `cut()` or transcript reads happen on a stopped/disconnected session.
- **Fix:** Add per-guild `asyncio.Lock` checked at the top of each mutating command.

### [T1-11] DAVE epoch transitions invalidate captured `dave_session` — all audio dropped silently — **Confidence: HIGH** (R4)
- **File:** `recorder.py:35`
- **Issue:** `_patch_reader_for_dave()` captures `dave_session` once at patch time. When VC participant list changes (join/leave), DAVE transitions to a new epoch with new per-sender keys. The old captured session returns `None` for all decryptions, dropping every subsequent audio packet. The only recovery is `cut()` (called by `/tldv-send`), which re-patches. A recording with no `/tldv-send` calls will silently drop all audio after the first VC membership change.
- **Fix:** Read `dave_session` fresh on every packet:
  ```python
  def patched_callback(packet_data: bytes) -> None:
      dave_session = voice_client._connection.dave_session  # fresh read
      ...
  ```

### [T1-12] DAVE patch applied after `listen()` — packet loss window at every start/cut — **Confidence: MEDIUM** (R2)
- **File:** `recorder.py:459-462`, `recorder.py:558-561`
- **Issue:** `voice_client.listen(self._sink)` registers the unpatched callback before `_patch_reader_for_dave()` replaces it. Packets arriving in this window are processed without DAVE decryption — they either fail or pass through with wrong data. This window exists on every `start()` and every `cut()`.
- **Fix:** Patch before starting to listen, or ensure listen() doesn't expose the reader to traffic before the patch is applied.

### [T1-13] `/tldv-send` live path loses tail audio — no flush before transcript snapshot — **Confidence: HIGH** (R2)
- **File:** `bot.py:519-571`
- **Issue:** The live-send path reads `session.transcript.get_text()`, sends it, then clears the buffer and cuts. Any speech that hasn't crossed the VAD silence boundary (not yet in the buffer) and any segments appended by `_live_transcribe_loop` during the `await send_to_katala(...)` call are excluded from the sent transcript and permanently discarded when the buffer is cleared.
- **Fix:** Quiesce `_live_task` before snapshotting the transcript (similar to finalize_session fix in T1-3).

---

## Tier 2 — Decide Before Implementation

### [T2-1] DAVE patch accesses 5+ private discord.py internals — breakage guaranteed on any lib update
- **Files:** `recorder.py:35`, `recorder.py:55`, `recorder.py:117-149`
- **Issue:** `voice_client._connection`, `voice_client._reader`, `voice_client._ssrc_to_id`, `voice_client._get_id_from_ssrc`, `reader.callback`, `reader.decryptor`, `reader.speaking_timer`, `reader.packet_router` — all private, all undocumented. discord.py's version guarantees explicitly exclude private attributes. Any library update breaks recording silently.
- **Fix:** Pin exact versions in requirements.txt. Wrap patch in try/except that logs CRITICAL and refuses to record if internals have changed. Long-term: contribute DAVE support upstream to voice_recv.

### [T2-2] Hardcoded absolute Windows path for Whisper model
- **File:** `config.py:11`
- **Issue:** `WHISPER_MODEL = r"D:\working\livenlm\models\kotoba-whisper-v2.2-ct2"` makes the bot non-portable and leaks filesystem structure in error messages. No env var override exists.
- **Fix:** `WHISPER_MODEL = os.getenv("WHISPER_MODEL", "kotoba-whisper-v2.2-ct2")`. Add to `.env.example`.

### [T2-3] `mark_sent` uses fragile tail-index instead of returned UUID
- **File:** `bot.py:549-561`
- **Issue:** `storage.add_session()` returns the entry dict with its UUID but the return value is discarded. Code re-queries and takes `unsent[-1][0]`, assuming the new session is last. Concurrent writes break this assumption.
- **Fix:** `entry = storage.add_session(...); storage.mark_sent(entry["id"])`

### [T2-4] `on_ready` per-guild `tree.sync()` — rate limit crash + fires on every reconnect
- **File:** `bot.py:299-303`
- **Issue:** Discord rate limits `PUT /applications/{app}/guilds/{guild}/commands` to ~2 req/s. With 100+ guilds, startup takes 50+ seconds and triggers 429s. `on_ready` fires on every gateway reconnect, causing repeated full syncs.
- **Fix:** Remove the per-guild sync loop from `on_ready`. Global sync in `setup_hook` is sufficient. Only sync new guilds in `on_guild_join`.

### [T2-5] `output_mode` not validated on write or read
- **File:** `storage.py:216`, `config.py:26-32`, `bot.py:264`
- **Issue:** Any value can be stored as `output_mode`. Invalid values silently fall to the `else` branch (treated as "personal"), degrading behavior instead of failing clearly.
- **Fix:** Validate against `{"katala", "personal"}` on write in `set_guild_config`. Validate on read in `get_guild_setting`.

### [T2-6] `guild_id` stored as `int` in `sessions.json` but `str` key in vocab/config JSON
- **File:** `storage.py:76` (int), `storage.py:155`, `storage.py:213` (str)
- **Issue:** Inconsistent representation. `sessions.json` comparison uses `s["guild_id"] == guild_id` (int == int), but the JSON serialization loses int type fidelity across formats. If the file is edited or migrated, type mismatches silently exclude sessions.
- **Fix:** Normalize to `str(guild_id)` everywhere, consistent with Python's `json` behavior for dict keys.

### [T2-7] `davey` missing from `requirements.txt`
- **File:** `requirements.txt`, `recorder.py:10`
- **Issue:** `import davey` at runtime but `davey` is not in requirements. `pip install -r requirements.txt` will not install it.
- **Fix:** Add `davey` to `requirements.txt`.

### [T2-8] DESIGN.md is significantly stale and contradicts current code
- **File:** `DESIGN.md`
- **Issues:**
  - Line 154: Says model is `large-v3-turbo` — actual model is `kotoba-whisper-v2.2-ct2`
  - Lines 203-208: Lists 5 "Confirmed Bugs" — 3 are already fixed
  - Line 213: Says "Single-guild design" with `config.GUILD_ID` — `GUILD_ID` removed
  - Lines 47-60: Command table missing `/tldv-memo`, `/tldv-init-*`, `/tldv-config-*` (7 commands)
- **Fix:** Update DESIGN.md to match current implementation.

### [T2-9] `silence_checker` task has no exception boundary — dies permanently on first error
- **File:** `bot.py:314-324`
- **Issue:** No try/except in the loop body. If `finalize_session()` raises (outside its internal handler), the checker task terminates. Sessions then accumulate until manual intervention.
- **Fix:** Wrap loop body in `try/except Exception: log.error(...)` to keep the task alive.

### [T2-10] No user consent or notification for voice/text recording
- **File:** `bot.py:367-375`, `bot.py:388-450`
- **Issue:** Recording starts without individual consent. Text messages in the bound channel are silently captured. Users joining VC mid-session receive no notification. DAVE decryption for recording may violate Discord's Developer Terms of Service.
- **Fix:** Send visible notification to VC. Notify users who join during active session. Disclose text capture in `/tldv-join` response. Review Discord ToS compliance.

### [T2-11] `RECORDINGS_DIR` is a relative path — breaks if working directory changes
- **File:** `config.py:17`
- **Issue:** `RECORDINGS_DIR = "recordings"` — if started from a different directory (systemd, cron, wrapper script), recordings go to wrong location silently.
- **Fix:** `RECORDINGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")`

---

## Tier 3 — Future Risk

### [T3-1] GPU OOM crash unrecoverable — kills all transcription for session lifetime
- **Files:** `transcriber.py:62`, `recorder.py:490`, `bot.py:182`
- **Issue:** CTranslate2 GPU OOM may corrupt internal CUDA state. Subsequent calls fail or segfault. No circuit breaker, no model reload, no CPU fallback.
- **Fix:** Catch CUDA OOM specifically in `transcribe()`, attempt `_model = None; get_model()` reload. After N consecutive failures, stop attempting and alert via text channel.

### [T3-2] Gateway reconnect leaves dead voice clients in `active_sessions`
- **Files:** `bot.py:327-332`, `bot.py:32`
- **Issue:** `on_disconnect`/`on_resumed` log but take no action. Active sessions hold stale `voice_client` references. Zombie sessions persist until silence_checker fires (up to 61 minutes). Live transcription loop runs but receives no packets.
- **Fix:** In `on_resumed`, check all sessions' `voice_client.is_connected()`. Finalize immediately if dead. Track bot's own voice state changes (currently filtered at line 346).

### [T3-3] No disk space guard — continuous WAV writes can fill disk
- **Files:** `recorder.py:221`, `config.py:17`
- **Issue:** At 11.5 MB/min/user, a 3-user 2-hour call generates ~4 GB of WAV files. No disk space check before writes. When disk fills, `writeframes()` raises `OSError` in the voice_recv thread, corrupting WAV headers.
- **Fix:** Check `shutil.disk_usage()` in `silence_checker`. Finalize sessions if free space < threshold.

### [T3-4] No health check or liveness endpoint
- **Issue:** No HTTP endpoint, heartbeat file, or metrics export. If the event loop deadlocks, the bot appears online but stops responding.
- **Fix:** Add minimal aiohttp health endpoint or systemd watchdog file.

### [T3-5] WAV headers truncated on unclean shutdown
- **File:** `recorder.py:194-200`
- **Issue:** `wave.Wave_write` writes correct size header only on `close()`. SIGKILL or OOM-kill leaves files with 0-byte headers. PCM data is present but unreadable.
- **Fix:** Register `signal.signal(SIGTERM, ...)` handler. Consider writing raw PCM and converting at transcription time.

### [T3-6] Monolithic `create_bot()` — 500-line closure, no Cog structure, untestable
- **File:** `bot.py:280-792`
- **Issue:** No Cog structure, no hot reload of individual command groups, shared closure scope, merge conflict risk. Discord.py's extension model (Cogs) exists specifically for this.
- **Fix:** Refactor into `RecordingCog`, `LogCog`, `ConfigCog`, `VocabCog` in `cogs/` directory.

### [T3-7] `tldv-join` exception doesn't disconnect partial VC connection
- **File:** `bot.py:451-456`
- **Issue:** If exception occurs after `channel.connect()` but before `active_sessions[guild_id] = session`, the voice client stays connected with no session tracking. No `vc.disconnect()` in the except block.
- **Fix:** Add `await vc.disconnect()` (with try/except) in the tldv_join except handler.

### [T3-8] `_live_transcribe_loop` permanent crash goes undetected
- **File:** `recorder.py:467-507`
- **Issue:** Errors are caught and logged but the loop retries every 2 seconds without backoff. A recurrent failure (e.g., model import error) logs continuously with no user notification.
- **Fix:** Add consecutive failure counter. After N failures, notify text channel and stop loop.

### [T3-9] `/tldv-memo` injects unsanitized text into transcript — prompt injection risk
- **Files:** `bot.py:702-713`, `recorder.py:392-396`
- **Issue:** Arbitrary text is inserted verbatim into transcript and later sent to Katala for summarization. Can impersonate other speakers, inject instructions into Katala's prompt, or spam with `@everyone`/`@here`.
- **Fix:** Strip Discord mentions, limit length, prefix memos clearly. Never construct transcript lines that could impersonate other users.

### [T3-10] DAVE E2EE decryption may violate Discord ToS
- **File:** `recorder.py:27-150`
- **Issue:** The bot decrypts Discord's end-to-end encryption layer to record audio. Discord's Developer Terms of Service regarding DAVE/E2EE recording have not been reviewed.
- **Fix:** Review Discord Developer Policy. Add disclosure to bot's profile. Seek legal opinion.

### [T3-11] `WHISPER_LANGUAGE` and Whisper vocab not configurable per guild
- **File:** `config.py:14`
- **Issue:** Language hardcoded to Japanese. Bot deployed to non-Japanese servers will produce garbage transcription. No per-guild language override.
- **Fix:** Add `whisper_language` to guild config system.

---

## Raw Reviewer Scores

| Axis | R1 | R2 | R3 | R4 | R5 | R6 | Avg |
|------|----|----|----|----|----|----|-----|
| Correctness (3x) | 3 | 3 | 4 | 4 | 4 | 4 | 3.67 |
| Completeness (2x) | 4 | 5 | 3 | 3 | 3 | 3 | 3.5 |
| Implementability (2x) | 5 | 4 | 4 | 6 | 7 | 5 | 5.17 |
| Resilience (1x) | 2 | 3 | 4 | 2 | 4 | 3 | 3.0 |
| **Weighted Avg** | **3.6** | **3.75** | **3.75** | **4.0** | **4.5** | **3.875** | **3.92** |

---

## Statistics
- **Total findings:** ~45 unique (after deduplication across 6 reviewers)
- **Tier 1:** 13 (all HIGH confidence)
- **Tier 2:** 11 (9x HIGH, 2x MEDIUM)
- **Tier 3:** 11 (5x MEDIUM, 4x LOW, 2x HIGH)
- **Cross-model convergence (4+):** 4 issues
- **Cross-model convergence (2-3):** 10 issues
- **Average weighted score:** 3.92/10
- **Review result:** **FAIL** (Correctness avg 3.67, Resilience avg 3.0 — both below threshold)

---

## Priority Fix Order

Based on impact and cross-model convergence:

1. **T1-2 + T1-3** — GPU concurrency guard + cancel/await before flush (data corruption, crash risk)
2. **T1-1** — Storage asyncio.Lock (data loss on every concurrent operation)
3. **T1-4** — `config.get_guild_setting()` allowlist (security + correctness)
4. **T1-5** — Authorization checks on sensitive commands (security)
5. **T1-6** — Exception message sanitization (information leak)
6. **T1-11** — DAVE fresh session read per packet (silent audio dropout after VC membership change)
7. **T1-9** — finalize_session pop-in-finally (zombie VC state)
8. **T1-8** — delete_all_sessions cutoff removal (sessions permanently trapped)
9. **T2-3** — mark_sent UUID capture (wrong session marked)
10. **T2-7** — Add davey to requirements.txt (install fails)
11. **T1-7** — _delete_session_files path containment (filesystem safety)
12. **T2-2** — Whisper model path env var (portability)
