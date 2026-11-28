import asyncio
import os
import struct
import tempfile
import time
import threading
import wave
import logging
from collections import defaultdict, deque
from typing import BinaryIO

import davey

from discord.ext.voice_recv import VoiceRecvClient, AudioSink, VoiceData
from discord.ext.voice_recv.reader import AudioReader
from discord.ext.voice_recv import rtp
from discord.opus import OpusError

import config

# RMS threshold for voice activity detection (16-bit PCM, range 0-32768)
_VAD_RMS_THRESHOLD = 300
# Seconds of silence before marking a user as stopped speaking
_VAD_SILENCE_TIMEOUT = 1.5
# How often to check for completed utterances to transcribe (seconds)
LIVE_TRANSCRIBE_INTERVAL = 2
_MAX_LIVE_CHUNK_SECONDS = 30

log = logging.getLogger(__name__)


def _patch_reader_for_dave(reader, voice_client):
    """Monkey-patch the AudioReader callback to add DAVE decryption.

    The voice_recv extension handles transport-level decryption (xsalsa/aead),
    but DAVE adds an additional E2EE layer that must be decrypted before
    Opus decoding. This patches the reader's callback to insert DAVE
    decryption between transport decryption and the rest of the pipeline.
    """
    if voice_client._connection.dave_session is None:
        log.debug("No DAVE session, skipping DAVE patch")
        return

    original_callback = reader.callback
    _log_counter = [0]
    # Per-user drop counters for diagnosing which users are affected
    _drop_no_user: dict[int, int] = {}   # ssrc -> count (no user_id mapping)
    _drop_decrypt_none: dict[int, int] = {}  # user_id -> count (DAVE returned None)
    _drop_decrypt_err: dict[int, int] = {}   # user_id -> count (DAVE exception)
    _DROP_LOG_INTERVAL = 50  # log a warning every N drops per user

    def patched_callback(packet_data: bytes) -> None:
        try:
            if not rtp.is_rtcp(packet_data):
                packet = rtp.decode_rtp(packet_data)
                packet.decrypted_data = reader.decryptor.decrypt_rtp(packet)

                # DAVE decryption: need user_id from SSRC mapping
                user_id = voice_client._get_id_from_ssrc(packet.ssrc)

                # Read dave_session fresh each packet: DAVE epoch transitions
                # (triggered by VC membership changes) swap out the session
                # object on the connection; a stale captured reference would
                # use outdated per-sender keys and fail to decrypt.
                dave_session = voice_client._connection.dave_session

                # Log diagnostics for first 5 packets only
                _log_counter[0] += 1
                if _log_counter[0] <= 5:
                    log.debug(
                        "[DAVE] pkt#%d ssrc=%s user=%s ready=%s len=%d",
                        _log_counter[0], packet.ssrc, user_id,
                        dave_session.ready if dave_session else "N/A",
                        len(packet.decrypted_data) if packet.decrypted_data else 0,
                    )

                if user_id is not None and dave_session:
                    try:
                        decrypted = dave_session.decrypt(
                            user_id,
                            davey.MediaType.audio,
                            bytes(packet.decrypted_data),
                        )
                        if decrypted is not None:
                            packet.decrypted_data = decrypted
                        else:
                            n = _drop_decrypt_none.get(user_id, 0) + 1
                            _drop_decrypt_none[user_id] = n
                            if n == 1 or n % _DROP_LOG_INTERVAL == 0:
                                log.warning(
                                    "[DAVE] decrypt returned None for user_id=%s (drop #%d) — DAVE key exchange may be incomplete",
                                    user_id, n,
                                )
                            return  # Drop packet if DAVE can't decrypt
                    except Exception as e:
                        if "UnencryptedWhenPassthroughDisabled" in str(e):
                            # Packet is not DAVE-encrypted (client doesn't support DAVE
                            # or server has E2EE disabled). Use transport-decrypted data as-is.
                            n = _drop_decrypt_err.get(user_id, 0) + 1
                            _drop_decrypt_err[user_id] = n
                            if n == 1:
                                log.info(
                                    "[DAVE] user_id=%s is sending unencrypted audio (no DAVE) — passing through",
                                    user_id,
                                )
                            # Fall through: packet.decrypted_data already has transport-decrypted Opus
                        else:
                            n = _drop_decrypt_err.get(user_id, 0) + 1
                            _drop_decrypt_err[user_id] = n
                            if n == 1 or n % _DROP_LOG_INTERVAL == 0:
                                log.warning(
                                    "[DAVE] decrypt exception for user_id=%s (drop #%d): %s",
                                    user_id, n, e,
                                )
                            return  # Drop packet on other DAVE errors
                elif user_id is None:
                    n = _drop_no_user.get(packet.ssrc, 0) + 1
                    _drop_no_user[packet.ssrc] = n
                    if n == 1 or n % _DROP_LOG_INTERVAL == 0:
                        log.warning(
                            "[DAVE] No user_id for ssrc=%s (drop #%d) — SSRC mapping not yet established",
                            packet.ssrc, n,
                        )
                    return  # Drop packet if we can't identify the user for DAVE

                ssrc = packet.ssrc
                if ssrc not in voice_client._ssrc_to_id:
                    if packet.is_silence():
                        return
                    else:
                        log.debug("Received packet for unknown ssrc %s", ssrc)

                reader.speaking_timer.notify(ssrc)
                try:
                    reader.packet_router.feed_rtp(packet)
                except Exception as e:
                    log.exception("Error processing rtp packet")
                    reader.error = e
                    reader.stop()
            else:
                # RTCP packets - use original path (no DAVE needed)
                from nacl.exceptions import CryptoError
                try:
                    rtcp_packet = rtp.decode_rtcp(reader.decryptor.decrypt_rtcp(packet_data))
                    if not isinstance(rtcp_packet, rtp.ReceiverReportPacket):
                        log.debug("Received unexpected rtcp packet: type=%s", rtcp_packet.type)
                    reader.packet_router.feed_rtcp(rtcp_packet)
                except CryptoError:
                    log.error("CryptoError decoding RTCP packet")
                except Exception:
                    log.exception("Error unpacking RTCP packet")
        except Exception:
            log.exception("Error in patched callback")

    # Replace the callback in the socket reader
    connection = voice_client._connection
    connection.remove_socket_listener(original_callback)
    reader.callback = patched_callback
    connection.add_socket_listener(patched_callback)
    log.debug("DAVE decryption patch applied")


def _patch_router_for_resilience(reader):
    """Patch PacketRouter._do_run so a single OpusError doesn't kill the thread.

    The upstream _do_run loop has no per-packet error handling — one corrupted
    Opus packet propagates up to run(), sets reader.error, and calls
    stop_listening(), killing the entire recording session.
    """
    import types

    router = reader.packet_router
    _opus_errors = [0]

    def _resilient_do_run(self):
        while not self._end_thread.is_set():
            self.waiter.wait()
            with self._lock:
                for decoder in self.waiter.items:
                    try:
                        data = decoder.pop_data()
                    except OpusError as e:
                        _opus_errors[0] += 1
                        if _opus_errors[0] <= 5 or _opus_errors[0] % 100 == 0:
                            log.warning(
                                "OpusError in decoder ssrc=%s (error #%d), skipping: %s",
                                decoder.ssrc, _opus_errors[0], e,
                            )
                        continue
                    if data is not None:
                        self.sink.write(data.source, data)

    router._do_run = types.MethodType(_resilient_do_run, router)
    log.debug("PacketRouter resilience patch applied")


def _start_listening_with_patches(voice_client: VoiceRecvClient, sink: AudioSink) -> None:
    """Start listening only after patching the new AudioReader.

    `VoiceRecvClient.listen()` starts the reader threads immediately, which
    leaves a race where the stock packet router can die on the first corrupted
    Opus packet before our monkey-patches are installed.
    """
    if not voice_client.is_connected():
        raise RuntimeError("Voice client is not connected")
    if voice_client.is_listening():
        raise RuntimeError("Voice client is already listening")

    reader = AudioReader(sink, voice_client)
    voice_client._reader = reader
    _patch_reader_for_dave(reader, voice_client)
    _patch_router_for_resilience(reader)
    reader.start()


class MultiUserWaveSink(AudioSink):
    """Records per-user WAVs and reads live chunks from those files."""

    CHANNELS = 2
    SAMPLE_WIDTH = 2  # 16-bit
    SAMPLING_RATE = 48000

    def __init__(self, output_dir: str, ignored_user_ids: set[int] | None = None, on_audio_callback=None):
        super().__init__()
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._ignored_user_ids = ignored_user_ids or set()
        self._on_audio_callback = on_audio_callback
        self._writers: dict[int, wave.Wave_write] = {}
        self._writer_files: dict[int, BinaryIO] = {}
        self._paths: dict[int, str] = {}
        self._has_data = False
        self._closed = False
        self._pcm_lock = threading.Lock()
        self._frames_written: dict[int, int] = {}
        self._transcribed_frame: dict[int, int] = {}
        self._chunk_start_wall: dict[int, float] = {}
        self._last_packet_end: dict[int, float] = {}
        self._chunk_anchors: dict[int, deque[tuple[int, float]]] = defaultdict(deque)
        self._speaking: dict[int, bool] = {}
        self._last_voice_time: dict[int, float] = {}
        self._utterance_end: dict[int, int] = {}

    def wants_opus(self) -> bool:
        return False

    def _get_writer(self, user_id: int) -> wave.Wave_write:
        if user_id not in self._writers:
            path = os.path.join(self.output_dir, f"user_{user_id}.wav")
            file = open(path, "w+b")
            writer = wave.open(file, "wb")
            writer.setnchannels(self.CHANNELS)
            writer.setsampwidth(self.SAMPLE_WIDTH)
            writer.setframerate(self.SAMPLING_RATE)
            self._paths[user_id] = path
            self._writer_files[user_id] = file
            self._writers[user_id] = writer
        return self._writers[user_id]

    @staticmethod
    def _pcm_rms(pcm: bytes) -> float:
        """Calculate RMS of 16-bit PCM data."""
        n_samples = len(pcm) // 2
        if not n_samples:
            return 0.0
        samples = struct.unpack(f"<{n_samples}h", pcm[:n_samples * 2])
        return (sum(s * s for s in samples) / n_samples) ** 0.5

    def write(self, user, data: VoiceData) -> None:
        if user is None or user.id in self._ignored_user_ids or not data.pcm:
            return
        uid = user.id
        now = time.time()
        rms = self._pcm_rms(data.pcm)
        with self._pcm_lock:
            if self._closed:
                return
            self._get_writer(uid).writeframes(data.pcm)
            self._has_data = True
            written = self._frames_written.get(uid, 0)
            frames = len(data.pcm) // (self.CHANNELS * self.SAMPLE_WIDTH)
            if written == self._transcribed_frame.get(uid, 0):
                self._chunk_start_wall[uid] = now
            elif now - self._last_packet_end[uid] > _VAD_SILENCE_TIMEOUT:
                self._chunk_anchors[uid].append((written, now))
            self._frames_written[uid] = written + frames
            self._last_packet_end[uid] = now + frames / self.SAMPLING_RATE

            was_speaking = self._speaking.get(uid, False)
            if rms > _VAD_RMS_THRESHOLD:
                self._last_voice_time[uid] = now
                if not was_speaking:
                    self._speaking[uid] = True
                    log.debug("%s started speaking", getattr(user, "display_name", f"User#{uid}"))
            elif was_speaking and now - self._last_voice_time[uid] > _VAD_SILENCE_TIMEOUT:
                self._speaking[uid] = False
                self._utterance_end[uid] = self._frames_written[uid]
                log.debug("%s stopped speaking", getattr(user, "display_name", f"User#{uid}"))
        if self._on_audio_callback:
            self._on_audio_callback()

    def _export_frames(self, uid: int, start: int, end: int, prefix: str, *, measure_rms: bool = False) -> tuple[str, float]:
        """Copy a WAV range in blocks. The caller holds the PCM lock."""
        fd, path = tempfile.mkstemp(suffix=".wav", prefix=f"{prefix}_user_{uid}_")
        os.close(fd)
        file = self._writer_files[uid]
        write_position = file.tell()
        energy = 0
        try:
            file.seek(0)
            with wave.open(file, "rb") as source, wave.open(path, "wb") as target:
                target.setparams(source.getparams())
                target.setnframes(end - start)
                source.setpos(start)
                for offset in range(start, end, 8192):
                    frames = min(8192, end - offset)
                    pcm = source.readframes(frames)
                    if len(pcm) != frames * self.CHANNELS * self.SAMPLE_WIDTH:
                        raise EOFError("Recorded WAV ended before the requested frame")
                    target.writeframesraw(pcm)
                    if measure_rms:
                        energy += sum(sample * sample for sample, in struct.iter_unpack("<h", pcm))
        except Exception:
            os.remove(path)
            raise
        finally:
            file.seek(write_position)
        return path, (energy / ((end - start) * self.CHANNELS)) ** 0.5

    def peek_files(self) -> dict[int, str]:
        """Create full WAV snapshots of the current segment for preview."""
        result = {}
        with self._pcm_lock:
            for uid, end in self._frames_written.items():
                if uid in self._writers and end > 0:
                    result[uid], _ = self._export_frames(uid, 0, end, "peek")
        return result

    def _advance_transcription(self, uid: int, start: int, end: int) -> float:
        chunk_start = self._chunk_start_wall[uid]
        anchors = self._chunk_anchors[uid]
        if anchors and anchors[0][0] == end:
            _, self._chunk_start_wall[uid] = anchors.popleft()
        else:
            self._chunk_start_wall[uid] += (end - start) / self.SAMPLING_RATE
        self._transcribed_frame[uid] = end
        if self._utterance_end.get(uid, 0) <= end:
            self._utterance_end.pop(uid, None)
        return chunk_start

    def get_new_chunk_files(self) -> dict[int, tuple[str, float]]:
        """Export completed utterances or bounded chunks of sustained audio."""
        result = {}
        chunk_limit = self.SAMPLING_RATE * _MAX_LIVE_CHUNK_SECONDS
        with self._pcm_lock:
            for uid, written in self._frames_written.items():
                if uid not in self._writers:
                    continue
                start = self._transcribed_frame.get(uid, 0)
                utterance_end = self._utterance_end.get(uid, 0)
                anchors = self._chunk_anchors[uid]
                if not anchors and utterance_end <= start and written - start < chunk_limit:
                    continue
                end = min(utterance_end or written, anchors[0][0] if anchors else written, start + chunk_limit)
                if end - start < self.SAMPLING_RATE:
                    self._advance_transcription(uid, start, end)
                    continue
                path, rms = self._export_frames(uid, start, end, "chunk", measure_rms=True)
                chunk_start = self._advance_transcription(uid, start, end)
                if rms >= _VAD_RMS_THRESHOLD:
                    result[uid] = (path, chunk_start)
                else:
                    os.remove(path)
        return result

    def flush_remaining_chunks(self) -> list[tuple[int, str, float]]:
        """Export pending audio, keeping segments on either side of a packet gap separate."""
        result = []
        with self._pcm_lock:
            for uid, written in self._frames_written.items():
                if uid not in self._writers:
                    continue
                start = self._transcribed_frame.get(uid, 0)
                anchors = self._chunk_anchors[uid]
                while start < written:
                    end = anchors[0][0] if anchors else written
                    if end - start >= self.SAMPLING_RATE:
                        path, _ = self._export_frames(uid, start, end, "flush")
                        result.append((uid, path, self._advance_transcription(uid, start, end)))
                    elif anchors:
                        self._advance_transcription(uid, start, end)
                    else:
                        break
                    start = end
        return result

    def cleanup(self) -> None:
        with self._pcm_lock:
            self._closed = True
            for uid, writer in self._writers.items():
                try:
                    with self._writer_files[uid]:
                        writer.close()
                except OSError:
                    log.exception("Could not finalize WAV for user %s", uid)
            self._writers.clear()
            self._writer_files.clear()

    def get_files(self) -> dict[int, str]:
        """Close all writers and return {user_id: wav_path} mapping."""
        self.cleanup()
        return dict(self._paths)

    @property
    def has_data(self) -> bool:
        return self._has_data


class LiveTranscriptBuffer:
    """Append-only transcript buffer that grows during a call."""

    def __init__(self):
        self.segments: list[dict] = []  # [{"start", "end", "user", "text"}]
        self._lock = threading.Lock()

    def append(self, new_segments: list[dict]):
        with self._lock:
            self.segments.extend(new_segments)
            self.segments.sort(key=lambda s: s["start"])

    def get_text(self, origin: float = 0.0) -> str:
        """Format time offsets relative to the selected origin in the session."""
        with self._lock:
            if not self.segments:
                return "(無音)"
            lines = []
            for seg in self.segments:
                ts = _format_ts(max(0.0, seg["start"] - origin))
                lines.append(f"[{ts}] {seg['user']}: {seg['text']}")
            return "\n".join(lines)

    def get_participants(self) -> list[str]:
        with self._lock:
            return list({seg["user"] for seg in self.segments})

    def add_memo(self, text: str, offset_seconds: float):
        """Insert a memo marker at the given session time offset."""
        with self._lock:
            self.segments.append({"start": offset_seconds, "end": offset_seconds, "user": "📌 メモ", "text": text})
            self.segments.sort(key=lambda s: s["start"])

    def clear(self):
        with self._lock:
            self.segments.clear()

    def __len__(self):
        with self._lock:
            return len(self.segments)


def _format_ts(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class RecordingSession:
    """Manages a single recording session in a voice channel."""

    def __init__(
        self,
        voice_client: VoiceRecvClient,
        channel,
        text_channel_id: int,
        user_resolver=None,
        initial_prompt: str = "",
        ignored_user_ids: set[int] | None = None,
    ):
        self.voice_client = voice_client
        self.channel = channel
        self.text_channel_id = text_channel_id
        self.initial_prompt = initial_prompt
        self.start_time = time.time()
        self.segment_start_time = time.time()
        self.last_audio_time = time.time()
        self.guild_id = channel.guild.id
        self._finished = False
        self._segment_count = 0
        self._sink: MultiUserWaveSink | None = None
        self.transcript = LiveTranscriptBuffer()
        self._live_task: asyncio.Task | None = None
        self._live_transcript_lock = asyncio.Lock()
        self._user_resolver = user_resolver  # callable(user_id) -> display_name
        self._ignored_user_ids = ignored_user_ids or set()

    def _make_output_dir(self, segment_name: str) -> str:
        return os.path.join(
            config.RECORDINGS_DIR,
            str(self.guild_id),
            f"session_{int(self.start_time)}",
            segment_name,
        )

    def _update_last_audio_time(self):
        self.last_audio_time = time.time()

    def start(self):
        """Start recording with a per-user WAV sink and live transcription."""
        output_dir = self._make_output_dir(f"segment_{self._segment_count}")
        self._sink = MultiUserWaveSink(output_dir, ignored_user_ids=self._ignored_user_ids, on_audio_callback=self._update_last_audio_time)
        _start_listening_with_patches(self.voice_client, self._sink)
        # Start background live transcription
        loop = asyncio.get_running_loop()
        self._live_task = loop.create_task(self._live_transcribe_loop())

    async def _live_transcribe_loop(self):
        """Background task: periodically transcribe new audio chunks."""
        from transcriber import transcribe
        await asyncio.sleep(LIVE_TRANSCRIBE_INTERVAL)  # initial wait
        while not self._finished:
            try:
                async with self._live_transcript_lock:
                    chunk_files = self._sink.get_new_chunk_files() if self._sink else {}
                    if chunk_files:
                        new_segments = []
                        for user_id, (wav_path, chunk_wall_time) in chunk_files.items():
                            session_offset = chunk_wall_time - self.start_time
                            name = self._resolve_user(user_id)
                            try:
                                segs = await asyncio.to_thread(transcribe, wav_path, self.initial_prompt)
                                if not segs:
                                    log.debug("0 segments from chunk for %s (prompt=%d chars)", name, len(self.initial_prompt))
                                for seg in segs:
                                    new_segments.append({
                                        "user": name,
                                        "start": session_offset + seg["start"],
                                        "end": session_offset + seg["end"],
                                        "text": seg["text"],
                                    })
                            except Exception as e:
                                log.error("Live transcription error for %s: %s", name, e)
                            finally:
                                try:
                                    os.remove(wav_path)
                                except OSError:
                                    pass

                        if new_segments:
                            self.transcript.append(new_segments)
                            for seg in new_segments:
                                ts = _format_ts(seg["start"])
                                log.info("[LIVE-TX] [%s] %s: %s", ts, seg["user"], seg["text"])
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("Live transcribe loop error: %s", e)
            await asyncio.sleep(LIVE_TRANSCRIBE_INTERVAL)

    def _resolve_user(self, user_id: int) -> str:
        if self._user_resolver:
            try:
                return self._user_resolver(user_id)
            except Exception:
                pass
        return f"User#{user_id}"

    def add_text_message(self, user_name: str, text: str):
        """Add a text chat message to the transcript with session-relative timestamp."""
        now = time.time()
        session_offset = now - self.start_time
        self.transcript.append([{
            "user": f"💬 {user_name}",
            "start": session_offset,
            "end": session_offset,
            "text": text,
        }])
        ts = _format_ts(session_offset)
        log.info("[LIVE-TX] [%s] 💬 %s: %s", ts, user_name, text)

    def peek(self) -> tuple[dict[int, str], float, float]:
        """Get a snapshot of current audio for preview without cutting.

        Returns (wav_files, segment_start_time, current_time).
        Recording continues uninterrupted.
        """
        wav_files = self._sink.peek_files() if self._sink else {}
        return wav_files, self.segment_start_time, time.time()

    def cut(self) -> tuple[dict[int, str], float, float]:
        """Cut the current segment: save WAVs and restart recording.

        Returns (wav_files, segment_start_time, segment_end_time).
        Recording continues after the cut.
        """
        segment_end = time.time()
        segment_start = self.segment_start_time

        # Stop listening to flush audio data
        self.voice_client.stop_listening()

        wav_files = self._sink.get_files() if self._sink else {}
        self._segment_count += 1

        # Restart recording immediately
        self.segment_start_time = time.time()
        output_dir = self._make_output_dir(f"segment_{self._segment_count}")
        self._sink = MultiUserWaveSink(output_dir, ignored_user_ids=self._ignored_user_ids, on_audio_callback=self._update_last_audio_time)
        _start_listening_with_patches(self.voice_client, self._sink)

        log.debug("Segment cut: segment_%d, %d users", self._segment_count - 1, len(wav_files))
        return wav_files, segment_start, segment_end

    async def flush_live_transcript(self, stop_loop: bool = False):
        """Transcribe any remaining in-progress speech that didn't hit silence timeout.

        Args:
            stop_loop: If True, cancel the live transcription task first so it
                       cannot consume chunks concurrently with this flush.
                       Use when the session is ending (finalize_session).
                       Leave False when called mid-session (e.g. /tldv-send)
                       so that live transcription continues after the flush.
        """
        if stop_loop and self._live_task and not self._live_task.done():
            self._live_task.cancel()
            try:
                await self._live_task
            except asyncio.CancelledError:
                pass

        async with self._live_transcript_lock:
            if not self._sink:
                return
            from transcriber import transcribe
            chunk_files = self._sink.flush_remaining_chunks()
            if not chunk_files:
                return
            new_segments = []
            for user_id, wav_path, chunk_wall_time in chunk_files:
                session_offset = chunk_wall_time - self.start_time
                name = self._resolve_user(user_id)
                try:
                    segs = await asyncio.to_thread(transcribe, wav_path, self.initial_prompt)
                    for seg in segs:
                        new_segments.append({
                            "user": name,
                            "start": session_offset + seg["start"],
                            "end": session_offset + seg["end"],
                            "text": seg["text"],
                        })
                except Exception as e:
                    log.error("[LIVE-TX] Flush transcription error: %s", e)
                finally:
                    try:
                        os.remove(wav_path)
                    except OSError:
                        pass
            if new_segments:
                self.transcript.append(new_segments)
                for seg in new_segments:
                    ts = _format_ts(seg["start"])
                    log.info("[LIVE-TX] [%s] %s: %s", ts, seg["user"], seg["text"])

    def stop(self) -> tuple[dict[int, str], float, float]:
        """Stop recording permanently and save WAV files.

        Returns (wav_files, segment_start_time, segment_end_time).
        Note: call flush_live_transcript() before stop() to capture
        any in-progress speech.
        """
        if self._finished:
            return {}, self.segment_start_time, time.time()
        self._finished = True

        # Cancel live transcription task
        if self._live_task and not self._live_task.done():
            self._live_task.cancel()

        self.voice_client.stop_listening()
        segment_end = time.time()
        segment_start = self.segment_start_time

        wav_files = self._sink.get_files() if self._sink else {}
        log.debug("Segment saved: segment_%d, %d users", self._segment_count, len(wav_files))
        return wav_files, segment_start, segment_end
