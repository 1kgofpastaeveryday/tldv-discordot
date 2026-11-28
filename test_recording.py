import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

with patch.dict(os.environ, {"DISCORD_BOT_TOKEN": "offline-test"}):
    import bot
    import config
    import recorder
    import storage
    import transcriber


class CurrentTranscriptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(config, "RECORDINGS_DIR", directory))
        self.enterContext(patch.object(storage, "SESSIONS_FILE", str(Path(directory) / "sessions.json")))
        self.enterContext(patch.object(recorder, "_start_listening_with_patches"))
        self.guild = SimpleNamespace(id=10)
        channel = SimpleNamespace(guild=self.guild, name="Test voice channel")
        self.session = recorder.RecordingSession(SimpleNamespace(stop_listening=lambda: None), channel, 11)
        self.session.start_time = time.time() - 60
        self.session.segment_start_time = self.session.start_time + 30
        self.session.transcript.append([{"start": 32.25, "end": 33, "user": "Speaker", "text": "Before cut"}])
        self.enterContext(patch.dict(bot.active_sessions, {self.guild.id: self.session}))
        self.client = bot.create_bot()
        self.interaction = SimpleNamespace(
            guild=self.guild, response=SimpleNamespace(defer=AsyncMock()),
            followup=SimpleNamespace(send=AsyncMock()), channel=object(), user=object(),
        )

    async def send(self, delivery):
        with patch.object(bot, "send_to_katala", side_effect=delivery):
            await self.client.tree.get_command("tldv-send").callback(self.interaction)

    async def test_marks_only_the_saved_transcript_as_sent(self):
        async def deliver(*args, **kwargs):
            pending = storage.get_unsent_sessions(self.guild.id)
            self.assertEqual(len(pending), 1)
            self.assertIn("Before cut", Path(pending[0][1]["transcript_path"]).read_text(encoding="utf-8"))
            now = time.time()
            storage.add_session(self.guild.id, "Other recording", 11, "", now, now, [])

        await self.send(deliver)
        self.assertEqual([entry["channel_name"] for _, entry in storage.get_unsent_sessions(10)], ["Other recording"])

    async def test_failed_delivery_leaves_the_saved_transcript_available_for_retry(self):
        async def deliver(*args, **kwargs):
            raise RuntimeError("Simulated delivery failure")

        with self.assertRaisesRegex(RuntimeError, "Simulated delivery failure"):
            await self.send(deliver)
        pending = storage.get_unsent_sessions(self.guild.id)
        self.assertEqual(len(pending), 1)
        self.assertIn("Before cut", Path(pending[0][1]["transcript_path"]).read_text(encoding="utf-8"))

    async def test_deleting_failed_cut_preserves_another_cut_and_active_wav(self):
        async def deliver(*args, **kwargs):
            raise RuntimeError("Simulated delivery failure")

        with self.assertRaisesRegex(RuntimeError, "Simulated delivery failure"):
            await self.send(deliver)
        self.session.add_text_message("Speaker", "Second cut")
        with self.assertRaisesRegex(RuntimeError, "Simulated delivery failure"):
            await self.send(deliver)

        active_wav = Path(self.session._sink.output_dir) / "active.wav"
        active_wav.write_bytes(b"active audio")
        (first_id, first), (_, second) = storage.get_unsent_sessions(self.guild.id)
        storage.delete_session(first_id)
        self.assertFalse(Path(first["transcript_path"]).exists())
        self.assertTrue(active_wav.is_file())
        self.assertEqual(active_wav.read_bytes(), b"active audio")
        self.assertIn("Second cut", Path(second["transcript_path"]).read_text(encoding="utf-8"))

    async def test_delivered_offsets_start_at_the_recorded_segment_boundary(self):
        async def deliver(channel, text, *args, **kwargs):
            self.assertEqual(text, "[00:02] Speaker: Before cut")

        segment_start = self.session.segment_start_time
        await self.send(deliver)
        entry, = json.loads(Path(storage.SESSIONS_FILE).read_text(encoding="utf-8"))
        self.assertEqual(entry["start_time"], segment_start)
        self.assertEqual(Path(entry["transcript_path"]).read_text(encoding="utf-8"), "[00:02] Speaker: Before cut")
        self.assertGreaterEqual(self.session.segment_start_time, entry["end_time"])

    async def test_delivery_leaves_new_segment_messages_in_the_live_buffer(self):
        async def deliver(*args, **kwargs):
            self.session.add_text_message("New speaker", "After cut")

        await self.send(deliver)
        self.assertIn("After cut", self.session.transcript.get_text())
        self.assertNotIn("Before cut", self.session.transcript.get_text())

    async def test_flush_collects_live_inference_already_in_progress(self):
        started = threading.Event()
        release = threading.Event()
        path = Path(config.RECORDINGS_DIR) / "chunk.wav"
        path.touch()
        pending = {12: (str(path), self.session.start_time + 35)}

        def ready_chunks():
            result = pending.copy()
            pending.clear()
            return result

        def transcribe_chunk(path, prompt):
            started.set()
            if not release.wait(timeout=2):
                raise TimeoutError("Test did not release transcription")
            return [{"start": 0, "end": 1, "text": "Pending audio"}]

        self.session._sink = SimpleNamespace(get_new_chunk_files=ready_chunks, flush_remaining_chunks=dict)
        with patch.object(transcriber, "transcribe", transcribe_chunk), patch.object(recorder, "LIVE_TRANSCRIBE_INTERVAL", 0.001):
            live = asyncio.create_task(self.session._live_transcribe_loop())
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                flush = asyncio.create_task(self.session.flush_live_transcript())
                await asyncio.sleep(0)
                self.assertFalse(flush.done())
                release.set()
                await asyncio.wait_for(flush, 2)
                self.assertIn("Pending audio", self.session.transcript.get_text())
            finally:
                release.set()
                live.cancel()
                await asyncio.gather(live, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
