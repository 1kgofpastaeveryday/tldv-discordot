import os
import struct
import tempfile
import tracemalloc
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with patch.dict(os.environ, {"DISCORD_BOT_TOKEN": "offline-test"}):
    import recorder


class AudioSinkTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(recorder.MultiUserWaveSink, "SAMPLING_RATE", 8_000))
        self.sink = recorder.MultiUserWaveSink(self.folder)
        self.addCleanup(self.sink.cleanup)
        self.user = SimpleNamespace(id=1, display_name="Test speaker")
        self.sample = struct.pack("<hh", 1_000, -1_000)
        self.now = 50.0
        self.enterContext(patch.object(recorder.time, "time", new=lambda: self.now))

    def write(self, samples, seconds):
        self.sink.write(self.user, SimpleNamespace(pcm=samples))
        self.now += seconds

    def read_wav(self, path, remove=False):
        try:
            with wave.open(path, "rb") as wav_file:
                return wav_file.readframes(wav_file.getnframes())
        finally:
            if remove:
                Path(path).unlink()

    def test_idle_pcm_does_not_accumulate_in_memory(self):
        packet = b"\0" * 3200
        with patch.object(self.sink, "_pcm_rms", new=lambda pcm: 0):
            tracemalloc.start()
            try:
                for _ in range(650):
                    self.write(packet, 0.1)
                retained, _ = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        self.assertLess(retained, 700_000)
        path = self.sink.get_files()[self.user.id]
        self.assertEqual(self.read_wav(path), packet * 650)

    def test_continuous_speech_exports_an_incremental_chunk(self):
        pcm = self.sample * 8_000
        for _ in range(32):
            self.write(pcm, 1)

        ready = self.sink.get_new_chunk_files()
        self.assertEqual(len(ready), 1)
        path, started_at = ready[self.user.id]
        first = self.read_wav(path, remove=True)
        self.assertEqual(started_at, 50.0)
        self.assertEqual(first, pcm * 30)
        self.assertFalse(self.sink.get_new_chunk_files())

        (uid, path, started_at), = self.sink.flush_remaining_chunks()
        self.assertEqual(uid, self.user.id)
        self.assertEqual(started_at, 80.0)
        self.assertEqual(self.read_wav(path, remove=True), pcm * 2)
        self.assertFalse(self.sink.flush_remaining_chunks())

    def test_resumed_speech_uses_its_wall_time_after_a_packet_gap(self):
        speech = self.sample * 8_000
        silence = b"\0" * len(speech)
        self.write(speech, 1)
        for _ in range(3):
            self.write(silence, 1)
        path, _ = self.sink.get_new_chunk_files()[self.user.id]
        self.read_wav(path, remove=True)

        self.now = 110.0
        self.write(speech, 1)
        self.write(silence, 1)
        self.write(silence, 1)
        ready = self.sink.get_new_chunk_files() or self.sink.get_new_chunk_files()
        path, started_at = ready[self.user.id]
        self.assertEqual(self.read_wav(path, remove=True), speech + silence * 2)
        self.assertEqual(started_at, 110.0)

    def test_flush_preserves_the_audio_on_both_sides_of_a_gap(self):
        first = self.sample * 8_000
        second = struct.pack("<hh", 900, -900) * 8_000
        self.write(first, 1)
        self.now = 110.0
        self.write(second, 1)

        chunks = self.sink.flush_remaining_chunks()
        self.assertEqual([(uid, start) for uid, _, start in chunks], [(self.user.id, 50.0), (self.user.id, 110.0)])
        self.assertEqual([self.read_wav(path, remove=True) for _, path, _ in chunks], [first, second])

    def test_short_speech_stays_available_across_a_packet_gap(self):
        speech = self.sample * 4_800
        self.write(speech, 0.6)
        self.now = 60.0
        self.write(speech, 0.6)

        ready = self.sink.get_new_chunk_files()
        self.assertEqual(set(ready), {self.user.id})
        path, started_at = ready[self.user.id]
        self.assertEqual(started_at, 50.0)
        self.assertEqual(self.read_wav(path, remove=True), speech)

        (uid, path, started_at), = self.sink.flush_remaining_chunks()
        self.assertEqual((uid, started_at), (self.user.id, 60.0))
        self.assertEqual(self.read_wav(path, remove=True), speech)

    def test_preview_offers_full_audio_after_partial_transcription(self):
        text_audio = self.sample * 8_000
        silence = b"\0" * len(text_audio)
        self.write(text_audio, 1)
        self.write(silence, 1)
        self.write(silence, 1)
        path, started_at = self.sink.get_new_chunk_files()[self.user.id]
        self.assertEqual(started_at, 50.0)
        self.assertEqual(self.read_wav(path, remove=True), text_audio + silence * 2)

        snapshot = self.sink.peek_files()
        self.assertEqual(set(snapshot), {self.user.id})
        self.assertEqual(self.read_wav(snapshot[self.user.id], remove=True), text_audio + silence * 2)
        self.assertFalse(self.sink.get_new_chunk_files())
        self.write(text_audio, 1)
        self.assertEqual(self.read_wav(self.sink.get_files()[self.user.id]), text_audio + silence * 2 + text_audio)


if __name__ == "__main__":
    unittest.main()
