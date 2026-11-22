"""音声変換・チャンク分割・エネルギー（ROS / numpy 不要）。"""
import math
import unittest
from types import SimpleNamespace

from auditory_cues.audio import (
    AUDIO_DATA_FIELDS,
    AudioChunker,
    FRAME_SAMPLES,
    audio_data_to_float_mono,
    audio_sample_count,
    average_channels,
    energy_dbfs,
    split_frames,
)


def audio_data(**fields):
    values = {field: [] for field in AUDIO_DATA_FIELDS}
    values.update(fields)
    return SimpleNamespace(**values)


class AudioConversionTest(unittest.TestCase):
    def test_float32_is_used_and_clipped(self):
        data = audio_data(float32_data=[-2.0, -0.5, 0.0, 0.5, 2.0, float("nan")])
        self.assertEqual(audio_data_to_float_mono(data, 1, 1), [-1.0, -0.5, 0.0, 0.5, 1.0, 0.0])

    def test_int16_int8_uint8_int32_are_scaled(self):
        self.assertEqual(audio_data_to_float_mono(audio_data(int16_data=[-32768, 0, 16384]), 1),
                         [-1.0, 0.0, 0.5])
        self.assertEqual(audio_data_to_float_mono(audio_data(int8_data=[-128, 0, 64]), 1),
                         [-1.0, 0.0, 0.5])
        self.assertEqual(audio_data_to_float_mono(audio_data(uint8_data=[0, 128, 192]), 1),
                         [-1.0, 0.0, 0.5])
        self.assertEqual(audio_data_to_float_mono(audio_data(int32_data=[-2147483648, 0, 1073741824]), 1),
                         [-1.0, 0.0, 0.5])

    def test_format_selects_the_declared_field(self):
        data = audio_data(float32_data=[0.25], int16_data=[16384])
        self.assertEqual(audio_data_to_float_mono(data, 1, 1), [0.25])
        self.assertEqual(audio_data_to_float_mono(data, 1, 8), [0.5])

    def test_empty_float32_falls_back_to_another_type(self):
        data = audio_data(float32_data=[], int16_data=[32767])
        self.assertAlmostEqual(audio_data_to_float_mono(data, 1)[0], 32767 / 32768.0)

    def test_channels_are_averaged_to_mono(self):
        data = audio_data(int16_data=[16384, -16384, 8192, 8192])
        self.assertEqual(audio_data_to_float_mono(data, 2), [0.0, 0.25])
        self.assertEqual(average_channels([1.0, 0.0, 0.0, 1.0], 2), [0.5, 0.5])

    def test_sample_count_uses_the_first_non_empty_field(self):
        self.assertEqual(audio_sample_count(audio_data(float32_data=[0.0] * 7)), 7)
        self.assertEqual(audio_sample_count(audio_data(int16_data=[0] * 5)), 5)
        self.assertEqual(audio_sample_count(audio_data()), 0)


class ChunkerTest(unittest.TestCase):
    def test_non_512_chunks_are_joined(self):
        chunker = AudioChunker(FRAME_SAMPLES)
        self.assertEqual(chunker.push([0.0] * 300), [])
        self.assertEqual(chunker.pending_samples, 300)
        frames = chunker.push([1.0] * 300)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), FRAME_SAMPLES)
        self.assertEqual(chunker.pending_samples, 88)  # 600 - 512
        frames = chunker.push([2.0] * 424)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), FRAME_SAMPLES)
        self.assertEqual(chunker.pending_samples, 0)

    def test_two_channel_interleaved_chunks_are_averaged_then_split(self):
        chunker = AudioChunker(FRAME_SAMPLES)
        interleaved = [1.0, -1.0] * 300  # 300 mono サンプル
        frames = chunker.push(interleaved, channels=2)
        self.assertEqual(frames, [])
        self.assertEqual(chunker.pending_samples, 300)
        frames = chunker.push([0.5, 0.5] * 212, channels=2)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][:2], [0.0, 0.0])
        self.assertEqual(frames[0][300:], [0.5] * 212)
        self.assertEqual(chunker.pending_samples, 0)

    def test_split_frames_returns_complete_frames_only(self):
        frames = split_frames(range(FRAME_SAMPLES + 3), FRAME_SAMPLES)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), FRAME_SAMPLES)


class EnergyTest(unittest.TestCase):
    def test_silence_is_the_finite_floor(self):
        self.assertEqual(energy_dbfs([0.0] * FRAME_SAMPLES), -100.0)
        self.assertEqual(energy_dbfs([]), -100.0)
        self.assertEqual(energy_dbfs([float("nan")]), -100.0)

    def test_full_scale_and_half_scale(self):
        self.assertAlmostEqual(energy_dbfs([1.0] * FRAME_SAMPLES), 0.0)
        self.assertAlmostEqual(energy_dbfs([0.5] * FRAME_SAMPLES), 20.0 * math.log10(0.5))

    def test_custom_floor_is_respected(self):
        self.assertEqual(energy_dbfs([0.0], floor_dbfs=-80.0), -80.0)


if __name__ == "__main__":
    unittest.main()
