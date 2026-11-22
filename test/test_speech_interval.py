"""ロボット TTS の発話区間（gaze_arbitration と同じ規則。ROS 不要）。"""
import unittest

from auditory_cues.speech_interval import (
    CHUNK_GAP_SEC,
    MAX_SPEECH_END_AHEAD_SEC,
    chunk_end_sec,
    extend_speech_end,
    is_speech_active,
)


class SpeechIntervalTest(unittest.TestCase):
    def test_chunk_end_uses_samples_channels_and_rate(self):
        self.assertAlmostEqual(chunk_end_sec(10.0, 512, 1, 16000), 10.032)
        self.assertAlmostEqual(chunk_end_sec(10.0, 1024, 2, 16000), 10.032)
        self.assertAlmostEqual(chunk_end_sec(10.0, 0, 1, 16000), 10.0)

    def test_gap_up_to_0_2_sec_is_continued_speech(self):
        self.assertEqual(CHUNK_GAP_SEC, 0.2)
        self.assertTrue(is_speech_active(10.2, 10.0))
        self.assertFalse(is_speech_active(10.2001, 10.0))

    def test_end_is_capped_at_now_plus_120_sec(self):
        self.assertEqual(extend_speech_end(0.0, 10.0 ** 9, 5.0), 5.0 + MAX_SPEECH_END_AHEAD_SEC)
        self.assertEqual(extend_speech_end(10.0, 10.01, 10.0), 10.01)
        self.assertEqual(extend_speech_end(10.0, 9.99, 10.0), 10.0)


if __name__ == "__main__":
    unittest.main()
