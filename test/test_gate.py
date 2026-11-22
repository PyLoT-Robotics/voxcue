"""発話区間のヒステリシスと自己音ゲート（ROS / onnx 不要）。"""
import unittest

from auditory_cues.gate import SpeechGate


def feed(gate, prob, start_sec, count, frame_sec=0.032, robot_speaking=False,
         robot_speech_end_sec=None):
    active = None
    for index in range(count):
        now_sec = start_sec + (index + 1) * frame_sec
        active = gate.update(prob, now_sec, robot_speaking, robot_speech_end_sec)
    return active


class HysteresisTest(unittest.TestCase):
    def test_high_probability_shorter_than_150_ms_does_not_start(self):
        gate = SpeechGate()
        self.assertFalse(feed(gate, 0.9, 0.0, 4))
        self.assertFalse(gate.speech_active)
        self.assertIsNone(gate.onset_sec)

    def test_high_probability_for_150_ms_starts_and_onset_is_the_first_frame(self):
        gate = SpeechGate()
        self.assertTrue(feed(gate, 0.9, 0.0, 5))
        self.assertTrue(gate.speech_active)
        self.assertAlmostEqual(gate.onset_sec, 0.0)

    def test_exact_150_ms_with_50_ms_frames_starts(self):
        gate = SpeechGate(frame_sec=0.05)
        self.assertTrue(feed(gate, 0.9, 2.0, 3, frame_sec=0.05))
        self.assertAlmostEqual(gate.onset_sec, 2.0)

    def test_between_thresholds_keeps_the_active_state(self):
        gate = SpeechGate()
        self.assertTrue(feed(gate, 0.9, 0.0, 5))
        self.assertTrue(feed(gate, 0.4, 0.16, 10))
        self.assertTrue(gate.speech_active)

    def test_between_thresholds_does_not_start_when_inactive(self):
        gate = SpeechGate()
        self.assertFalse(feed(gate, 0.4, 0.0, 10))
        self.assertFalse(gate.speech_active)

    def test_speech_ends_after_min_silence(self):
        gate = SpeechGate()
        self.assertTrue(feed(gate, 0.9, 0.0, 5))
        self.assertTrue(feed(gate, 0.34, 0.16, 3))  # 96 ms < 128 ms
        self.assertTrue(gate.speech_active)
        self.assertFalse(feed(gate, 0.34, 0.256, 1))  # 4 フレーム = 128 ms
        self.assertFalse(gate.speech_active)
        self.assertIsNone(gate.onset_sec)

    def test_start_count_resets_when_probability_drops_below_start(self):
        gate = SpeechGate()
        self.assertFalse(feed(gate, 0.9, 0.0, 4))
        self.assertFalse(feed(gate, 0.4, 0.128, 1))  # 開始カウントをリセット
        self.assertFalse(feed(gate, 0.9, 0.16, 4))
        self.assertFalse(gate.speech_active)


class SelfAudioGateTest(unittest.TestCase):
    def test_no_onset_while_tts_is_playing(self):
        gate = SpeechGate()
        self.assertFalse(feed(gate, 0.9, 10.0, 10, robot_speaking=True,
                              robot_speech_end_sec=10.0))
        self.assertFalse(gate.speech_active)

    def test_no_onset_until_gate_sec_after_tts_end(self):
        gate = SpeechGate(gate_sec=0.3)
        self.assertFalse(feed(gate, 0.9, 10.0, 5, robot_speaking=True,
                              robot_speech_end_sec=10.0))
        # 10.29 はまだゲート内。10.322 から 5 フレーム (160 ms) で開始する。
        self.assertFalse(feed(gate, 0.9, 10.258, 1, robot_speech_end_sec=10.0))
        self.assertFalse(feed(gate, 0.9, 10.29, 4, robot_speech_end_sec=10.0))
        self.assertTrue(feed(gate, 0.9, 10.418, 1, robot_speech_end_sec=10.0))
        self.assertAlmostEqual(gate.onset_sec, 10.3, places=6)

    def test_gate_boundary_is_inclusive(self):
        gate = SpeechGate(gate_sec=0.3)
        self.assertTrue(gate.is_gate_closed(10.3, False, 10.0))
        self.assertFalse(gate.is_gate_closed(10.3001, False, 10.0))

    def test_tts_start_resets_existing_human_speech(self):
        gate = SpeechGate()
        self.assertTrue(feed(gate, 0.9, 0.0, 5))
        self.assertTrue(gate.speech_active)
        self.assertFalse(gate.update(0.9, 0.2, robot_speaking=True, robot_speech_end_sec=0.4))
        self.assertFalse(gate.speech_active)
        self.assertIsNone(gate.onset_sec)

    def test_on_tts_chunk_resets_speech(self):
        gate = SpeechGate()
        self.assertTrue(feed(gate, 0.9, 0.0, 5))
        gate.on_tts_chunk()
        self.assertFalse(gate.speech_active)
        self.assertIsNone(gate.onset_sec)


if __name__ == "__main__":
    unittest.main()
