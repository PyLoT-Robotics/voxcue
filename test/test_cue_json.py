"""`/auditory/cue` のキーと型（ROS 不要）。"""
import json
import math
import unittest

from auditory_cues.cue import CUE_KEYS, build_cue, cue_to_json


class CueJsonTest(unittest.TestCase):
    def test_keys_and_types(self):
        cue = build_cue(12.5, 0.8, -24.0, True, 12.25, False)
        self.assertEqual(tuple(cue.keys()), CUE_KEYS)
        self.assertIsInstance(cue["stamp"], float)
        self.assertIsInstance(cue["vad_prob"], float)
        self.assertIsInstance(cue["energy_dbfs"], float)
        self.assertIsInstance(cue["speech_active"], bool)
        self.assertIsInstance(cue["speech_onset_sec"], float)
        self.assertIsInstance(cue["robot_speaking"], bool)

    def test_onset_is_null_when_not_speaking(self):
        cue = build_cue(1.0, 0.0, -100.0, False, 0.5, False)
        self.assertIsNone(cue["speech_onset_sec"])
        self.assertIsNone(json.loads(cue_to_json(cue))["speech_onset_sec"])

    def test_json_round_trip_and_no_nan(self):
        text = cue_to_json(build_cue(float("nan"), float("nan"), float("-inf"), False, None, False))
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        parsed = json.loads(text)
        self.assertTrue(math.isfinite(parsed["stamp"]))
        self.assertTrue(math.isfinite(parsed["vad_prob"]))
        self.assertTrue(math.isfinite(parsed["energy_dbfs"]))

    def test_vad_probability_is_clamped(self):
        self.assertEqual(build_cue(0.0, 2.0, 0.0, False, None, False)["vad_prob"], 1.0)
        self.assertEqual(build_cue(0.0, -1.0, 0.0, False, None, False)["vad_prob"], 0.0)


if __name__ == "__main__":
    unittest.main()
