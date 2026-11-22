"""純関数モジュールとノードモジュールが ROS / onnxruntime 無しで import できること。"""
import os
import subprocess
import sys
import unittest

PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FORBIDDEN = ("rclpy", "onnxruntime", "huggingface_hub")

CHILD_SCRIPT = r"""
import sys

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("rclpy", "onnxruntime", "huggingface_hub",
                                      "audio_common_msgs", "std_msgs"):
            raise ImportError("blocked: " + fullname)
        return None

sys.meta_path.insert(0, Blocker())

import auditory_cues.audio
import auditory_cues.cue
import auditory_cues.gate
import auditory_cues.speech_interval
import auditory_cues.auditory_cue_node as node

loaded = sorted({name.split(".")[0] for name in sys.modules})
print(",".join(name for name in loaded if name in ("rclpy", "onnxruntime", "huggingface_hub")))
print(node._ROS_IMPORT_ERROR is not None)
print(node.Node is object)
print(node.AUDIO_IN_TOPIC)
print(node.TTS_AUDIO_TOPIC)
print(node.CUE_TOPIC)
print(node.DEFAULT_PARAMETERS["start_threshold"])
print(node.DEFAULT_PARAMETERS["end_threshold"])
print(node.DEFAULT_PARAMETERS["min_silence_ms"])
"""


class NoRosImportTest(unittest.TestCase):
    def test_pure_modules_and_node_import_without_ros_or_onnx(self):
        result = subprocess.run(
            [sys.executable, "-c", CHILD_SCRIPT], cwd=PACKAGE_ROOT,
            capture_output=True, text=True, check=True)
        lines = result.stdout.rstrip("\n").split("\n")
        self.assertEqual(lines[0], "")
        self.assertEqual(lines[1], "True")
        self.assertEqual(lines[2], "True")
        self.assertEqual(lines[3:], [
            "/audio/in", "/audio", "/auditory/cue", "0.5", "0.35", "128"])

    def test_pure_modules_do_not_mention_ros_or_onnx_imports(self):
        for name in ("audio.py", "cue.py", "gate.py", "speech_interval.py"):
            with open(os.path.join(PACKAGE_ROOT, "auditory_cues", name), encoding="utf-8") as source_file:
                source = source_file.read()
            for forbidden in FORBIDDEN:
                self.assertNotIn(f"import {forbidden}", source, name)
                self.assertNotIn(f"from {forbidden}", source, name)


if __name__ == "__main__":
    unittest.main()
