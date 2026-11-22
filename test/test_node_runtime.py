"""偽の rclpy / 偽 VAD で auditory_cue_node の出力契約を確かめる（ROS 不要）。"""
import contextlib
import importlib
import json
import math
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

NODE_MODULE = "auditory_cues.auditory_cue_node"


class FakePublisher:
    def __init__(self):
        self.published = []

    def publish(self, message):
        self.published.append(message)


class FakeLogger:
    def __init__(self):
        self.records = []

    def _record(self, level):
        return lambda message: self.records.append((level, message))

    def __getattr__(self, level):
        return self._record(level)


class FakeRos:
    def __init__(self):
        self.clock_sec = 100.0
        self.parameter_overrides = {}
        self.nodes = []


def _build_modules(world):
    class Node:
        def __init__(self, name):
            self.name = name
            self.parameters = {}
            self.publishers = {}
            self.subscriptions = {}
            self.timers = []
            self.logger = FakeLogger()
            world.nodes.append(self)

        def declare_parameter(self, name, default):
            value = world.parameter_overrides.get(name, default)
            if type(value) is not type(default):
                raise TypeError(f"{name}: {type(default).__name__} に {type(value).__name__} が渡された")
            self.parameters[name] = value

        def get_parameter(self, name):
            return SimpleNamespace(value=self.parameters[name])

        def get_logger(self):
            return self.logger

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(world.clock_sec * 1e9)))

        def create_publisher(self, message_class, topic, depth):
            self.publishers[topic] = FakePublisher()
            return self.publishers[topic]

        def create_subscription(self, message_class, topic, callback, qos):
            self.subscriptions[topic] = callback

        def create_timer(self, period, callback):
            self.timers.append((period, callback))

        def destroy_node(self):
            pass

    class ExternalShutdownException(Exception):
        pass

    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda args=None, signal_handler_options=None: None
    rclpy.ok = lambda: True
    rclpy.spin_once = lambda node, timeout_sec=0.0: None
    rclpy.shutdown = lambda: None

    def add(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        return module

    modules = {
        "rclpy": rclpy,
        "rclpy.node": add("rclpy.node", Node=Node),
        "rclpy.qos": add("rclpy.qos", qos_profile_sensor_data=object()),
        "rclpy.signals": add("rclpy.signals", SignalHandlerOptions=SimpleNamespace(NO="NO")),
        "rclpy.executors": add("rclpy.executors", ExternalShutdownException=ExternalShutdownException),
        "audio_common_msgs": add("audio_common_msgs"),
        "audio_common_msgs.msg": add("audio_common_msgs.msg", AudioStamped=type("AudioStamped", (), {})),
        "std_msgs": add("std_msgs"),
        "std_msgs.msg": add("std_msgs.msg", String=type("String", (), {"__init__": lambda self: setattr(self, "data", "")})),
    }
    return modules


@contextlib.contextmanager
def fake_ros_world():
    world = FakeRos()
    with mock.patch.dict(sys.modules, _build_modules(world)):
        sys.modules.pop(NODE_MODULE, None)
        try:
            yield world, importlib.import_module(NODE_MODULE)
        finally:
            sys.modules.pop(NODE_MODULE, None)


class FakeVad:
    def __init__(self, probability=0.9):
        self.probability = probability
        self.frames = []
        self.resets = 0

    def prob(self, frame):
        self.frames.append(frame)
        return self.probability

    def reset(self):
        self.resets += 1


def _stamp(stamp_sec):
    sec = math.floor(stamp_sec)
    nanosec = int(round((stamp_sec - sec) * 1e9))
    if nanosec >= 1000000000:
        sec += 1
        nanosec = 0
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def audio_message(stamp_sec, samples=512, rate=16000, channels=1, format_id=1, value=0.1):
    fields = {name: [] for name in ("float32_data", "int16_data", "int8_data", "uint8_data", "int32_data")}
    if format_id == 1:
        fields["float32_data"] = [value] * samples
    elif format_id == 8:
        fields["int16_data"] = [int(value * 32768)] * samples
    else:
        fields["float32_data"] = [value] * samples
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(stamp_sec)),
        audio=SimpleNamespace(
            audio_data=SimpleNamespace(**fields),
            info=SimpleNamespace(format=format_id, channels=channels, rate=rate, chunk=samples),
        ),
    )


def make_node(world, module, probability=0.9, **overrides):
    world.parameter_overrides.update(overrides)
    vad = FakeVad(probability)
    node = module.AuditoryCueNode(vad=vad)
    return node, vad


def publish_cue(node):
    node._on_timer()
    return json.loads(node.publishers["/auditory/cue"].published[-1].data)


class AuditoryCueNodeTest(unittest.TestCase):
    def test_cue_is_published_without_audio(self):
        with fake_ros_world() as (world, module):
            node, _ = make_node(world, module)
            world.clock_sec = 100.0
            cue = publish_cue(node)
            self.assertEqual(tuple(cue.keys()), (
                "stamp", "vad_prob", "energy_dbfs", "speech_active",
                "speech_onset_sec", "robot_speaking"))
            self.assertEqual(cue["stamp"], 100.0)
            self.assertEqual(cue["vad_prob"], 0.0)
            self.assertEqual(cue["energy_dbfs"], -100.0)
            self.assertFalse(cue["speech_active"])
            self.assertIsNone(cue["speech_onset_sec"])
            self.assertFalse(cue["robot_speaking"])

    def test_high_vad_starts_speech_and_reports_onset(self):
        with fake_ros_world() as (world, module):
            node, vad = make_node(world, module, probability=0.9)
            for index in range(5):
                world.clock_sec = 10.0 + index * 0.032
                node._on_audio_in(audio_message(world.clock_sec))
            world.clock_sec = 10.0 + 5 * 0.032
            cue = publish_cue(node)
            self.assertTrue(cue["speech_active"])
            self.assertAlmostEqual(cue["speech_onset_sec"], 10.0)
            self.assertAlmostEqual(cue["vad_prob"], 0.9)
            self.assertAlmostEqual(cue["energy_dbfs"], 20.0 * math.log10(0.1))
            self.assertFalse(cue["robot_speaking"])
            self.assertEqual(len(vad.frames), 5)

    def test_long_chunks_keep_remainder_and_continuous_frame_times(self):
        with fake_ros_world() as (world, module):
            node, _ = make_node(world, module, probability=0.9)
            frame_ends = []
            original_process_frame = node._process_frame

            def record_frame(frame, frame_end_sec):
                frame_ends.append(frame_end_sec)
                original_process_frame(frame, frame_end_sec)

            node._process_frame = record_frame
            # 8000 サンプル = 0.5 s。前のチャンクの終了時刻から次の開始が 0.5 s 進む。
            for index in range(3):
                start_sec = index * 0.5
                world.clock_sec = start_sec
                node._on_audio_in(audio_message(start_sec, samples=8000))

            # 8000 -> 15 フレーム + 320 端数、次は 8320 -> 16 フレーム + 128 端数、
            # 最後は 8128 -> 15 フレーム + 448 端数。
            self.assertEqual(len(frame_ends), 46)
            self.assertAlmostEqual(frame_ends[0], 0.032)
            self.assertAlmostEqual(frame_ends[15], 0.512)
            self.assertAlmostEqual(frame_ends[31], 1.024)
            for previous, current in zip(frame_ends, frame_ends[1:]):
                self.assertAlmostEqual(current - previous, 0.032, places=9)
            self.assertEqual(node._chunker.pending_samples, 448)

    def test_tts_gate_suppresses_onset_until_gate_sec(self):
        with fake_ros_world() as (world, module):
            node, _ = make_node(world, module, probability=0.9)
            for index in range(5):
                world.clock_sec = 20.0 + index * 0.032
                node._on_audio_in(audio_message(world.clock_sec))
            self.assertTrue(publish_cue(node)["speech_active"])

            world.clock_sec = 20.16
            node._on_audio(audio_message(20.16, format_id=8))
            cue = publish_cue(node)
            self.assertTrue(cue["robot_speaking"])
            self.assertFalse(cue["speech_active"])
            self.assertIsNone(cue["speech_onset_sec"])

            # TTS 終了 20.192 + gate 0.3 = 20.492 までは開始しない。
            for index in range(10):
                world.clock_sec = 20.16 + index * 0.032
                node._on_audio_in(audio_message(world.clock_sec))
            world.clock_sec = 20.48
            cue = publish_cue(node)
            self.assertFalse(cue["speech_active"])
            self.assertIsNone(cue["speech_onset_sec"])

            # ゲートが開いた後の 5 フレーム (160 ms) で開始する。
            for index in range(5):
                world.clock_sec = 20.512 + index * 0.032
                node._on_audio_in(audio_message(world.clock_sec))
            world.clock_sec = 20.672
            cue = publish_cue(node)
            self.assertTrue(cue["speech_active"])
            self.assertAlmostEqual(cue["speech_onset_sec"], 20.512)

    def test_stale_audio_resets_vad_and_speech(self):
        with fake_ros_world() as (world, module):
            node, _ = make_node(world, module, probability=0.9)
            for index in range(5):
                world.clock_sec = 30.0 + index * 0.032
                node._on_audio_in(audio_message(world.clock_sec))
            self.assertTrue(publish_cue(node)["speech_active"])
            world.clock_sec += 1.0
            cue = publish_cue(node)
            self.assertEqual(cue["vad_prob"], 0.0)
            self.assertFalse(cue["speech_active"])
            self.assertIsNone(cue["speech_onset_sec"])

    def test_non_16k_chunk_is_dropped_with_warning(self):
        with fake_ros_world() as (world, module):
            node, _ = make_node(world, module, probability=0.9)
            world.clock_sec = 40.0
            node._on_audio_in(audio_message(40.0, rate=8000))
            self.assertTrue(any(level == "warn" and "rate" in message
                                for level, message in node.logger.records))
            cue = publish_cue(node)
            self.assertEqual(cue["vad_prob"], 0.0)
            self.assertFalse(cue["speech_active"])


if __name__ == "__main__":
    unittest.main()
