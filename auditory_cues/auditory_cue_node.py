"""常時動く発話検出ノード `auditory_cue_node` (Issue #263)。

`/audio/in` を 32 ms (512 サンプル) ずつ処理し、Silero VAD の発話確率と
エネルギー、ヒステリシス後の発話区間を `/auditory/cue` に 20 Hz で出す。
`/audio` (ロボット自身の TTS) の再生中と終了後 gate_sec は、人の発話の開始を出さない。
見えない話者の判定は GAL 側の責務なので、このノードでは行わない。
"""
from __future__ import annotations

import math
import signal
import time
from typing import Optional

from .audio import (
    AudioChunker,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    audio_data_to_float_mono,
    audio_sample_count,
    energy_dbfs,
)
from .cue import build_cue, cue_to_json
from .gate import SpeechGate
from .silero_vad import SileroVad
from .speech_interval import (
    chunk_end_sec,
    extend_speech_end,
    is_speech_active,
)

try:
    import rclpy
    from audio_common_msgs.msg import AudioStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
except ImportError as error:  # ROS 無しでも純関数の試験・import を壊さない
    rclpy = None
    AudioStamped = None
    String = None
    Node = object
    qos_profile_sensor_data = 10
    SignalHandlerOptions = None
    ExternalShutdownException = Exception
    _ROS_IMPORT_ERROR = error
else:
    _ROS_IMPORT_ERROR = None

AUDIO_IN_TOPIC = "/audio/in"
TTS_AUDIO_TOPIC = "/audio"
CUE_TOPIC = "/auditory/cue"
WARN_INTERVAL_SEC = 10.0
VAD_RETRY_INTERVAL_SEC = 10.0
SPIN_TIMEOUT_SEC = 0.1

DEFAULT_PARAMETERS = {
    "model_repo": "mgonzs13/silero-vad-onnx",
    "model_filename": "silero_vad.onnx",
    "model_path": "",
    "sample_rate": SAMPLE_RATE_HZ,
    "start_threshold": 0.5,
    "end_threshold": 0.35,
    "min_speech_ms": 150,
    "min_silence_ms": 128,
    "gate_sec": 0.3,
    "audio_stale_sec": 0.5,
    "publish_rate_hz": 20.0,
    "energy_floor_dbfs": -100.0,
}


class AuditoryCueNode(Node):
    def __init__(self, vad=None) -> None:
        if _ROS_IMPORT_ERROR is not None:
            raise RuntimeError(f"ROS の import に失敗した: {_ROS_IMPORT_ERROR}")
        super().__init__("auditory_cue_node")
        self._declare_parameters()
        self._read_parameters()

        self._chunker = AudioChunker(FRAME_SAMPLES)
        self._gate = SpeechGate(
            start_threshold=self._start_threshold,
            end_threshold=self._end_threshold,
            min_speech_ms=self._min_speech_ms,
            min_silence_ms=self._min_silence_ms,
            gate_sec=self._gate_sec,
            frame_sec=FRAME_SAMPLES / float(self._sample_rate),
        )
        self._vad = vad if vad is not None else self._create_vad()
        self._last_vad_attempt_sec: Optional[float] = None

        self._last_audio_sec: Optional[float] = None
        self._last_chunk_end_sec: Optional[float] = None
        self._latest_vad_prob = 0.0
        self._latest_energy_dbfs = self._energy_floor_dbfs
        self._latest_speech_active = False
        self._latest_speech_onset_sec: Optional[float] = None
        self._robot_speech_end_sec = -math.inf
        self._warning_last_sec: dict = {}

        self._create_interfaces()

    # ------------------------------------------------------------------ setup
    def _declare_parameters(self) -> None:
        for name, default in DEFAULT_PARAMETERS.items():
            self.declare_parameter(name, default)

    def _read_parameters(self) -> None:
        self._model_repo = str(self.get_parameter("model_repo").value)
        self._model_filename = str(self.get_parameter("model_filename").value)
        self._model_path = str(self.get_parameter("model_path").value)
        self._sample_rate = int(self.get_parameter("sample_rate").value)
        self._start_threshold = float(self.get_parameter("start_threshold").value)
        self._end_threshold = float(self.get_parameter("end_threshold").value)
        self._min_speech_ms = int(self.get_parameter("min_speech_ms").value)
        self._min_silence_ms = int(self.get_parameter("min_silence_ms").value)
        self._gate_sec = float(self.get_parameter("gate_sec").value)
        self._audio_stale_sec = float(self.get_parameter("audio_stale_sec").value)
        self._publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self._energy_floor_dbfs = float(self.get_parameter("energy_floor_dbfs").value)
        if self._sample_rate <= 0:
            raise ValueError(f"sample_rate は正: {self._sample_rate}")
        if not math.isfinite(self._publish_rate_hz) or self._publish_rate_hz <= 0.0:
            raise ValueError(f"publish_rate_hz は正の有限値: {self._publish_rate_hz}")
        if not math.isfinite(self._audio_stale_sec) or self._audio_stale_sec < 0.0:
            raise ValueError(f"audio_stale_sec は 0 以上の有限値: {self._audio_stale_sec}")
        if not math.isfinite(self._energy_floor_dbfs):
            raise ValueError(f"energy_floor_dbfs が有限でない: {self._energy_floor_dbfs}")

    def _create_vad(self):
        try:
            return SileroVad(
                model_repo=self._model_repo,
                model_filename=self._model_filename,
                model_path=self._model_path,
                sample_rate=self._sample_rate,
                frame_samples=FRAME_SAMPLES,
                logger=self.get_logger(),
            )
        except Exception as error:  # モデル取得失敗でもノードは動かし、後で再試行する
            self.get_logger().error(f"Silero VAD を初期化できなかった: {error!r}")
            return None

    def _ensure_vad(self) -> None:
        if self._vad is not None:
            return
        now = self.now_sec()
        if (self._last_vad_attempt_sec is not None
                and now - self._last_vad_attempt_sec < VAD_RETRY_INTERVAL_SEC):
            return
        self._last_vad_attempt_sec = now
        self._vad = self._create_vad()

    def _create_interfaces(self) -> None:
        self._publisher = self.create_publisher(String, CUE_TOPIC, 10)
        self.create_subscription(
            AudioStamped, AUDIO_IN_TOPIC, self._on_audio_in, qos_profile_sensor_data)
        self.create_subscription(
            AudioStamped, TTS_AUDIO_TOPIC, self._on_audio, qos_profile_sensor_data)
        self.create_timer(1.0 / self._publish_rate_hz, self._on_timer)

    # ----------------------------------------------------------------- helpers
    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def warn_throttled(self, kind: str, message: str) -> None:
        """同じ種類の警告を WARN_INTERVAL_SEC に 1 回だけ出す。"""
        now = time.monotonic()
        last = self._warning_last_sec.get(kind)
        if last is not None and now - last < WARN_INTERVAL_SEC:
            return
        self._warning_last_sec[kind] = now
        self.get_logger().warn(message)

    @staticmethod
    def _stamp_sec(message) -> float:
        stamp = message.header.stamp
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _as_numpy_frame(self, frame):
        try:
            import numpy as np  # numpy はノードの実行時だけ使う
        except ImportError:
            return frame  # 偽 VAD の試験など numpy が無い環境向け
        return np.asarray(frame, dtype=np.float32)

    # --------------------------------------------------------------- callbacks
    def _on_audio_in(self, message) -> None:
        try:
            self._handle_audio_in(message)
        except Exception as error:  # 不正な入力でノードを止めない
            self.warn_throttled("audio_in", f"/audio/in を処理できなかった: {error!r}")

    def _handle_audio_in(self, message) -> None:
        info = message.audio.info
        rate = int(getattr(info, "rate", 0) or 0)
        if rate != self._sample_rate:
            self.warn_throttled(
                "rate", f"/audio/in の rate が {rate} Hz（{self._sample_rate} Hz 以外）なので捨てる")
            return
        channels = int(getattr(info, "channels", 1) or 1)
        if channels <= 0:
            self.warn_throttled("channels", f"/audio/in の channels が不正: {channels}")
            return
        format_id = getattr(info, "format", None)
        samples = audio_data_to_float_mono(message.audio.audio_data, channels, format_id)
        if not samples:
            return

        start_sec = self._stamp_sec(message)
        if not math.isfinite(start_sec):
            self.warn_throttled("stamp", f"/audio/in の stamp が有限でない: {start_sec}")
            return
        # 長時間の空き・stamp の巻き戻りでは、古い端数を新しい音声と混ぜない。
        # 前のチャンクの終了時刻と比べる（長いチャンクを開始時刻だけで判定しない）。
        current_chunk_end_sec = chunk_end_sec(start_sec, len(samples), 1, self._sample_rate)
        if (self._last_chunk_end_sec is not None
                and (start_sec > self._last_chunk_end_sec + 0.2
                     or start_sec < self._last_chunk_end_sec - 0.2)):
            self._chunker.reset()
        self._last_chunk_end_sec = current_chunk_end_sec

        pending_before = self._chunker.pending_samples
        frames = self._chunker.push(samples)
        self._last_audio_sec = self.now_sec()
        frame_sec = FRAME_SAMPLES / float(self._sample_rate)
        first_frame_end_sec = start_sec - pending_before / float(self._sample_rate) + frame_sec
        for index, frame in enumerate(frames):
            self._process_frame(frame, first_frame_end_sec + index * frame_sec)

    def _process_frame(self, frame, frame_end_sec: float) -> None:
        probability = self._vad_prob(frame)
        energy = energy_dbfs(frame, self._energy_floor_dbfs)
        self._latest_vad_prob = probability
        self._latest_energy_dbfs = energy
        robot_speaking = is_speech_active(frame_end_sec, self._robot_speech_end_sec)
        active = self._gate.update(
            probability, frame_end_sec, robot_speaking, self._robot_speech_end_sec)
        self._latest_speech_active = active
        self._latest_speech_onset_sec = self._gate.onset_sec

    def _vad_prob(self, frame) -> float:
        if self._vad is None:
            self._ensure_vad()
            if self._vad is None:
                return 0.0
        try:
            return float(self._vad.prob(self._as_numpy_frame(frame)))
        except Exception as error:
            self.warn_throttled("vad", f"VAD の推論に失敗した: {error!r}")
            try:
                self._vad.reset()
            except Exception:
                pass
            return 0.0

    def _on_audio(self, message) -> None:
        try:
            self._handle_tts_audio(message)
        except Exception as error:
            self.warn_throttled("tts_audio", f"/audio を処理できなかった: {error!r}")

    def _handle_tts_audio(self, message) -> None:
        info = message.audio.info
        samples = audio_sample_count(message.audio.audio_data)
        if samples <= 0:
            return
        channels = max(1, int(getattr(info, "channels", 1) or 1))
        rate = max(1, int(getattr(info, "rate", self._sample_rate) or self._sample_rate))
        start_sec = self._stamp_sec(message)
        if not math.isfinite(start_sec):
            self.warn_throttled("tts_stamp", f"/audio の stamp が有限でない: {start_sec}")
            return
        end_sec = chunk_end_sec(start_sec, samples, channels, rate)
        self._robot_speech_end_sec = extend_speech_end(
            self._robot_speech_end_sec, end_sec, self.now_sec())
        # ロボットの声を人の声と取り違えないよう、TTS 開始時に人の発話状態を捨てる。
        self._gate.on_tts_chunk()
        self._latest_speech_active = False
        self._latest_speech_onset_sec = None

    def _on_timer(self) -> None:
        try:
            self._publish_cue()
        except Exception as error:
            self.warn_throttled("timer", f"/auditory/cue を出せなかった: {error!r}")

    def _publish_cue(self) -> None:
        now = self.now_sec()
        stale = (self._last_audio_sec is None
                 or now - self._last_audio_sec >= self._audio_stale_sec)
        if stale:
            # 音声が来ていない間は VAD を 0、発話を偽にする。再開時に前の端数を混ぜない。
            self._gate.reset_speech()
            self._chunker.reset()
            vad_prob = 0.0
            energy = self._energy_floor_dbfs
            self._latest_speech_active = False
            self._latest_speech_onset_sec = None
        else:
            vad_prob = self._latest_vad_prob
            energy = self._latest_energy_dbfs
        robot_speaking = is_speech_active(now, self._robot_speech_end_sec)
        cue = build_cue(
            now, vad_prob, energy, self._latest_speech_active,
            self._latest_speech_onset_sec, robot_speaking)
        message = String()
        message.data = cue_to_json(cue)
        self._publisher.publish(message)


def main(args=None) -> None:
    if rclpy is None:
        raise RuntimeError(f"ROS の import に失敗した: {_ROS_IMPORT_ERROR}")
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stop_requested = False

    def request_stop(signal_number, frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = None
    try:
        node = AuditoryCueNode()
        while not stop_requested and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=SPIN_TIMEOUT_SEC)
    except ExternalShutdownException:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
