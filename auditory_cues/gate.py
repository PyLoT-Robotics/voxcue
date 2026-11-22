"""発話区間のヒステリシスとロボット自身の音のゲート（ROS / onnx 非依存）。

状態機械:
  - 開始: vad_prob が start_threshold 以上で min_speech_ms 続いたら speech_active にする。
  - 終了: speech_active 中に vad_prob が end_threshold 未満で min_silence_ms 続いたら終了する。
  - end_threshold 以上 start_threshold 未満では状態を保つ（開始もしないし終了もしない）。
  - ロボットの TTS 再生中と、TTS 終了後 gate_sec はゲートを閉じ、発話の開始を出さない。
    ゲート中は開始カウントも進めない。

TTS 開始時の扱い:
  ゲートが開く前から始まっていた人の発話を途中で切るかどうかは、TTS 開始時に
  speech_active を偽にリセットする方を採用する（ロボットの声を人の声と取り違えないため）。
  on_tts_chunk() または update(robot_speaking=True) の遷移でリセットする。
"""
from __future__ import annotations

import math
from typing import Optional

FRAME_SEC = 512 / 16000.0
EPSILON = 1e-9


class SpeechGate:
    """VAD 確率のヒステリシスと自己音ゲート。時刻は ROS 時刻（秒）で渡す。"""

    def __init__(self, start_threshold: float = 0.5, end_threshold: float = 0.35,
                 min_speech_ms: float = 150.0, min_silence_ms: float = 128.0,
                 gate_sec: float = 0.3, frame_sec: float = FRAME_SEC) -> None:
        start_threshold = float(start_threshold)
        end_threshold = float(end_threshold)
        if not (0.0 <= end_threshold < start_threshold <= 1.0):
            raise ValueError(
                f"しきい値は 0 <= end < start <= 1: start={start_threshold}, end={end_threshold}")
        if float(min_speech_ms) < 0.0 or float(min_silence_ms) < 0.0 or float(gate_sec) < 0.0:
            raise ValueError("min_speech_ms / min_silence_ms / gate_sec は 0 以上")
        if float(frame_sec) <= 0.0:
            raise ValueError(f"frame_sec は正: {frame_sec}")
        self.start_threshold = start_threshold
        self.end_threshold = end_threshold
        self.min_speech_sec = float(min_speech_ms) / 1000.0
        self.min_silence_sec = float(min_silence_ms) / 1000.0
        self.gate_sec = float(gate_sec)
        self.frame_sec = float(frame_sec)
        self._speech_active = False
        self._onset_sec: Optional[float] = None
        self._start_run_sec: Optional[float] = None
        self._start_count_sec = 0.0
        self._silence_count_sec = 0.0
        self._last_robot_speaking = False

    @property
    def speech_active(self) -> bool:
        return self._speech_active

    @property
    def onset_sec(self) -> Optional[float]:
        """発話中なら開始時刻、そうでなければ None。"""
        return self._onset_sec if self._speech_active else None

    @property
    def start_count_sec(self) -> float:
        return self._start_count_sec

    @property
    def silence_count_sec(self) -> float:
        return self._silence_count_sec

    def reset_speech(self) -> None:
        """発話状態だけを初期化する（TTS 開始時にも使う）。"""
        self._speech_active = False
        self._onset_sec = None
        self._start_run_sec = None
        self._start_count_sec = 0.0
        self._silence_count_sec = 0.0

    def reset(self) -> None:
        self.reset_speech()
        self._last_robot_speaking = False

    def on_tts_chunk(self) -> None:
        """TTS の音声チャンクを受けたときに呼ぶ。人の発話状態を捨てる。"""
        self.reset_speech()
        self._last_robot_speaking = True

    def is_gate_closed(self, now_sec: float, robot_speaking: bool = False,
                       robot_speech_end_sec: Optional[float] = None) -> bool:
        """TTS 再生中、または TTS 終了後 gate_sec 以内なら True。"""
        if robot_speaking:
            return True
        if robot_speech_end_sec is None:
            return False
        return float(now_sec) <= float(robot_speech_end_sec) + self.gate_sec

    def update(self, prob: float, now_sec: float, robot_speaking: bool = False,
               robot_speech_end_sec: Optional[float] = None) -> bool:
        """1 フレーム分更新し、その後の speech_active を返す。

        now_sec はフレームの終了時刻。onset_sec は開始しきい値を最初に超えた
        フレームの開始時刻（ゲートが開く前ならゲートが開いた時刻）になる。
        """
        try:
            probability = float(prob)
        except (TypeError, ValueError, OverflowError):
            probability = 0.0
        if not math.isfinite(probability):
            probability = 0.0
        probability = max(0.0, min(1.0, probability))
        now_sec = float(now_sec)

        tts_started = bool(robot_speaking) and not self._last_robot_speaking
        self._last_robot_speaking = bool(robot_speaking)
        gated = self.is_gate_closed(now_sec, robot_speaking, robot_speech_end_sec)

        # TTS が始まったら、それまでの人の発話は切る。
        if tts_started or (gated and self._speech_active):
            self.reset_speech()

        if gated:
            # ゲート中は開始カウントを進めない。
            self._start_run_sec = None
            self._start_count_sec = 0.0
            return False

        if not self._speech_active:
            if probability >= self.start_threshold:
                if self._start_run_sec is None:
                    start_run_sec = now_sec - self.frame_sec
                    if robot_speech_end_sec is not None:
                        # ゲートが開く前の部分を onset にしない。
                        start_run_sec = max(
                            start_run_sec, float(robot_speech_end_sec) + self.gate_sec)
                    self._start_run_sec = start_run_sec
                self._start_count_sec += self.frame_sec
                if self._start_count_sec + EPSILON >= self.min_speech_sec:
                    self._speech_active = True
                    self._onset_sec = self._start_run_sec
                    self._start_run_sec = None
                    self._start_count_sec = 0.0
                    self._silence_count_sec = 0.0
            else:
                # 開始しきい値未満が続いたら「連続 150 ms」は成立しない。
                self._start_run_sec = None
                self._start_count_sec = 0.0
            return self._speech_active

        # 発話中。end_threshold 未満が min_silence_ms 続いたら終了。
        if probability < self.end_threshold:
            self._silence_count_sec += self.frame_sec
            if self._silence_count_sec + EPSILON >= self.min_silence_sec:
                self.reset_speech()
        else:
            # end_threshold 以上 start_threshold 未満では状態を保つ。
            self._silence_count_sec = 0.0
        return self._speech_active
