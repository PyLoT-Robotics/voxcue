"""ロボット自身の TTS 発話区間の判定（ROS 非依存）。

出典: tasks/gaze_arbitration/gaze_arbitration/core/speech_interval.py と
tasks/gaze_arbitration/gaze_arbitration/gal_node.py の `_on_audio`。
/audio は 1 発話を複数チャンクで実時間 publish するので、チャンク間の隙間が
CHUNK_GAP_SEC 以下なら発話が続いているとみなす。gaze_arbitration には依存しない。
"""
from __future__ import annotations

CHUNK_GAP_SEC = 0.2  # チャンク間の隙間がこれ以下なら発話中
MAX_SPEECH_END_AHEAD_SEC = 120.0  # 壊れた stamp で永久に発話中にしない上限


def chunk_end_sec(start_sec: float, sample_count: int, channels: int = 1, rate: int = 16000) -> float:
    """AudioStamped の終了時刻 = header.stamp + 標本数 / チャンネル / rate。"""
    return float(start_sec) + float(sample_count) / max(1, int(channels)) / max(1, int(rate))


def extend_speech_end(speech_end_sec: float, chunk_end_sec: float, now_sec: float) -> float:
    """チャンクの終了時刻を取り込んだ発話終了時刻。now_sec + MAX_SPEECH_END_AHEAD_SEC を超える終了は切る。"""
    return max(speech_end_sec, min(chunk_end_sec, now_sec + MAX_SPEECH_END_AHEAD_SEC))


def is_speech_active(now_sec: float, speech_end_sec: float) -> bool:
    """発話終了時刻から CHUNK_GAP_SEC までは、次のチャンクが来る可能性があるので発話中とする。"""
    return now_sec <= speech_end_sec + CHUNK_GAP_SEC
