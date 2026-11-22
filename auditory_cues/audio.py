"""音声の変換・チャンク分割・エネルギー（ROS / onnxruntime 非依存）。

`/audio/in` は audio_common_msgs/AudioStamped で、実機の audio_capturer は
format 1 (PortAudio の paFloat32) / mono / 16000 Hz / chunk 512 を出す。
ここではその前提を固定せず、どの型のフィールドでも [-1, 1] の float に直し、
channels > 1 ならチャンネル平均で mono にしてから 512 サンプルずつ切り出す。
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence

SAMPLE_RATE_HZ = 16000
FRAME_SAMPLES = 512
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE_HZ
ENERGY_FLOOR_DBFS = -100.0

# AudioData の型付きフィールド。format が分からないときはこの順で最初の非空を使う。
AUDIO_DATA_FIELDS = ("float32_data", "int16_data", "int8_data", "uint8_data", "int32_data")

# PortAudio の PaSampleFormat。audio_common_msgs/AudioInfo.format に入る。
PA_FLOAT32 = 1
PA_INT32 = 2
PA_INT16 = 8
PA_INT8 = 16
PA_UINT8 = 32
FORMAT_TO_FIELD = {
    PA_FLOAT32: "float32_data",
    PA_INT32: "int32_data",
    PA_INT16: "int16_data",
    PA_INT8: "int8_data",
    PA_UINT8: "uint8_data",
}


def _clip(value: float) -> float:
    """非有限値も含めて [-1, 1] に収める（NaN は無音扱い）。"""
    if not math.isfinite(value):
        if math.isnan(value):
            return 0.0
        return 1.0 if value > 0.0 else -1.0
    return max(-1.0, min(1.0, value))


def _float_value(value) -> float:
    try:
        return _clip(float(value))
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _int_value(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def audio_sample_count(audio_data) -> int:
    """AudioData の標本数（チャンネル込み）。最初の非空フィールドだけを数える。"""
    for field in AUDIO_DATA_FIELDS:
        values = getattr(audio_data, field, None)
        if values is not None and len(values) > 0:
            return len(values)
    return 0


def _selected_field(audio_data, format_id: Optional[int]) -> Optional[str]:
    if format_id is not None:
        field = FORMAT_TO_FIELD.get(int(format_id))
        if field is not None:
            values = getattr(audio_data, field, None)
            if values is not None and len(values) > 0:
                return field
    for field in AUDIO_DATA_FIELDS:
        values = getattr(audio_data, field, None)
        if values is not None and len(values) > 0:
            return field
    return None


def _field_to_float(field: str, values) -> List[float]:
    if field == "float32_data":
        return [_float_value(value) for value in values]
    if field == "int16_data":
        return [_clip(_int_value(value) / 32768.0) for value in values]
    if field == "int8_data":
        return [_clip(_int_value(value) / 128.0) for value in values]
    if field == "uint8_data":
        return [_clip((_int_value(value) - 128) / 128.0) for value in values]
    if field == "int32_data":
        return [_clip(_int_value(value) / 2147483648.0) for value in values]
    return []


def average_channels(samples: Sequence[float], channels: int) -> List[float]:
    """インターリーブされたサンプルをチャンネル平均で mono にする。

    チャンネル数に満たない端数は捨てる（AudioStamped は通常チャンネル数の倍数）。
    """
    if channels <= 1:
        return [_float_value(value) for value in samples]
    mono = []
    for start in range(0, len(samples) - channels + 1, channels):
        mono.append(_clip(sum(_float_value(value) for value in samples[start:start + channels]) / channels))
    return mono


def audio_data_to_float_mono(audio_data, channels: int = 1,
                             format_id: Optional[int] = None) -> List[float]:
    """AudioData を [-1, 1] の mono float 列にする。

    format_id が分かる場合はその型を優先し、無ければ最初の非空フィールドを使う。
    どの型でも値の範囲は [-1, 1] に丸める。
    """
    field = _selected_field(audio_data, format_id)
    if field is None:
        return []
    return average_channels(_field_to_float(field, getattr(audio_data, field)), channels)


def split_frames(samples: Iterable[float], frame_size: int = FRAME_SAMPLES):
    """サンプル列を frame_size ごとに切る（最後の端数は返さない）。"""
    values = [_float_value(value) for value in samples]
    return [values[start:start + frame_size] for start in range(0, len(values) - frame_size + 1, frame_size)]


class AudioChunker:
    """可変長チャンクを貯め、frame_size サンプルずつ取り出す。

    push() は 0 個以上のフレームを返す。512 でない長さの AudioStamped が来ても、
    前のチャンクの端数とつなげて 512 サンプルにしてから処理できる。
    """

    def __init__(self, frame_size: int = FRAME_SAMPLES) -> None:
        frame_size = int(frame_size)
        if frame_size <= 0:
            raise ValueError(f"frame_size は正の整数: {frame_size}")
        self._frame_size = frame_size
        self._buffer: List[float] = []

    @property
    def frame_size(self) -> int:
        return self._frame_size

    @property
    def pending_samples(self) -> int:
        return len(self._buffer)

    def reset(self) -> None:
        self._buffer.clear()

    def push(self, samples: Iterable[float], channels: int = 1) -> List[List[float]]:
        """サンプルを追加し、完成したフレームを返す。channels > 1 なら平均して mono にする。"""
        self._buffer.extend(average_channels(list(samples), channels))
        frames = []
        while len(self._buffer) >= self._frame_size:
            frames.append(self._buffer[:self._frame_size])
            del self._buffer[:self._frame_size]
        return frames


def energy_dbfs(samples: Iterable[float], floor_dbfs: float = ENERGY_FLOOR_DBFS) -> float:
    """RMS の dBFS。無音・空・非有限は floor_dbfs（既定 -100.0）に丸める。"""
    values = [_float_value(value) for value in samples]
    if not values:
        return float(floor_dbfs)
    mean_square = sum(value * value for value in values) / len(values)
    if not math.isfinite(mean_square) or mean_square <= 0.0:
        return float(floor_dbfs)
    dbfs = 10.0 * math.log10(mean_square)
    if not math.isfinite(dbfs):
        return float(floor_dbfs)
    return max(float(floor_dbfs), dbfs)
