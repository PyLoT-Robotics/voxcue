"""`/auditory/cue` の JSON 生成（ROS 非依存）。

キー名と型は読む側 (GAL) の契約に合わせて固定する:
  stamp: float, vad_prob: float, energy_dbfs: float,
  speech_active: bool, speech_onset_sec: float | null, robot_speaking: bool
"""
from __future__ import annotations

import json
import math
from typing import Optional

CUE_KEYS = (
    "stamp",
    "vad_prob",
    "energy_dbfs",
    "speech_active",
    "speech_onset_sec",
    "robot_speaking",
)
ENERGY_FLOOR_DBFS = -100.0


def _finite_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def build_cue(stamp: float, vad_prob: float, energy_dbfs: float, speech_active: bool,
              speech_onset_sec: Optional[float], robot_speaking: bool) -> dict:
    """cue の辞書を作る。発話中でなければ speech_onset_sec は null にする。"""
    active = bool(speech_active)
    onset = None
    if active and speech_onset_sec is not None:
        onset = _finite_float(speech_onset_sec, 0.0)
    return {
        "stamp": _finite_float(stamp, 0.0),
        "vad_prob": max(0.0, min(1.0, _finite_float(vad_prob, 0.0))),
        "energy_dbfs": _finite_float(energy_dbfs, ENERGY_FLOOR_DBFS),
        "speech_active": active,
        "speech_onset_sec": onset,
        "robot_speaking": bool(robot_speaking),
    }


def cue_to_json(cue: dict) -> str:
    """cue の辞書を 1 行 JSON にする（NaN / Infinity は出さない）。"""
    return json.dumps(cue, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
