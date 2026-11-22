"""Silero VAD (onnxruntime, CPU) の小さなラッパー。

onnxruntime と huggingface_hub はこのクラスの中で遅延 import する。したがって
ROS も onnxruntime も無い環境でも、このモジュールの import 自体は失敗しない
（モデルを実際に作るときだけ依存が要る）。

入力は Silero v5 の [1, 64 + 512]（直前 64 サンプルの文脈 + 512 サンプル）、
state [2, 1, 128] float32、sr int64。入力名はセッションから確かめる。
"""
from __future__ import annotations

from typing import Optional

CONTEXT_SIZE = 64
STATE_SHAPE = (2, 1, 128)
SAMPLE_RATE_HZ = 16000
FRAME_SAMPLES = 512


def _meta_name(meta) -> str:
    return meta["name"] if isinstance(meta, dict) else meta.name


def _meta_shape(meta):
    return meta["shape"] if isinstance(meta, dict) else getattr(meta, "shape", ())


class SileroVad:
    """`prob(frame) -> float` と `reset()` だけを持つ VAD インターフェース。"""

    def __init__(self, model_repo: str = "mgonzs13/silero-vad-onnx",
                 model_filename: str = "silero_vad.onnx", model_path: str = "",
                 sample_rate: int = SAMPLE_RATE_HZ, frame_samples: int = FRAME_SAMPLES,
                 session=None, logger=None) -> None:
        import numpy as np  # numpy は純関数側の依存にしない

        self._np = np
        self.model_repo = str(model_repo)
        self.model_filename = str(model_filename)
        self.model_path = str(model_path)
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self._logger = logger
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SIZE, dtype=np.float32)
        self._sr = np.asarray([self.sample_rate], dtype=np.int64)
        self._session = session if session is not None else self._create_session()
        self._bind_session()

    def _create_session(self):
        """モデルを取得して CPU の ONNX セッションを作る（ここで初めて重い import をする）。"""
        import onnxruntime

        path = self.model_path
        if not path:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=self.model_repo, filename=self.model_filename)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model_path = str(path)
        if self._logger is not None:
            self._logger.info(f"Silero VAD モデルを読み込む: {self.model_path}")
        return onnxruntime.InferenceSession(
            self.model_path, sess_options=options, providers=["CPUExecutionProvider"])

    def _bind_session(self) -> None:
        inputs = list(self._session.get_inputs())
        names = [_meta_name(meta) for meta in inputs]
        shapes = {_meta_name(meta): tuple(_meta_shape(meta) or ()) for meta in inputs}

        def find(preferred, rank):
            for name in preferred:
                if name in names:
                    return name
            for name in names:
                if len(shapes.get(name, ())) == rank:
                    return name
            return None

        self._input_name = find(("input", "input_1"), 2)
        self._state_name = find(("state", "state_in"), 3)
        self._sr_name = find(("sr", "sample_rate"), 1)
        if self._input_name is None or self._state_name is None or self._sr_name is None:
            raise ValueError(
                f"Silero VAD の入力名を決められない: names={names}, shapes={shapes}")

        outputs = list(self._session.get_outputs())
        output_names = [_meta_name(meta) for meta in outputs]
        self._output_index = output_names.index("output") if "output" in output_names else 0
        self._state_output_index: Optional[int] = None
        for candidate in ("stateN", "state_out", "state"):
            if candidate in output_names:
                self._state_output_index = output_names.index(candidate)
                break
        if self._state_output_index is None and len(outputs) > 1:
            self._state_output_index = 1 if self._output_index == 0 else 0

    @property
    def session(self):
        return self._session

    def reset(self) -> None:
        """文脈と state を 0 に戻す（発話区間の切れ目や VAD の再初期化に使う）。"""
        self._state[...] = 0.0
        self._context[...] = 0.0

    def prob(self, frame) -> float:
        """512 サンプル（16 kHz で 32 ms）の VAD 発話確率を返す。"""
        np = self._np
        values = np.asarray(frame, dtype=np.float32).reshape(-1)
        if values.size != self.frame_samples:
            raise ValueError(
                f"VAD のフレーム長が {self.frame_samples} でない: {values.size}")
        model_input = np.concatenate((self._context, values)).reshape(1, -1)
        feeds = {
            self._input_name: model_input,
            self._state_name: self._state,
            self._sr_name: self._sr,
        }
        outputs = self._session.run(None, feeds)
        probability = float(np.asarray(outputs[self._output_index]).reshape(-1)[0])
        if self._state_output_index is not None and self._state_output_index < len(outputs):
            self._state = np.asarray(
                outputs[self._state_output_index], dtype=np.float32).reshape(STATE_SHAPE).copy()
        self._context = values[-CONTEXT_SIZE:].copy()
        return probability
