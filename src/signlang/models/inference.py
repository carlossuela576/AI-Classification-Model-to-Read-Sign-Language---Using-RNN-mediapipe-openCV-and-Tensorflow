"""TFLite inference wrappers used by the live demo."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import numpy as np


def read_labels(path) -> List[str]:
    """Read a one-column label CSV (tolerates a UTF-8 BOM)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row[0] for row in csv.reader(f) if row]


def _make_interpreter(model_path, num_threads):
    try:
        from tflite_runtime.interpreter import Interpreter  # lightweight, optional
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(model_path), num_threads=num_threads)


class _TFLiteClassifier:
    def __init__(self, model_path, num_threads: int = 1):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        self.interpreter = _make_interpreter(model_path, num_threads)
        self.interpreter.allocate_tensors()
        self._in = self.interpreter.get_input_details()[0]["index"]
        self._out = self.interpreter.get_output_details()[0]["index"]

    def _scores(self, features: Sequence[float]) -> np.ndarray:
        self.interpreter.set_tensor(self._in, np.array([features], dtype=np.float32))
        self.interpreter.invoke()
        return np.squeeze(self.interpreter.get_tensor(self._out))


class KeyPointClassifier(_TFLiteClassifier):
    def __call__(self, landmark_list: Sequence[float]) -> int:
        return int(np.argmax(self._scores(landmark_list)))


class PointHistoryClassifier(_TFLiteClassifier):
    def __init__(self, model_path, score_th: float = 0.5, invalid_value: int = 0,
                 num_threads: int = 1):
        super().__init__(model_path, num_threads)
        self.score_th = score_th
        self.invalid_value = invalid_value

    def __call__(self, point_history: Sequence[float]) -> int:
        scores = self._scores(point_history)
        idx = int(np.argmax(scores))
        return self.invalid_value if scores[idx] < self.score_th else idx
