"""Keras model builders; architectures match the original notebooks."""
from __future__ import annotations

from signlang.config import KEYPOINT_DIM, POINT_DIM, POINT_HISTORY_DIM, TIME_STEPS


def _layers():
    import tensorflow as tf
    return tf.keras.layers, tf.keras.models


def build_keypoint_mlp(num_classes: int):
    layers, models = _layers()
    return models.Sequential([
        layers.Input((KEYPOINT_DIM,)),
        layers.Dropout(0.2),
        layers.Dense(20, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(10, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])


def build_point_history_mlp(num_classes: int):
    layers, models = _layers()
    return models.Sequential([
        layers.Input((POINT_HISTORY_DIM,)),
        layers.Dropout(0.2),
        layers.Dense(24, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])


def build_point_history_lstm(num_classes: int):
    layers, models = _layers()
    return models.Sequential([
        layers.Input((POINT_HISTORY_DIM,)),
        layers.Reshape((TIME_STEPS, POINT_DIM)),
        layers.Dropout(0.2),
        # unroll: fixed 16 steps, so TFLite gets builtin ops only (no Flex/Select-TF-ops)
        layers.LSTM(16, unroll=True),
        layers.Dropout(0.5),
        layers.Dense(10, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])


def build_model(dataset: str, architecture: str, num_classes: int):
    """Factory used by the training pipeline."""
    table = {
        ("keypoint", "mlp"): build_keypoint_mlp,
        ("point_history", "mlp"): build_point_history_mlp,
        ("point_history", "lstm"): build_point_history_lstm,
    }
    try:
        return table[(dataset, architecture)](num_classes)
    except KeyError:
        raise ValueError(f"unsupported combination dataset={dataset!r} "
                         f"architecture={architecture!r}") from None
