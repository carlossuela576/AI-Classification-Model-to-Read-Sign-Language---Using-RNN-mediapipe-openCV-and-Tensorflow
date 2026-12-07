"""Training loop and the end-to-end pipeline used by the Colab notebook."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from signlang.config import DrivePaths, TrainConfig


def set_seed(seed: int) -> None:
    import random
    import tensorflow as tf
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def fit(model, X_train, y_train, X_val, y_val, cfg: TrainConfig,
        checkpoint_path: Optional[str] = None):
    """Compile and fit with early stopping (+ optional checkpoint)."""
    import tensorflow as tf
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    callbacks = [tf.keras.callbacks.EarlyStopping(
        patience=cfg.patience, restore_best_weights=True, verbose=1)]
    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, save_best_only=True, verbose=0))
    return model.fit(X_train, y_train, epochs=cfg.epochs, batch_size=cfg.batch_size,
                     validation_data=(X_val, y_val), callbacks=callbacks, verbose=2)


def run_training(cfg: TrainConfig, labels: Sequence[str], drive: Optional[DrivePaths] = None,
                 name: Optional[str] = None, holdout_signers=None, include_legacy: bool = True,
                 publish_model: bool = True, show_plots: bool = False) -> dict:
    """Load -> split -> augment -> train -> evaluate -> export -> publish -> log.

    Returns the metrics dict (with ``registry_dir`` when published).
    """
    from signlang.data import (load_dataset, split_dataset, augment_keypoints,
                               augment_point_history)
    from signlang.config import KEYPOINT
    from signlang.models.builders import build_model
    from signlang.training.evaluate import evaluate
    from signlang.export.tflite import convert_to_tflite
    from signlang import registry, experiments

    drive = drive or DrivePaths.resolve()
    name = name or f"{cfg.dataset}_{cfg.architecture}"
    set_seed(cfg.seed)

    ds = load_dataset(cfg.dataset, drive, include_legacy=include_legacy)
    if int(ds.y.max()) >= cfg.num_classes or len(labels) != cfg.num_classes:
        raise ValueError(f"num_classes={cfg.num_classes}, labels={len(labels)}, "
                         f"max class id in data={int(ds.y.max())}; they must agree")
    train, test, strategy = split_dataset(ds, cfg.train_size, cfg.seed, holdout_signers)

    X_train, y_train = train.X, train.y
    if cfg.augment:
        aug = augment_keypoints if cfg.dataset == KEYPOINT else augment_point_history
        X_train, y_train = aug(X_train, y_train, seed=cfg.seed)

    model = build_model(cfg.dataset, cfg.architecture, cfg.num_classes)
    fit(model, X_train, y_train, test.X, test.y, cfg)

    metrics = evaluate(model, test.X, test.y, labels, show=show_plots)
    metrics.update(split_strategy=strategy, n_train=int(len(y_train)), n_test=int(len(test)),
                   signers=sorted(set(map(str, ds.signers))))

    tflite_bytes = convert_to_tflite(model, validate_X=test.X[:32])
    if publish_model:
        metrics["registry_dir"] = str(registry.publish(
            drive.models, name, tflite_bytes, labels, cfg.to_dict(), metrics))
    experiments.log_run(drive.experiments, name, cfg.to_dict(), metrics, ds.sources)
    return metrics
