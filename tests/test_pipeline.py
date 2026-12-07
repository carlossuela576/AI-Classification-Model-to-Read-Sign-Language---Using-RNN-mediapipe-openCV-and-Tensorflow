"""End-to-end: synthetic data -> train -> TFLite -> registry -> inference."""
import numpy as np
import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("sklearn")

from signlang import registry
from signlang.config import KEYPOINT, POINT_HISTORY, DrivePaths, TrainConfig
from signlang.data import SessionLogger
from signlang.models.builders import build_model
from signlang.models.inference import KeyPointClassifier, PointHistoryClassifier
from signlang.training import run_training


def _synth(drive, dataset, dim, signers, rng, classes=3, n=40):
    for s in signers:
        with SessionLogger(dataset, s, drive) as lg:
            for i in range(n):
                c = i % classes
                feats = rng.normal(c, 0.1, dim)
                lg.log(c, feats.tolist())


@pytest.mark.parametrize("dataset,dim,arch", [(KEYPOINT, 42, "mlp"),
                                              (POINT_HISTORY, 32, "mlp"),
                                              (POINT_HISTORY, 32, "lstm")])
def test_train_export_publish_and_infer(tmp_path, rng, dataset, dim, arch):
    drive = DrivePaths(tmp_path)
    _synth(drive, dataset, dim, ["a", "b", "c"], rng)
    cfg = TrainConfig(dataset=dataset, architecture=arch, num_classes=3, epochs=15,
                      patience=5, augment=False)
    metrics = run_training(cfg, ["x", "y", "z"], drive, include_legacy=False)
    assert metrics["split_strategy"] == "group-by-signer"
    assert metrics["accuracy"] > 0.5
    model_name = f"{dataset}_{arch}"
    res = registry.resolve(drive.models, model_name)
    assert res.labels.is_file()
    assert (drive.experiments / f"{model_name}.jsonl").is_file()
    # unrolled LSTM uses builtin ops only, so the plain wrapper can run it
    cls = KeyPointClassifier if dataset == KEYPOINT else PointHistoryClassifier
    out = cls(res.tflite)(np.full(dim, 1.0, dtype=np.float32).tolist())
    assert 0 <= int(out) < 3


def test_run_training_validates_class_count(tmp_path, rng):
    drive = DrivePaths(tmp_path)
    _synth(drive, KEYPOINT, 42, ["a"], rng)
    with pytest.raises(ValueError):
        run_training(TrainConfig(num_classes=2), ["x", "y"], drive, include_legacy=False)


def test_builders_shapes():
    assert build_model(KEYPOINT, "mlp", 10).output_shape == (None, 10)
    assert build_model(POINT_HISTORY, "lstm", 4).output_shape == (None, 4)
    with pytest.raises(ValueError):
        build_model(KEYPOINT, "lstm", 3)
