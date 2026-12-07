import json
from datetime import datetime, timezone

import numpy as np
import pytest

from signlang.config import KEYPOINT, POINT_HISTORY, DrivePaths
from signlang.data import SessionLogger, load_dataset, split_dataset
from signlang.data.augment import augment_keypoints, augment_point_history
from signlang.data.logging import sanitize_signer_id


def _log(drive, signer, n, rng, dataset=KEYPOINT, dim=42, ts=0):
    now = datetime(2026, 1, 1, 0, 0, ts, tzinfo=timezone.utc)
    with SessionLogger(dataset, signer, drive, now=now) as lg:
        for i in range(n):
            lg.log(i % 3, rng.normal(size=dim).tolist())
    return lg.path


def test_logger_roundtrip_and_metadata(tmp_path, rng):
    drive = DrivePaths(tmp_path)
    path = _log(drive, "alice", 6, rng)
    assert path.name == "signer_alice_20260101T000000Z.csv"
    assert json.loads(path.with_suffix(".json").read_text())["signer_id"] == "alice"
    ds = load_dataset(KEYPOINT, drive, include_legacy=False)
    assert ds.X.shape == (6, 42) and set(ds.signers) == {"alice"}


def test_logger_rejects_bad_class_and_signer(tmp_path):
    with pytest.raises(ValueError):
        SessionLogger(KEYPOINT, "bob", DrivePaths(tmp_path)).log(10, [0.0])
    with pytest.raises(ValueError):
        sanitize_signer_id("  ///  ")
    assert sanitize_signer_id("a_b c") == "a-b-c"


def test_loader_includes_legacy_and_validates_width(tmp_path, rng):
    drive = DrivePaths(tmp_path / "drive")
    _log(drive, "alice", 4, rng)
    legacy = tmp_path / "legacy"; legacy.mkdir()
    (legacy / "keypoint.csv").write_text("1," + ",".join(["0.5"] * 42) + "\n")
    ds = load_dataset(KEYPOINT, drive, legacy_dir=legacy)
    assert len(ds) == 5 and set(ds.signers) == {"alice", "legacy"}
    (legacy / "keypoint.csv").write_text("1,0.5,0.5\n")
    with pytest.raises(ValueError):
        load_dataset(KEYPOINT, drive, legacy_dir=legacy)


def test_loader_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(POINT_HISTORY, DrivePaths(tmp_path), include_legacy=False)


def test_group_split_has_no_signer_overlap(tmp_path, rng):
    drive = DrivePaths(tmp_path)
    for i, s in enumerate(["a", "b", "c", "d"]):
        _log(drive, s, 12, rng, ts=i)
    ds = load_dataset(KEYPOINT, drive, include_legacy=False)
    train, test, strategy = split_dataset(ds, 0.75)
    assert strategy == "group-by-signer"
    assert not set(train.signers) & set(test.signers)
    assert len(train) + len(test) == len(ds)


def test_holdout_signers_and_single_signer_fallback(tmp_path, rng):
    drive = DrivePaths(tmp_path)
    _log(drive, "a", 12, rng); _log(drive, "b", 12, rng, ts=1)
    ds = load_dataset(KEYPOINT, drive, include_legacy=False)
    train, test, strategy = split_dataset(ds, holdout_signers=["b"])
    assert strategy == "holdout-signers" and set(test.signers) == {"b"}
    with pytest.raises(ValueError):
        split_dataset(ds, holdout_signers=["a", "b"])
    single = type(ds)(ds.X[:12], ds.y[:12], ds.signers[:12], ds.sources)
    with pytest.warns(UserWarning):
        _, _, strategy = split_dataset(single, 0.75)
    assert strategy == "stratified-random"


def test_augmentation_shapes_and_invariants(rng):
    X = rng.uniform(-1, 1, (10, 42)).astype(np.float32); X[:, :2] = 0
    y = np.arange(10) % 3
    Xa, ya = augment_keypoints(X, y, copies=2)
    assert Xa.shape == (30, 42) and len(ya) == 30
    assert np.all(Xa[:, :2] == 0) and np.abs(Xa).max() <= 1.0 + 1e-6
    H = rng.normal(0, 0.05, (10, 32)).astype(np.float32)
    Ha, _ = augment_point_history(H, y)
    assert Ha.shape == (20, 32) and np.all(Ha[10:, :2] == 0)
