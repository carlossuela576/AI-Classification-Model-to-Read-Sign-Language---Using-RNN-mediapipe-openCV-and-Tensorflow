"""Load training data from session CSVs and the legacy single-file CSVs."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from signlang.config import (KEYPOINT, KEYPOINT_DIM, LEGACY_DATA_DIR, LEGACY_SIGNER,
                             POINT_HISTORY, POINT_HISTORY_DIM, DrivePaths, _check_dataset)

_SESSION_RE = re.compile(r"^signer_(?P<signer>[A-Za-z0-9\-]+)_(?P<ts>\d{8}T\d{6}Z)\.csv$")
_LEGACY_FILES = {KEYPOINT: "keypoint.csv", POINT_HISTORY: "point_history.csv"}
_DIMS = {KEYPOINT: KEYPOINT_DIM, POINT_HISTORY: POINT_HISTORY_DIM}


@dataclass
class Dataset:
    X: np.ndarray                 # (n, dim) float32
    y: np.ndarray                 # (n,) int32
    signers: np.ndarray           # (n,) str
    sources: List[str]            # files that contributed rows

    def __len__(self) -> int:
        return len(self.y)


def _read_csv(path: Path, dim: int):
    data = np.loadtxt(path, delimiter=",", dtype="float32", ndmin=2)
    if data.shape[1] != dim + 1:
        raise ValueError(f"{path}: expected {dim + 1} columns, found {data.shape[1]}")
    return data[:, 1:], data[:, 0].astype("int32")


def load_dataset(dataset: str, drive: Optional[DrivePaths] = None,
                 include_legacy: bool = True,
                 legacy_dir: Path = LEGACY_DATA_DIR) -> Dataset:
    """Read every session CSV for ``dataset`` plus (optionally) the legacy file.

    Legacy rows are assigned signer ``"legacy"``. Raises if nothing is found.
    """
    _check_dataset(dataset)
    dim = _DIMS[dataset]
    drive = drive or DrivePaths.resolve()
    xs, ys, signers, sources = [], [], [], []

    raw_dir = drive.raw(dataset)
    for path in sorted(raw_dir.glob("*.csv")) if raw_dir.is_dir() else []:
        m = _SESSION_RE.match(path.name)
        if not m or path.stat().st_size == 0:
            continue
        X, y = _read_csv(path, dim)
        xs.append(X); ys.append(y)
        signers.append(np.full(len(y), m["signer"]))
        sources.append(str(path))

    legacy = Path(legacy_dir) / _LEGACY_FILES[dataset]
    if include_legacy and legacy.is_file():
        X, y = _read_csv(legacy, dim)
        xs.append(X); ys.append(y)
        signers.append(np.full(len(y), LEGACY_SIGNER))
        sources.append(str(legacy))

    if not xs:
        raise FileNotFoundError(f"no {dataset} data under {raw_dir} or {legacy}")
    return Dataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(signers), sources)
