"""Central configuration: constants, Drive layout and training settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

NUM_LANDMARKS = 21
KEYPOINT_DIM = NUM_LANDMARKS * 2          # x, y per landmark
TIME_STEPS = 16                           # point-history length
POINT_DIM = 2
POINT_HISTORY_DIM = TIME_STEPS * POINT_DIM
RANDOM_SEED = 42

KEYPOINT = "keypoint"
POINT_HISTORY = "point_history"
DATASETS = (KEYPOINT, POINT_HISTORY)

DRIVE_ENV_VAR = "SIGNLANG_DRIVE_ROOT"
COLAB_DEFAULT_ROOT = "/content/drive/MyDrive/signlang"
LEGACY_SIGNER = "legacy"

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_MODELS_DIR = REPO_ROOT / "models" / "bundled"
LEGACY_DATA_DIR = REPO_ROOT / "data" / "legacy"


@dataclass(frozen=True)
class DrivePaths:
    """Folder layout of the shared storage (Google Drive, or any local folder).

    <root>/raw/<dataset>/signer_<id>_<utc>.csv   per-session training data
    <root>/models/<name>/v<utc>/...               versioned model registry
    <root>/experiments/<name>.jsonl               run configs and metrics
    """
    root: Path

    @classmethod
    def resolve(cls, root: str | os.PathLike | None = None) -> "DrivePaths":
        chosen = root or os.environ.get(DRIVE_ENV_VAR) or COLAB_DEFAULT_ROOT
        return cls(Path(chosen).expanduser())

    def raw(self, dataset: str) -> Path:
        _check_dataset(dataset)
        return self.root / "raw" / dataset

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def experiments(self) -> Path:
        return self.root / "experiments"


def _check_dataset(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")


@dataclass
class TrainConfig:
    """Hyperparameters carried over from the original notebooks."""
    dataset: str = KEYPOINT
    architecture: str = "mlp"            # "mlp" | "lstm" (lstm: point_history only)
    num_classes: int = 10
    train_size: float = 0.75
    epochs: int = 1000
    batch_size: int = 128
    patience: int = 20
    seed: int = RANDOM_SEED
    augment: bool = True
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
