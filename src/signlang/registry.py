"""Versioned model registry on shared storage.

<models_root>/<name>/v<UTC>/{model.tflite, labels.csv, config.json, metrics.json}
<models_root>/<name>/LATEST   (text file holding the newest version directory name)
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class ResolvedModel:
    directory: Path

    @property
    def tflite(self) -> Path:
        return self.directory / "model.tflite"

    @property
    def labels(self) -> Path:
        return self.directory / "labels.csv"


def publish(models_root, name: str, tflite_bytes: bytes, labels: Sequence[str],
            config: dict, metrics: dict, now: Optional[datetime] = None) -> Path:
    stamp = (now or datetime.now(timezone.utc)).strftime("v%Y%m%dT%H%M%S%fZ")
    model_dir = Path(models_root) / name
    version_dir = model_dir / stamp
    version_dir.mkdir(parents=True, exist_ok=False)
    (version_dir / "model.tflite").write_bytes(tflite_bytes)
    with open(version_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[l] for l in labels])
    (version_dir / "config.json").write_text(json.dumps(config, indent=2))
    (version_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    tmp = model_dir / "LATEST.tmp"
    tmp.write_text(stamp)
    os.replace(tmp, model_dir / "LATEST")        # atomic pointer update
    return version_dir


def resolve(models_root, name: str, version: str = "latest") -> ResolvedModel:
    model_dir = Path(models_root) / name
    if version == "latest":
        pointer = model_dir / "LATEST"
        if not pointer.is_file():
            raise FileNotFoundError(f"no published versions of {name!r} in {models_root}")
        version = pointer.read_text().strip()
    resolved = ResolvedModel(model_dir / version)
    if not resolved.tflite.is_file():
        raise FileNotFoundError(f"missing {resolved.tflite}")
    return resolved


def resolve_or_bundled(models_root, name: str, bundled_tflite, bundled_labels,
                       version: str = "latest"):
    """Return (tflite_path, labels_path, source) preferring the registry.

    Falls back to the bundled model when the registry has nothing published.
    """
    if models_root is not None:
        try:
            r = resolve(models_root, name, version)
            return r.tflite, r.labels, f"registry:{r.directory}"
        except FileNotFoundError:
            pass
    return Path(bundled_tflite), Path(bundled_labels), "bundled"
