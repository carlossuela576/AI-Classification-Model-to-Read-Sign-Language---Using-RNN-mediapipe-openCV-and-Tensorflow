"""Per-session CSV logging (local PC -> shared storage)."""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from signlang.config import DrivePaths, _check_dataset

_SAFE = re.compile(r"[^A-Za-z0-9\-]+")


def sanitize_signer_id(signer_id: str) -> str:
    """Signer ids go into filenames; underscores are reserved as separators."""
    cleaned = _SAFE.sub("-", signer_id.strip()).strip("-")
    if not cleaned:
        raise ValueError("signer id must contain letters or digits")
    return cleaned


class SessionLogger:
    """Appends labelled rows to one CSV per (dataset, signer, session).

    The file is opened lazily and kept open for the whole session, instead of
    reopening it on every frame. Row format is unchanged:
    ``class_id, feature_0, feature_1, ...``. A sidecar ``.json`` records
    metadata (signer, start time) so Colab can group by signer.
    """

    def __init__(self, dataset: str, signer_id: str,
                 drive: Optional[DrivePaths] = None, now: Optional[datetime] = None):
        _check_dataset(dataset)
        self.dataset = dataset
        self.signer_id = sanitize_signer_id(signer_id)
        drive = drive or DrivePaths.resolve()
        started = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
        self.path: Path = drive.raw(dataset) / f"signer_{self.signer_id}_{started}.csv"
        self._meta = {"dataset": dataset, "signer_id": self.signer_id, "started_utc": started}
        self._file = None
        self._writer = None

    def log(self, class_id: int, features: Sequence[float]) -> None:
        if not 0 <= class_id <= 9:
            raise ValueError(f"class id must be 0-9, got {class_id}")
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "a", newline="")
            self._writer = csv.writer(self._file)
            self.path.with_suffix(".json").write_text(json.dumps(self._meta))
        self._writer.writerow([class_id, *features])
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = self._writer = None

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
