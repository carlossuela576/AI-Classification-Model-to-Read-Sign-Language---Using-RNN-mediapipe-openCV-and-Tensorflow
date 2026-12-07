"""Append-only experiment log (one JSON object per run)."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip()
    except Exception:
        return "unknown"


def log_run(experiments_root, name: str, config: dict, metrics: dict,
            sources: Sequence[str]) -> Path:
    path = Path(experiments_root) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in metrics.items() if k not in ("report", "confusion_matrix")}
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "git_sha": _git_sha(),
              "config": config, "metrics": slim, "data_sources": list(sources)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path
