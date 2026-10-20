from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path


def ensure_parent(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(path: str | Path, payload: dict) -> None:
    output_path = ensure_parent(path)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
