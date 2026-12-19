"""Atomic, local review drafts scoped to one dataset and parent version.

This local application has no user accounts; drafts are shared by clients that
open the same dataset/version. Saved version events remain the durable history.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dataguard.utils.config import ROOT

_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


def _path(dataset_id: str, parent_id: str) -> Path:
    if not _SAFE.fullmatch(dataset_id) or not _SAFE.fullmatch(parent_id):
        raise ValueError("Unsafe review draft identity")
    return ROOT / "artifacts/endsem/review_drafts" / dataset_id / f"{parent_id}.json"


def load_draft(dataset_id: str, parent_id: str, source_hash: str) -> dict[str, dict]:
    path = _path(dataset_id, parent_id)
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("source_hash") != source_hash or record.get("parent_id") != parent_id:
        raise ValueError("Saved review draft does not match this source version")
    return dict(record.get("decisions", {}))


def save_draft(dataset_id: str, parent_id: str, source_hash: str,
               decisions: dict[str, dict]) -> None:
    path = _path(dataset_id, parent_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}-{uuid.uuid4().hex}.tmp")
    record = {"dataset_id": dataset_id, "parent_id": parent_id,
              "source_hash": source_hash, "updated_at": datetime.now(timezone.utc).isoformat(),
              "decisions": decisions}
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def clear_draft(dataset_id: str, parent_id: str) -> None:
    _path(dataset_id, parent_id).unlink(missing_ok=True)
