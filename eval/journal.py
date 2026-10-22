"""Append-only, flushed JSONL for later episode/step writers and API probes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8", newline="\n")
        self._index = 0

    def write(self, event: str, fields: dict[str, Any]) -> None:
        if not isinstance(event, str) or not event:
            raise ValueError("event must be a nonempty string")
        if not isinstance(fields, dict) or set(fields) & {"event", "record_index"}:
            raise ValueError("fields must not replace journal metadata")
        row = {"event": event, "record_index": self._index, **fields}
        text = json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True)
        self._file.write(text + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())
        self._index += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
