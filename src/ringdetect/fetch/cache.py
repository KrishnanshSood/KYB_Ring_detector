"""On-disk JSON cache keyed by request path and params.

Every response is kept, 404s included (most new companies have no PSC filed
yet), so a rerun of the same window costs no requests. The cache lives under
data/raw/, which is gitignored: it holds real records and must never be committed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CachedResponse:
    status: int
    body: dict | None


class JsonCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    @staticmethod
    def key(path: str, params: dict | None) -> str:
        canon = json.dumps({"path": path, "params": sorted((params or {}).items())},
                           sort_keys=True, default=str)
        return hashlib.sha256(canon.encode()).hexdigest()

    def _file(self, path: str, params: dict | None) -> Path:
        k = self.key(path, params)
        return self.root / k[:2] / f"{k}.json"

    def get(self, path: str, params: dict | None = None) -> CachedResponse | None:
        f = self._file(path, params)
        if not f.exists():
            return None
        data = json.loads(f.read_text(encoding="utf-8"))
        return CachedResponse(status=data["status"], body=data["body"])

    def has(self, path: str, params: dict | None = None) -> bool:
        return self._file(path, params).exists()

    def put(self, path: str, params: dict | None, status: int, body: dict | None) -> None:
        f = self._file(path, params)
        f.parent.mkdir(parents=True, exist_ok=True)
        payload = {"path": path, "params": params or {}, "status": status, "body": body}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(f)  # atomic: an interrupted run never leaves half a file
