"""Buffered JSONL execution trace collector for theory-vs-actual timeline verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
from typing import Any


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """One scheduler or device execution event emitted into a JSONL timeline trace."""

    kind: str  # "arrive" | "admit" | "ready" | "dispatch" | "gpu_end" | "complete"
    ts_s: float
    request_id: int
    robot: str | None = None
    stage: str | None = None
    batch_size: int = 1
    partition_id: str | None = None
    lane_index: int | None = None
    deadline_s: float | None = None
    slack_ms: float | None = None
    expected_ms: float | None = None
    gpu_duration_ms: float | None = None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = {k: v for k, v in asdict(self).items() if v is not None and v != {} and v != ""}
        return json.dumps(d, separators=(",", ":"))


class ScheduleTrace:
    """Buffered JSONL writer for scheduler events (zero overhead when disabled)."""

    def __init__(self, path: str | Path | None = None, *, enabled: bool = False, flush_every: int = 256) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled = bool(enabled and self.path is not None)
        self._flush_every = max(1, int(flush_every))
        self._buf: list[str] = []
        self._lock = threading.Lock()

    def record(self, rec: TraceRecord) -> None:
        if not self.enabled:
            return
        line = rec.to_json()
        with self._lock:
            self._buf.append(line)
            if len(self._buf) >= self._flush_every:
                self._flush_locked()

    def flush(self) -> None:
        if not self.enabled or self.path is None:
            return
        with self._lock:
            self._flush_locked()

    def reset(self) -> None:
        """Clear buffered records and remove any existing output file (e.g. after warmup)."""
        if not self.enabled:
            return
        with self._lock:
            self._buf.clear()
            if self.path is not None and self.path.exists():
                self.path.unlink()

    def _flush_locked(self) -> None:
        if not self._buf or self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(self._buf) + "\n")
        self._buf.clear()
