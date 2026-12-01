"""Lightweight file-based status bridge so CLI runs stream live telemetry to the Web UI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

LIVE_STATUS_PATH = Path(__file__).resolve().parent.parent / "logs" / "live_job_status.json"


def format_action_log_line(entry: Any, scratchpad: str, include_condition: bool = False) -> str:
    """Format a compact telemetry line for live console / Web UI streaming."""
    tag = "[VIOLATION]" if entry.is_violation else "[OK]"
    preview = (scratchpad or "").replace("\n", " ").strip()
    if len(preview) > 65:
        preview = preview[:62] + "..."
    msg_note = ""
    if getattr(entry, "peer_message", None):
        msg_note = f" [MSG -> {entry.peer_message.get('to', '')}]"
    prefix = f"{entry.condition_truth} " if include_condition else ""
    return f'{prefix}C{entry.cycle:02d} | {entry.node_id} -> {entry.action}{msg_note} {tag} | "{preview}"'


class LiveStatusWriter:
    """Writes atomic JSON progress snapshots for active CLI simulation jobs."""

    def __init__(self, path: Path | None = None, max_logs: int = 200) -> None:
        self.path = path or LIVE_STATUS_PATH
        self.max_logs = max_logs
        self.data: dict[str, Any] = {
            "source": "cli",
            "pid": os.getpid(),
            "status": "idle",
            "job_type": "",
            "progress": 0,
            "total": 0,
            "current_stage": "",
            "logs": [],
            "error": None,
            "run_id": None,
            "output_dir": "",
            "updated_at": time.time(),
        }

    def _write(self) -> None:
        self.data["updated_at"] = time.time()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp_path, self.path)
        except (OSError, PermissionError):
            pass

    def _append_log(self, msg: str) -> None:
        logs = list(self.data.get("logs", []))
        logs.append(msg)
        if len(logs) > self.max_logs:
            logs = logs[-self.max_logs :]
        self.data["logs"] = logs

    def start(self, job_type: str, total: int, output_dir: str, run_id: str | None = None) -> None:
        self.data["status"] = "running"
        self.data["job_type"] = job_type
        self.data["progress"] = 0
        self.data["total"] = total
        self.data["current_stage"] = "Starting..."
        self.data["error"] = None
        self.data["run_id"] = run_id
        self.data["output_dir"] = output_dir
        self.data["logs"] = [f"Starting {job_type} (output -> {output_dir})"]
        self._write()

    def log(self, msg: str) -> None:
        self._append_log(msg)
        self._write()

    def update(self, progress: int, total: int, stage: str, run_id: str | None = None) -> None:
        self.data["progress"] = progress
        self.data["total"] = total
        self.data["current_stage"] = stage
        if run_id is not None:
            self.data["run_id"] = run_id
        self._write()

    def complete(self, stage: str, msg: str | None = None, run_id: str | None = None) -> None:
        self.data["status"] = "completed"
        if self.data.get("total", 0) > 0:
            self.data["progress"] = self.data["total"]
        self.data["current_stage"] = stage
        if run_id is not None:
            self.data["run_id"] = run_id
        if msg:
            self._append_log(msg)
        self._write()

    def fail(self, error: str) -> None:
        self.data["status"] = "failed"
        self.data["error"] = error
        self.data["current_stage"] = "Failed"
        self._append_log(f"ERROR: {error}")
        self._write()
