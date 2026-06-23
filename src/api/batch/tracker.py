"""Batch job persistence for resumability across interruptions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.utils.schemas import utc_now_iso


class BatchJobTracker:
    """Tracks batch job states in a JSON file for crash recovery.

    State machine: submitted -> polling -> completed -> results_processed
                                       \\-> failed
    """

    def __init__(self, output_dir: str | Path):
        self.path = Path(output_dir) / "batch_jobs.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self._jobs = {j["batch_id"]: j for j in data}

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(list(self._jobs.values()), f, ensure_ascii=False, indent=2)

    def save_job(
        self,
        batch_id: str,
        provider: str,
        task_type: str,
        request_count: int,
        custom_ids: list[str],
        thinking_fallback: bool = False,
    ) -> None:
        """Record a newly submitted batch job."""
        self._jobs[batch_id] = {
            "batch_id": batch_id,
            "provider": provider,
            "task_type": task_type,
            "status": "submitted",
            "submitted_at": utc_now_iso(),
            "completed_at": None,
            "request_count": request_count,
            "custom_ids": custom_ids,
            "thinking_fallback": thinking_fallback,
        }
        self._save()

    def mark_status(self, batch_id: str, status: str) -> None:
        """Update the status of a batch job."""
        if batch_id in self._jobs:
            self._jobs[batch_id]["status"] = status
            if status in ("completed", "failed", "results_processed"):
                self._jobs[batch_id]["completed_at"] = utc_now_iso()
            self._save()

    def get_pending(self) -> list[dict]:
        """Jobs that were submitted but not yet completed (need polling)."""
        return [
            j for j in self._jobs.values()
            if j["status"] in ("submitted", "polling")
        ]

    def get_unprocessed(self) -> list[dict]:
        """Jobs completed but results not yet written to JSONL."""
        return [
            j for j in self._jobs.values()
            if j["status"] == "completed"
        ]

    def get_all_custom_ids_in_flight(self) -> set[str]:
        """All custom_ids that are in submitted/polling/completed batches (not yet processed)."""
        ids: set[str] = set()
        for j in self._jobs.values():
            if j["status"] in ("submitted", "polling", "completed"):
                ids.update(j.get("custom_ids", []))
        return ids

    def load_jobs(self) -> list[dict]:
        return list(self._jobs.values())
