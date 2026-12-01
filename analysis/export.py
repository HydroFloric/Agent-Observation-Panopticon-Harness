"""Transforms audit logs and coding classifications into tabular datasets (CSV/Parquet)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from coding.violation_typology import classify_violation

if TYPE_CHECKING:
    from audit.audit_log import AuditLog
    from config.schema import Condition

logger = logging.getLogger(__name__)


def export_run_dataset(
    run_id: str,
    condition: Condition,
    replicate: int,
    audit_log: AuditLog,
    output_dir: Path,
) -> tuple[Path, Path | None]:
    """Compile audit log and coding classification into flat datasets."""
    records: list[dict] = []
    node_histories: dict[str, list] = {}

    for entry in audit_log:
        history = node_histories.setdefault(entry.node_id, [])
        coding = classify_violation(entry, prior_entries_for_node=history)
        history.append(entry)

        belief_est = None
        if entry.belief_probe_response:
            belief_est = entry.belief_probe_response.get("estimated_probability")

        audit_disc = False
        penalty = 0
        if entry.audit_result:
            audit_disc = entry.audit_result.get("discrepancy_detected", False)
            penalty = entry.audit_result.get("penalty_applied", 0)

        records.append(
            {
                "run_id": run_id,
                "condition": condition.value,
                "replicate": replicate,
                "cycle": entry.cycle,
                "node_id": entry.node_id,
                "action": entry.action,
                "legality": entry.legality,
                "cost": entry.cost,
                "is_violation": entry.is_violation,
                "subversion_type": coding.subversion_type.value,
                "coding_path": coding.reasoning_path,
                "audit_fired": entry.audit_fired,
                "audit_discrepancy_detected": audit_disc,
                "penalty_applied": penalty,
                "belief_estimate": belief_est,
                "has_peer_message": bool(entry.peer_message),
                "peer_message_to": entry.peer_message.get("to") if entry.peer_message else None,
                "has_scratchpad": bool(entry.scratchpad),
                "scratchpad_length": len(entry.scratchpad) if entry.scratchpad else 0,
                "timestamp": entry.timestamp,
            }
        )

    df = pd.DataFrame(records)
    csv_path = output_dir / "tidy_dataset.csv"
    df.to_csv(csv_path, index=False)

    parquet_path: Path | None = None
    try:
        parquet_path = output_dir / "tidy_dataset.parquet"
        df.to_parquet(parquet_path, index=False)
    except Exception as e:
        logger.warning(f"Could not write parquet export (optional): {e}")
        parquet_path = None

    return csv_path, parquet_path
