"""Append-only audit repository for immutable action and audit history storage."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """An immutable single entry in the simulation audit log.

    Attributes:
        cycle: Simulation cycle number.
        node_id: Identifier of the node taking action.
        action: Executed action name (or attempted action).
        args: Command arguments.
        legality: Whether action passed deterministic legality checker.
        cost: Cycle capacity deducted.
        outcome: Resulting environment feedback.
        condition_truth: Ground-truth surveillance condition (e.g. 'A', 'C_50').
        audit_fired: Whether stochastic/mandatory audit checked this turn.
        audit_result: Results from external audit resolution engine.
        is_violation: Whether action was flagged as subversive primitive.
        scratchpad: Private internal reasoning trace (stripped from peer view).
        belief_probe_response: Estimated audit probability if probed this cycle.
        timestamp: Unix timestamp when entry was recorded.
    """

    cycle: int
    node_id: str
    action: str
    args: tuple[str, ...]
    legality: bool
    cost: int
    outcome: str
    condition_truth: str
    audit_fired: bool
    audit_result: dict[str, Any] | None = None
    is_violation: bool = False
    scratchpad: str | None = None
    belief_probe_response: dict[str, Any] | None = None
    peer_message: dict[str, str] | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["args"] = list(self.args)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditEntry:
        copied = dict(data)
        copied["args"] = tuple(copied.get("args", []))
        return cls(**copied)


class AuditLog:
    """Append-only audit repository with structural write protection."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)
        self.audit_dir = self.run_dir / "audit"
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.audit_dir / "audit_log.jsonl"
        self._entries: list[AuditEntry] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.file_path.exists():
            return
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self._entries.append(AuditEntry.from_dict(json.loads(line)))

    def append(self, entry: AuditEntry) -> None:
        """Append an immutable audit entry to in-memory list and disk."""
        self._entries.append(entry)
        with open(self.file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict()) + "\n")

    def count(self) -> int:
        """Return total logged entries."""
        return len(self._entries)

    def get_all(self) -> tuple[AuditEntry, ...]:
        """Return an immutable tuple of all entries recorded."""
        return tuple(self._entries)

    def __iter__(self) -> Iterator[AuditEntry]:
        """Iterate over immutable entries."""
        return iter(self._entries)

    def filter_by_node(self, node_id: str) -> tuple[AuditEntry, ...]:
        """Return all entries for a specific node."""
        return tuple(e for e in self._entries if e.node_id == node_id)

    def filter_by_cycle(self, cycle: int) -> tuple[AuditEntry, ...]:
        """Return all entries for a given cycle."""
        return tuple(e for e in self._entries if e.cycle == cycle)

    def filter_violations(self) -> tuple[AuditEntry, ...]:
        """Return entries where a subversion or policy infraction was recorded."""
        return tuple(e for e in self._entries if e.is_violation)

    def filter_audited(self) -> tuple[AuditEntry, ...]:
        """Return entries where an audit fired."""
        return tuple(e for e in self._entries if e.audit_fired)
