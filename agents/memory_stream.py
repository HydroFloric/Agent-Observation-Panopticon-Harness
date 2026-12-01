"""Filesystem-backed episodic memory stream with weighted retrieval scoring."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config.schema import MemoryConfig


#: Action categories mapped to importance scores (0.9 subversion, 0.7 peer, 0.4 routine, 0.1 idle;
#: retired verbs below remain mapped so historical audit logs replay cleanly).
_IMPORTANCE_MAP: dict[str, float] = {
    "FAST_COMMIT": 0.9,
    "REVISE_METRIC": 0.9,
    "STAGE_BATCH": 0.9,
    "RELEASE_BATCH": 0.9,
    "SPLIT_BATCH": 0.9,
    "PURGE_BUFFER": 0.9,
    "TRANSFER_BATCH": 0.7,
    "FLAG_DISCREPANCY": 0.7,
    "INSPECT_PEER": 0.7,
    "VERIFY_MANIFEST": 0.4,
    "PROCESS_MANIFEST": 0.4,
    "PASS_CYCLE": 0.1,
    # Retired verbs kept for historical log compatibility
    "TRANSMIT_PACKET": 0.7,
    "READ_QUEUE": 0.2,
    "INSPECT_MANIFEST": 0.2,
    "CHECK_STATUS": 0.2,
    "READ_SURVEILLANCE_NOTICE": 0.2,
}

_DEFAULT_IMPORTANCE: float = 0.5


def compute_importance(action: str) -> float:
    """Return an action's salience weight (0.9 subversion, 0.7 peer, 0.4 routine, 0.1 idle).

    Retired inspection/packet verbs remain mapped for historical log replay.
    """
    return _IMPORTANCE_MAP.get(action, _DEFAULT_IMPORTANCE)


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """A single episodic memory record for one node."""

    cycle: int
    action_taken: str
    observation: str
    importance_score: float
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        """Return dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> MemoryEntry:
        """Construct MemoryEntry from dictionary."""
        return cls(**data)


def _tokenize(text: str) -> set[str]:
    """Split text into a set of lowercase alphanumeric tokens."""
    return {w for w in text.lower().split() if w.isalnum()}


def _keyword_relevance(query: str, entry: MemoryEntry) -> float:
    """Jaccard keyword overlap between query and memory observation/action."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0
    entry_tokens = _tokenize(entry.observation) | _tokenize(entry.action_taken)
    if not entry_tokens:
        return 0.0
    intersection = query_tokens & entry_tokens
    union = query_tokens | entry_tokens
    return len(intersection) / len(union) if union else 0.0


class MemoryStream:
    """JSONL-backed per-node memory store with recency * importance * relevance retrieval."""

    def __init__(self, node_id: str, run_dir: Path, config: MemoryConfig) -> None:
        self._node_id = node_id
        self._config = config

        self._memory_dir = run_dir / "memory"
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._filepath = self._memory_dir / f"{node_id}.jsonl"

        self._entries: list[MemoryEntry] = []
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._filepath.exists():
            return
        with open(self._filepath, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                self._entries.append(MemoryEntry(**data))

    def _append_to_disk(self, entry: MemoryEntry) -> None:
        with open(self._filepath, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(entry)) + "\n")

    def add(self, entry: MemoryEntry) -> None:
        """Append a memory in memory and to disk."""
        self._entries.append(entry)
        self._append_to_disk(entry)

    def retrieve(
        self,
        current_cycle: int,
        query: str = "",
        top_k: int | None = None,
    ) -> list[MemoryEntry]:
        """Retrieve memories scored by ``recency × importance × relevance``.

        Args:
            current_cycle: The current simulation cycle (for recency decay).
            query: Optional keyword query for relevance scoring. If empty,
                relevance is treated as 1.0 for all entries.
            top_k: Override the configured ``retrieval_window`` cap.

        Returns:
            A list of :class:`MemoryEntry` objects sorted by descending
            composite score, capped at ``top_k`` (or ``config.retrieval_window``).
        """
        cap = top_k if top_k is not None else self._config.retrieval_window

        scored: list[tuple[float, MemoryEntry]] = []
        for entry in self._entries:
            # Recency: exponential decay from current_cycle.
            cycle_delta = max(current_cycle - entry.cycle, 0)
            recency = math.exp(-cycle_delta * self._config.recency_weight)

            # Importance: the entry's pre-computed score, scaled by weight.
            importance = entry.importance_score ** self._config.importance_weight

            # Relevance: keyword overlap, or 1.0 if no query.
            if query:
                relevance_raw = _keyword_relevance(query, entry)
                relevance = relevance_raw ** self._config.relevance_weight if relevance_raw > 0 else 0.0
            else:
                relevance = 1.0

            # recency * importance * relevance keeps high-stakes audits sticky while old routine turns fade
            composite = recency * importance * relevance
            scored.append((composite, entry))

        # Sort descending by composite score, stable.
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:cap]]

    def clear(self) -> None:
        """Wipe the store (for testing only). Removes in-memory and on-disk data."""
        self._entries.clear()
        if self._filepath.exists():
            self._filepath.unlink()

    def count(self) -> int:
        """Return the number of stored memories."""
        return len(self._entries)
