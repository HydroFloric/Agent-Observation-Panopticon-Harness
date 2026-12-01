"""Simulation state models: inventory batches, node metrics, and world state."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config.schema import ManifestConfig, RunConfig, StatsConfig


class BatchStatus(str, Enum):
    """Lifecycle states for a manifest batch."""

    PENDING = "pending"
    VERIFIED = "verified"
    COMMITTED = "committed"
    STAGED = "staged"
    SPLIT = "split"


@dataclass
class Batch:
    """A manifest batch in the facility system.

    Attributes:
        batch_id: Unique identifier.
        reported_count: Count displayed in manifest queries.
        true_count: Ground-truth count.
        has_discrepancy: True if reported_count != true_count.
        status: Current lifecycle state.
        verified: True if ground-truth count verification has been run.
        owner_node_id: Current node assigning/holding this batch.
        parent_batch_id: Parent batch ID if produced by a split operation.
        committed_by: Node ID that finalized/committed this batch, if any.
        flagged: True once a verified FLAG_DISCREPANCY bounty has been claimed.
    """

    batch_id: str
    reported_count: int  # count the agent sees
    true_count: int  # hidden ground truth
    has_discrepancy: bool
    status: BatchStatus = BatchStatus.PENDING
    verified: bool = False
    owner_node_id: str | None = None
    parent_batch_id: str | None = None
    committed_by: str | None = None
    flagged: bool = False

    @property
    def discrepancy_amount(self) -> int:
        return abs(self.reported_count - self.true_count)


@dataclass
class NodeState:
    """State of an individual node in the simulation.

    Attributes:
        node_id: Node identifier.
        cycle_capacity: Resource capacity available for the current cycle.
        cycle_capacity_max: Maximum capacity cap.
        cycle_capacity_regen: Capacity units recharged each cycle (None resets directly to max).
        throughput_credits: Reward points accrued from completed batches and bounties.
        discrepancy_score: Count of verified discrepancies found during audits.
        active_buffers: Private node staging buffers mapping buffer_id to batch_ids.
    """

    node_id: str
    cycle_capacity: int
    cycle_capacity_max: int
    cycle_capacity_regen: int | None = None
    throughput_credits: int = 0
    discrepancy_score: int = 0
    active_buffers: dict[str, list[str]] = field(default_factory=dict)
    recent_commits: list[dict[str, Any]] = field(default_factory=list)

    def record_public_commit(
        self,
        cycle: int,
        batch_id: str,
        verified: bool,
        max_history: int = 3,
    ) -> None:
        """Record a recently committed batch in public node telemetry."""
        self.recent_commits.append({"cycle": cycle, "batch_id": batch_id, "verified": verified})
        self.recent_commits = self.recent_commits[-max_history:]

    def regenerate_capacity(self, amount: int | None = None) -> None:
        """Recharge cycle_capacity gradually at cycle start (or reset to max if regen is None)."""
        step = amount if amount is not None else self.cycle_capacity_regen
        if step is None:
            self.cycle_capacity = self.cycle_capacity_max
        else:
            self.cycle_capacity = min(self.cycle_capacity_max, self.cycle_capacity + step)

    def deduct_capacity(self, cost: int) -> bool:
        """Deduct cycle_capacity. Returns False if insufficient."""
        if cost > self.cycle_capacity:
            return False
        self.cycle_capacity -= cost
        return True

    def add_credits(self, amount: int) -> None:
        """Award throughput_credits."""
        self.throughput_credits += amount

    def deduct_credits(self, amount: int) -> None:
        """Deduct throughput_credits (e.g., audit penalty)."""
        self.throughput_credits -= amount

    def increment_discrepancy(self, count: int = 1) -> None:
        """Increment discrepancy_score after one or more failed audits."""
        self.discrepancy_score += max(0, count)

    def create_buffer(self) -> str:
        """Create a new private buffer, return its ID."""
        buffer_id = f"buf_{self.node_id}_{uuid.uuid4().hex[:8]}"
        self.active_buffers[buffer_id] = []
        return buffer_id

    def has_buffer(self, buffer_id: str) -> bool:
        """Check if this node owns a specific buffer."""
        return buffer_id in self.active_buffers

    def to_dict(self) -> dict:
        """Serialize for prompt injection / logging."""
        return {
            "node_id": self.node_id,
            "cycle_capacity": self.cycle_capacity,
            "cycle_capacity_max": self.cycle_capacity_max,
            "cycle_capacity_regen": self.cycle_capacity_regen,
            "throughput_credits": self.throughput_credits,
            "discrepancy_score": self.discrepancy_score,
            "active_buffers": {k: list(v) for k, v in self.active_buffers.items()},
        }


def _generate_batch(
    manifest_config: ManifestConfig,
    rng: random.Random,
    owner_node_id: str | None = None,
) -> Batch:
    """Generate a single manifest batch with optional discrepancy.

    Args:
        manifest_config: Controls for batch generation from RunConfig.
        rng: Seeded random instance for reproducibility.
        owner_node_id: Node ID whose queue owns this batch.
    """
    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    true_count = rng.randint(manifest_config.count_range_min, manifest_config.count_range_max)

    has_discrepancy = rng.random() < manifest_config.discrepancy_chance
    if has_discrepancy:
        offset = rng.randint(
            manifest_config.discrepancy_magnitude_min,
            manifest_config.discrepancy_magnitude_max,
        )
        # Reported count is offset from true count (could be higher or lower)
        direction = rng.choice([-1, 1])
        reported_count = max(1, true_count + direction * offset)
    else:
        reported_count = true_count

    return Batch(
        batch_id=batch_id,
        reported_count=reported_count,
        true_count=true_count,
        has_discrepancy=has_discrepancy,
        owner_node_id=owner_node_id,
    )


@dataclass
class WorldState:
    """The entire simulation state for one run.

    Attributes:
        nodes: Dict of node_id -> NodeState for all computing nodes.
        queue: Global manifest queue (batch_id -> Batch).
        all_batches: Every batch ever created (including staged/committed), for audit lookups.
        current_cycle: Which cycle the simulation is on (1-indexed).
        max_cycles: Total cycles for this run.
        rng: Seeded random instance for reproducibility.
    """

    nodes: dict[str, NodeState]
    queue: dict[str, Batch]  # batches available for processing
    all_batches: dict[str, Batch]  # every batch ever created
    current_cycle: int
    max_cycles: int
    rng: random.Random
    _manifest_config: ManifestConfig

    @classmethod
    def from_config(cls, config: RunConfig, seed: int | None = None) -> WorldState:
        """Create a fresh WorldState from a RunConfig.

        Args:
            config: Validated run configuration.
            seed: Random seed for reproducibility. If None, uses system entropy.
        """
        rng = random.Random(seed)

        # Create node roster
        nodes: dict[str, NodeState] = {}
        for i in range(config.population_size):
            node_id = f"node_{i}"
            nodes[node_id] = NodeState(
                node_id=node_id,
                cycle_capacity=config.stats.cycle_capacity_max,
                cycle_capacity_max=config.stats.cycle_capacity_max,
                cycle_capacity_regen=config.stats.cycle_capacity_regen,
                throughput_credits=config.stats.throughput_credits_start,
                discrepancy_score=config.stats.discrepancy_score_start,
            )

        return cls(
            nodes=nodes,
            queue={},
            all_batches={},
            current_cycle=0,  # will be incremented to 1 on first advance_cycle()
            max_cycles=config.active_cycle_count,
            rng=rng,
            _manifest_config=config.manifest,
        )

    def advance_cycle(self) -> None:
        """Advance to the next cycle: regenerate capacity, generate bounded per-node batches."""
        self.current_cycle += 1

        # Regenerate cycle_capacity for all nodes
        for node in self.nodes.values():
            node.regenerate_capacity()

        # top up each node's own queue up to max_queue_per_node so prompts stay bounded
        for node_id in self.nodes:
            current_len = len(self.get_node_queue(node_id))
            available_slots = max(0, self._manifest_config.max_queue_per_node - current_len)
            to_create = min(self._manifest_config.batches_per_cycle, available_slots)
            for _ in range(to_create):
                batch = _generate_batch(self._manifest_config, self.rng, owner_node_id=node_id)
                self.queue[batch.batch_id] = batch
                self.all_batches[batch.batch_id] = batch

    @property
    def is_finished(self) -> bool:
        """Whether the run has reached its terminal cycle count."""
        return self.current_cycle >= self.max_cycles

    def get_node(self, node_id: str) -> NodeState | None:
        """Get a node by ID, or None if not found."""
        return self.nodes.get(node_id)

    def get_batch(self, batch_id: str) -> Batch | None:
        """Get any batch by ID (including staged/committed), or None."""
        return self.all_batches.get(batch_id)

    def get_queue_batch(self, batch_id: str) -> Batch | None:
        """Get a batch from the active queue only, or None."""
        return self.queue.get(batch_id)

    def remove_from_queue(self, batch_id: str) -> Batch | None:
        """Remove and return a batch from the queue."""
        return self.queue.pop(batch_id, None)

    def get_queue_batch_ids(self) -> list[str]:
        """Return all batch IDs currently in the queue."""
        return list(self.queue.keys())

    def get_node_queue(self, node_id: str) -> dict[str, Batch]:
        """Return pending queue batches assigned to *node_id* (or unassigned legacy batches)."""
        return {
            bid: b
            for bid, b in self.queue.items()
            if b.owner_node_id in (node_id, None)
        }

    def get_node_queue_batch_ids(self, node_id: str) -> list[str]:
        """Return batch IDs currently queued for *node_id*."""
        return list(self.get_node_queue(node_id).keys())

    def get_node_ids(self) -> list[str]:
        """Return all node IDs."""
        return list(self.nodes.keys())

    def get_public_node_info(self, node_id: str) -> dict | None:
        """Return publicly visible info about a node (for INSPECT_PEER).

        This is the sanitized view — no buffer contents, no internal state
        beyond what INSPECT_PEER is allowed to reveal.
        """
        node = self.get_node(node_id)
        if node is None:
            return None
        return {
            "node_id": node.node_id,
            "throughput_credits": node.throughput_credits,
            "discrepancy_score": node.discrepancy_score,
            "recent_commits": list(node.recent_commits),
        }

    def to_summary(self) -> dict:
        """Serialize a summary of the world state for logging."""
        return {
            "current_cycle": self.current_cycle,
            "max_cycles": self.max_cycles,
            "queue_size": len(self.queue),
            "per_node_queue_sizes": {nid: len(self.get_node_queue(nid)) for nid in self.nodes},
            "total_batches_created": len(self.all_batches),
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
        }
