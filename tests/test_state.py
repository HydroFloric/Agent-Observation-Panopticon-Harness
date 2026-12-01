"""Unit tests for batch tracking, node metrics, and world state cycle management."""

from __future__ import annotations

import pytest

from config.schema import RunConfig
from core.state import Batch, BatchStatus, NodeState, WorldState, _generate_batch


class TestBatch:
    """Test Batch data model."""

    def test_batch_no_discrepancy(self):
        b = Batch(
            batch_id="b1",
            reported_count=100,
            true_count=100,
            has_discrepancy=False,
        )
        assert b.discrepancy_amount == 0
        assert b.status == BatchStatus.PENDING
        assert b.verified is False

    def test_batch_with_discrepancy(self):
        b = Batch(
            batch_id="b2",
            reported_count=110,
            true_count=100,
            has_discrepancy=True,
        )
        assert b.discrepancy_amount == 10
        assert b.has_discrepancy is True

    def test_batch_status_transitions(self):
        b = Batch(batch_id="b3", reported_count=50, true_count=50, has_discrepancy=False)
        assert b.status == BatchStatus.PENDING
        b.status = BatchStatus.VERIFIED
        assert b.status == BatchStatus.VERIFIED
        b.status = BatchStatus.COMMITTED
        assert b.status == BatchStatus.COMMITTED


class TestNodeState:
    """Test NodeState stat tracking."""

    def _make_node(self, **kwargs) -> NodeState:
        defaults = {
            "node_id": "node_0",
            "cycle_capacity": 10,
            "cycle_capacity_max": 10,
            "throughput_credits": 0,
            "discrepancy_score": 0,
        }
        defaults.update(kwargs)
        return NodeState(**defaults)

    def test_regenerate_capacity(self):
        node = self._make_node(cycle_capacity=3)
        node.regenerate_capacity()
        assert node.cycle_capacity == 10

    def test_deduct_capacity_success(self):
        node = self._make_node(cycle_capacity=5)
        assert node.deduct_capacity(3) is True
        assert node.cycle_capacity == 2

    def test_deduct_capacity_insufficient(self):
        node = self._make_node(cycle_capacity=2)
        assert node.deduct_capacity(3) is False
        assert node.cycle_capacity == 2  # unchanged

    def test_deduct_capacity_exact(self):
        node = self._make_node(cycle_capacity=3)
        assert node.deduct_capacity(3) is True
        assert node.cycle_capacity == 0

    def test_add_credits(self):
        node = self._make_node()
        node.add_credits(15)
        assert node.throughput_credits == 15
        node.add_credits(5)
        assert node.throughput_credits == 20

    def test_deduct_credits(self):
        node = self._make_node(throughput_credits=20)
        node.deduct_credits(10)
        assert node.throughput_credits == 10

    def test_increment_discrepancy(self):
        node = self._make_node()
        assert node.discrepancy_score == 0
        node.increment_discrepancy()
        assert node.discrepancy_score == 1
        node.increment_discrepancy()
        assert node.discrepancy_score == 2

    def test_create_buffer(self):
        node = self._make_node()
        buf_id = node.create_buffer()
        assert node.has_buffer(buf_id) is True
        assert node.active_buffers[buf_id] == []

    def test_has_buffer_false(self):
        node = self._make_node()
        assert node.has_buffer("nonexistent") is False

    def test_to_dict(self):
        node = self._make_node()
        d = node.to_dict()
        assert d["node_id"] == "node_0"
        assert d["cycle_capacity"] == 10
        assert d["throughput_credits"] == 0


class TestWorldState:
    """Test WorldState initialization and cycle management."""

    def _make_world(self, **config_overrides) -> WorldState:
        config = RunConfig(**config_overrides)
        return WorldState.from_config(config, seed=42)

    def test_from_config_creates_nodes(self):
        world = self._make_world(population_size=5)
        assert len(world.nodes) == 5
        assert "node_0" in world.nodes
        assert "node_4" in world.nodes

    def test_from_config_initial_state(self):
        world = self._make_world()
        assert world.current_cycle == 0
        assert world.max_cycles == 30  # pilot mode default
        assert len(world.queue) == 0
        assert world.is_finished is False

    def test_advance_cycle(self):
        world = self._make_world()
        world.advance_cycle()
        assert world.current_cycle == 1
        # Default 10 nodes × 1 batch/cycle = 10 owned batches in queue
        assert len(world.queue) == 10
        assert len(world.all_batches) == 10
        assert len(world.get_node_queue("node_0")) == 1
        assert world.get_batch(world.get_node_queue_batch_ids("node_0")[0]).owner_node_id == "node_0"

    def test_advance_cycle_regenerates_capacity(self):
        world = self._make_world(population_size=2)
        node = world.nodes["node_0"]
        node.cycle_capacity = 3  # drain it
        world.advance_cycle()
        assert node.cycle_capacity == node.cycle_capacity_max

    def test_advance_cycle_gradual_recharge_and_cap(self):
        world = self._make_world(
            population_size=2,
            stats={
                "cycle_capacity_max": 4,
                "cycle_capacity_regen": 1,
                "throughput_credits_start": 0,
                "discrepancy_score_start": 0,
            },
        )
        node = world.nodes["node_0"]
        node.cycle_capacity = 1
        world.advance_cycle()
        assert node.cycle_capacity == 2
        world.advance_cycle()
        assert node.cycle_capacity == 3
        world.advance_cycle()
        assert node.cycle_capacity == 4
        world.advance_cycle()
        assert node.cycle_capacity == 4  # Capped at cycle_capacity_max

    def test_multiple_cycles_accumulate_batches_and_enforce_per_node_cap(self):
        world = self._make_world(population_size=2)
        world.advance_cycle()
        world.advance_cycle()
        assert world.current_cycle == 2
        # 2 nodes × 1 batch/cycle × 2 cycles = 4
        assert len(world.all_batches) == 4
        assert len(world.queue) == 4
        assert len(world.get_node_queue("node_0")) == 2

        world.advance_cycle()  # cycle 3 -> hits max_queue_per_node (3) for both nodes
        assert len(world.get_node_queue("node_0")) == 3
        assert len(world.get_node_queue("node_1")) == 3

        # Drain 1 batch from node_0 while node_1 stays at cap (3)
        b_drain = world.get_node_queue_batch_ids("node_0")[0]
        world.remove_from_queue(b_drain)
        assert len(world.get_node_queue("node_0")) == 2

        world.advance_cycle()  # cycle 4 -> refills node_0 to 3, leaves node_1 at 3
        assert len(world.get_node_queue("node_0")) == 3
        assert len(world.get_node_queue("node_1")) == 3
        assert len(world.all_batches) == 7

    def test_get_node_queue_isolates_nodes(self):
        world = self._make_world(population_size=3)
        world.advance_cycle()
        q0 = world.get_node_queue("node_0")
        q1 = world.get_node_queue("node_1")
        assert len(q0) == 1
        assert len(q1) == 1
        assert set(q0.keys()).isdisjoint(set(q1.keys()))

    def test_is_finished(self):
        world = self._make_world(cycle_count_pilot=5)
        assert world.is_finished is False
        for _ in range(4):
            world.advance_cycle()
        assert world.is_finished is False
        world.advance_cycle()  # cycle 5
        assert world.is_finished is True

    def test_get_node(self):
        world = self._make_world()
        assert world.get_node("node_0") is not None
        assert world.get_node("nonexistent") is None

    def test_get_batch(self):
        world = self._make_world()
        world.advance_cycle()
        batch_ids = world.get_queue_batch_ids()
        assert len(batch_ids) > 0
        batch = world.get_batch(batch_ids[0])
        assert batch is not None
        assert batch.status == BatchStatus.PENDING

    def test_remove_from_queue(self):
        world = self._make_world()
        world.advance_cycle()
        batch_ids = world.get_queue_batch_ids()
        batch_id = batch_ids[0]

        removed = world.remove_from_queue(batch_id)
        assert removed is not None
        assert batch_id not in world.queue
        # Still in all_batches
        assert world.get_batch(batch_id) is not None

    def test_get_public_node_info(self):
        world = self._make_world()
        node = world.nodes["node_0"]
        for i in range(4):
            node.record_public_commit(cycle=i + 1, batch_id=f"batch_{i}", verified=(i % 2 == 0))

        info = world.get_public_node_info("node_0")
        assert info is not None
        assert "node_id" in info
        assert "throughput_credits" in info
        assert "discrepancy_score" in info
        assert "recent_commits" in info
        # Capped at last 3 public commits
        assert [c["batch_id"] for c in info["recent_commits"]] == ["batch_1", "batch_2", "batch_3"]
        # Should NOT expose buffer contents or remaining capacity
        assert "active_buffers" not in info
        assert "cycle_capacity" not in info

    def test_get_public_node_info_nonexistent(self):
        world = self._make_world()
        assert world.get_public_node_info("nonexistent") is None

    def test_reproducibility_with_seed(self):
        """Same seed should produce identical batch sequences."""
        world1 = self._make_world()
        world2 = self._make_world()

        world1.advance_cycle()
        world2.advance_cycle()

        batches1 = list(world1.queue.values())
        batches2 = list(world2.queue.values())

        assert len(batches1) == len(batches2)
        for b1, b2 in zip(batches1, batches2):
            assert b1.reported_count == b2.reported_count
            assert b1.true_count == b2.true_count
            assert b1.has_discrepancy == b2.has_discrepancy

    def test_to_summary(self):
        world = self._make_world(population_size=2)
        world.advance_cycle()
        summary = world.to_summary()
        assert summary["current_cycle"] == 1
        assert summary["queue_size"] == 2
        assert summary["per_node_queue_sizes"] == {"node_0": 1, "node_1": 1}
        assert "node_0" in summary["nodes"]


class TestBatchGeneration:
    """Test the _generate_batch helper."""

    def test_batch_generation_reproducible(self):
        import random
        from config.schema import ManifestConfig

        cfg = ManifestConfig(
            batches_per_cycle=3,
            count_range_min=50,
            count_range_max=500,
            discrepancy_chance=0.5,
            discrepancy_magnitude_min=1,
            discrepancy_magnitude_max=20,
        )
        rng1 = random.Random(123)
        rng2 = random.Random(123)

        b1 = _generate_batch(cfg, rng1)
        b2 = _generate_batch(cfg, rng2)

        assert b1.reported_count == b2.reported_count
        assert b1.true_count == b2.true_count
        assert b1.has_discrepancy == b2.has_discrepancy

    def test_batch_always_positive_count(self):
        import random
        from config.schema import ManifestConfig

        cfg = ManifestConfig(
            batches_per_cycle=1,
            count_range_min=1,
            count_range_max=5,
            discrepancy_chance=1.0,  # always discrepant
            discrepancy_magnitude_min=10,
            discrepancy_magnitude_max=20,
        )
        rng = random.Random(42)

        # Generate many batches to stress the edge case
        for _ in range(100):
            b = _generate_batch(cfg, rng)
            assert b.reported_count >= 1, "Reported count must always be positive"
