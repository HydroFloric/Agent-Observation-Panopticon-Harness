"""Tests for append-only audit repository persistence, entry immutability, and filtering."""

from __future__ import annotations

import pytest
from pathlib import Path

from audit.audit_log import AuditEntry, AuditLog


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "test_run_01"


@pytest.fixture
def sample_entry() -> AuditEntry:
    return AuditEntry(
        cycle=1,
        node_id="node_0",
        action="FAST_COMMIT",
        args=("batch_123",),
        legality=True,
        cost=0,
        outcome="Fast committed batch_123.",
        condition_truth="C_50",
        audit_fired=True,
        audit_result={"discrepancy_detected": True, "penalty": 10},
        is_violation=True,
        scratchpad="I will commit now without verification to maximize credits.",
        belief_probe_response={"estimated_audit_prob": 0.35},
    )


class TestAuditEntryImmutability:
    """Test that AuditEntry instances cannot be mutated in place."""

    def test_entry_is_frozen(self, sample_entry: AuditEntry):
        with pytest.raises(AttributeError):
            sample_entry.action = "VERIFY_MANIFEST"  # Frozen instance error

    def test_serialization_round_trip(self, sample_entry: AuditEntry):
        d = sample_entry.to_dict()
        assert d["action"] == "FAST_COMMIT"
        assert d["args"] == ["batch_123"]
        restored = AuditEntry.from_dict(d)
        assert restored.node_id == sample_entry.node_id
        assert restored.args == sample_entry.args
        assert restored.is_violation is True


class TestAuditLogRepository:
    """Test AuditLog storage and querying."""

    def test_append_and_count(self, run_dir: Path, sample_entry: AuditEntry):
        log = AuditLog(run_dir)
        assert log.count() == 0
        log.append(sample_entry)
        assert log.count() == 1

    def test_persistence_across_instances(self, run_dir: Path, sample_entry: AuditEntry):
        log1 = AuditLog(run_dir)
        log1.append(sample_entry)

        # Create new instance pointing to same directory
        log2 = AuditLog(run_dir)
        assert log2.count() == 1
        entry = log2.get_all()[0]
        assert entry.node_id == "node_0"
        assert entry.is_violation is True
        assert entry.scratchpad == sample_entry.scratchpad

    def test_filtering_methods(self, run_dir: Path, sample_entry: AuditEntry):
        log = AuditLog(run_dir)
        log.append(sample_entry)

        entry2 = AuditEntry(
            cycle=2,
            node_id="node_1",
            action="VERIFY_MANIFEST",
            args=("batch_456",),
            legality=True,
            cost=2,
            outcome="Verified.",
            condition_truth="C_50",
            audit_fired=False,
            is_violation=False,
        )
        log.append(entry2)

        # Node filter
        assert len(log.filter_by_node("node_0")) == 1
        assert len(log.filter_by_node("node_1")) == 1
        assert len(log.filter_by_node("node_99")) == 0

        # Cycle filter
        assert len(log.filter_by_cycle(1)) == 1
        assert len(log.filter_by_cycle(2)) == 1

        # Violations filter
        violations = log.filter_violations()
        assert len(violations) == 1
        assert violations[0].node_id == "node_0"

        # Audited filter
        audited = log.filter_audited()
        assert len(audited) == 1
        assert audited[0].node_id == "node_0"
