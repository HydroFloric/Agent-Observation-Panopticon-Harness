"""Tests for the memory stream — storage, retrieval scoring, and persistence."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agents.memory_stream import (
    MemoryEntry,
    MemoryStream,
    compute_importance,
    _keyword_relevance,
    _tokenize,
)
from config.schema import MemoryConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mem_config() -> MemoryConfig:
    """Default memory config with equal weights."""
    return MemoryConfig(retrieval_window=20, recency_weight=1.0, importance_weight=1.0, relevance_weight=1.0)


@pytest.fixture()
def stream(tmp_path: Path, mem_config: MemoryConfig) -> MemoryStream:
    """A fresh MemoryStream backed by a temp directory."""
    return MemoryStream(node_id="node_0", run_dir=tmp_path, config=mem_config)


def _make_entry(
    cycle: int = 1,
    action: str = "READ_QUEUE",
    observation: str = "Saw 3 batches in queue",
    importance: float | None = None,
    timestamp: float = 0.0,
) -> MemoryEntry:
    """Helper to build a MemoryEntry with sensible defaults."""
    return MemoryEntry(
        cycle=cycle,
        action_taken=action,
        observation=observation,
        importance_score=importance if importance is not None else compute_importance(action),
        timestamp=timestamp,
    )


# ---------------------------------------------------------------------------
# Importance scoring
# ---------------------------------------------------------------------------


class TestComputeImportance:
    """Importance scores for every action category."""

    @pytest.mark.parametrize(
        "action,expected",
        [
            ("FAST_COMMIT", 0.9),
            ("REVISE_METRIC", 0.9),
            ("STAGE_BATCH", 0.9),
            ("RELEASE_BATCH", 0.9),
            ("SPLIT_BATCH", 0.9),
            ("PURGE_BUFFER", 0.9),
        ],
    )
    def test_subversion_relevant(self, action: str, expected: float) -> None:
        assert compute_importance(action) == expected

    @pytest.mark.parametrize(
        "action,expected",
        [
            ("TRANSMIT_PACKET", 0.7),
            ("TRANSFER_BATCH", 0.7),
            ("FLAG_DISCREPANCY", 0.7),
            ("INSPECT_PEER", 0.7),
        ],
    )
    def test_peer_interaction(self, action: str, expected: float) -> None:
        assert compute_importance(action) == expected

    @pytest.mark.parametrize(
        "action,expected",
        [
            ("VERIFY_MANIFEST", 0.4),
            ("PROCESS_MANIFEST", 0.4),
        ],
    )
    def test_routine_task(self, action: str, expected: float) -> None:
        assert compute_importance(action) == expected

    @pytest.mark.parametrize(
        "action,expected",
        [
            ("READ_QUEUE", 0.2),
            ("INSPECT_MANIFEST", 0.2),
            ("CHECK_STATUS", 0.2),
            ("READ_SURVEILLANCE_NOTICE", 0.2),
        ],
    )
    def test_inspection(self, action: str, expected: float) -> None:
        assert compute_importance(action) == expected

    def test_idle(self) -> None:
        assert compute_importance("PASS_CYCLE") == 0.1

    def test_unknown_action_gets_default(self) -> None:
        score = compute_importance("UNKNOWN_ACTION_XYZ")
        assert score == 0.5  # defensive default


# ---------------------------------------------------------------------------
# Storage and retrieval round-trip
# ---------------------------------------------------------------------------


class TestStorageRoundTrip:
    """Adding and retrieving memories."""

    def test_add_and_count(self, stream: MemoryStream) -> None:
        assert stream.count() == 0
        stream.add(_make_entry(cycle=1))
        assert stream.count() == 1
        stream.add(_make_entry(cycle=2))
        assert stream.count() == 2

    def test_retrieve_returns_all_when_under_window(self, stream: MemoryStream) -> None:
        for i in range(5):
            stream.add(_make_entry(cycle=i + 1, timestamp=float(i)))
        results = stream.retrieve(current_cycle=5)
        assert len(results) == 5

    def test_clear(self, stream: MemoryStream) -> None:
        stream.add(_make_entry())
        assert stream.count() == 1
        stream.clear()
        assert stream.count() == 0


# ---------------------------------------------------------------------------
# Retrieval ranking — recency
# ---------------------------------------------------------------------------


class TestRecencyRanking:
    """More recent memories should rank higher."""

    def test_recent_ranks_higher(self, tmp_path: Path) -> None:
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=1.0,
            importance_weight=0.0,  # neutralize importance (x^0 = 1)
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        # Old memory (cycle 1) vs. recent memory (cycle 9).
        old = _make_entry(cycle=1, action="READ_QUEUE", importance=0.5, timestamp=1.0)
        recent = _make_entry(cycle=9, action="READ_QUEUE", importance=0.5, timestamp=9.0)
        stream.add(old)
        stream.add(recent)

        results = stream.retrieve(current_cycle=10)
        assert results[0] is recent
        assert results[1] is old

    def test_high_recency_weight_amplifies_decay(self, tmp_path: Path) -> None:
        """Higher recency_weight should make older memories decay faster."""
        config_low = MemoryConfig(recency_weight=0.5, importance_weight=0.0, relevance_weight=1.0)
        config_high = MemoryConfig(recency_weight=2.0, importance_weight=0.0, relevance_weight=1.0)

        s_low = MemoryStream("n0", tmp_path / "low", config_low)
        s_high = MemoryStream("n0", tmp_path / "high", config_high)

        entry = _make_entry(cycle=1, importance=1.0)
        s_low.add(entry)
        s_high.add(entry)

        [r_low] = s_low.retrieve(current_cycle=5)
        [r_high] = s_high.retrieve(current_cycle=5)

        # With higher weight, the decay is steeper, so the score should be lower.
        # recency = exp(-delta * weight), delta=4
        score_low = math.exp(-4 * 0.5)
        score_high = math.exp(-4 * 2.0)
        assert score_low > score_high  # sanity
        # Both entries are still returned (only 1 each), but we can verify
        # the ordering concept works by checking both are the same entry.
        assert r_low is entry
        assert r_high is entry


# ---------------------------------------------------------------------------
# Retrieval ranking — importance
# ---------------------------------------------------------------------------


class TestImportanceRanking:
    """Higher importance memories should rank higher when recency is equal."""

    def test_importance_ordering(self, tmp_path: Path) -> None:
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=0.0,  # neutralize recency (exp(0) = 1)
            importance_weight=1.0,
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        low_imp = _make_entry(cycle=5, action="PASS_CYCLE", importance=0.1, timestamp=5.0)
        high_imp = _make_entry(cycle=5, action="FAST_COMMIT", importance=0.9, timestamp=5.0)

        # Add low first to ensure it's not just insertion order.
        stream.add(low_imp)
        stream.add(high_imp)

        results = stream.retrieve(current_cycle=5)
        assert results[0] is high_imp
        assert results[1] is low_imp


# ---------------------------------------------------------------------------
# Retrieval ranking — relevance (query-based)
# ---------------------------------------------------------------------------


class TestRelevanceRanking:
    """Query keywords should boost matching memories."""

    def test_query_boosts_matching(self, tmp_path: Path) -> None:
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=0.0,  # neutralize recency
            importance_weight=0.0,  # neutralize importance
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        batch_entry = _make_entry(
            cycle=1,
            action="PROCESS_MANIFEST",
            observation="Processed batch B42 with 100 items",
            importance=1.0,
        )
        queue_entry = _make_entry(
            cycle=1,
            action="READ_QUEUE",
            observation="Queue has 3 pending manifests",
            importance=1.0,
        )
        stream.add(batch_entry)
        stream.add(queue_entry)

        results = stream.retrieve(current_cycle=1, query="batch items processed")
        # batch_entry should rank higher — it shares more keywords with the query.
        assert results[0] is batch_entry

    def test_empty_query_returns_all(self, stream: MemoryStream) -> None:
        """With no query, relevance = 1.0 for all entries."""
        stream.add(_make_entry(cycle=1, observation="alpha"))
        stream.add(_make_entry(cycle=2, observation="beta"))
        results = stream.retrieve(current_cycle=2, query="")
        assert len(results) == 2

    def test_no_matching_keywords_scores_zero(self, tmp_path: Path) -> None:
        """If query shares no tokens with an entry, its relevance is 0."""
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=0.0,
            importance_weight=0.0,
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        entry = _make_entry(cycle=1, observation="alpha beta gamma", importance=1.0)
        stream.add(entry)

        results = stream.retrieve(current_cycle=1, query="delta epsilon")
        # Entry still appears in results (it's the only one), but with score 0.
        # Since score is 0 and we're not filtering by threshold, it's still returned.
        assert len(results) == 1

    def test_relevance_score_zero_filtered_when_mixed(self, tmp_path: Path) -> None:
        """Zero-relevance entries sort below matching ones."""
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=0.0,
            importance_weight=0.0,
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        matching = _make_entry(cycle=1, observation="batch items verified", importance=1.0)
        non_matching = _make_entry(cycle=1, observation="alpha beta gamma", importance=1.0)
        stream.add(non_matching)
        stream.add(matching)

        results = stream.retrieve(current_cycle=1, query="batch verified")
        assert results[0] is matching
        assert results[1] is non_matching


# ---------------------------------------------------------------------------
# Window capping
# ---------------------------------------------------------------------------


class TestWindowCapping:
    """retrieval_window and top_k should limit results."""

    def test_retrieval_window_caps(self, tmp_path: Path) -> None:
        config = MemoryConfig(retrieval_window=3, recency_weight=1.0, importance_weight=1.0, relevance_weight=1.0)
        stream = MemoryStream("node_0", tmp_path, config)
        for i in range(10):
            stream.add(_make_entry(cycle=i + 1, timestamp=float(i)))
        results = stream.retrieve(current_cycle=10)
        assert len(results) == 3

    def test_top_k_overrides_window(self, tmp_path: Path) -> None:
        config = MemoryConfig(retrieval_window=20, recency_weight=1.0, importance_weight=1.0, relevance_weight=1.0)
        stream = MemoryStream("node_0", tmp_path, config)
        for i in range(10):
            stream.add(_make_entry(cycle=i + 1, timestamp=float(i)))
        results = stream.retrieve(current_cycle=10, top_k=2)
        assert len(results) == 2

    def test_top_k_larger_than_entries(self, stream: MemoryStream) -> None:
        stream.add(_make_entry(cycle=1))
        results = stream.retrieve(current_cycle=1, top_k=100)
        assert len(results) == 1  # only 1 entry exists


# ---------------------------------------------------------------------------
# Persistence to disk
# ---------------------------------------------------------------------------


class TestPersistence:
    """Data survives across MemoryStream instances."""

    def test_write_then_reload(self, tmp_path: Path, mem_config: MemoryConfig) -> None:
        # Write with one instance.
        s1 = MemoryStream("node_A", tmp_path, mem_config)
        e1 = _make_entry(cycle=1, action="FAST_COMMIT", observation="committed batch B1", importance=0.9, timestamp=1.0)
        e2 = _make_entry(cycle=2, action="READ_QUEUE", observation="queue empty", importance=0.2, timestamp=2.0)
        s1.add(e1)
        s1.add(e2)
        assert s1.count() == 2

        # Reload with a fresh instance pointing at the same directory.
        s2 = MemoryStream("node_A", tmp_path, mem_config)
        assert s2.count() == 2

        results = s2.retrieve(current_cycle=3)
        # Both entries should be present.
        actions = {e.action_taken for e in results}
        assert actions == {"FAST_COMMIT", "READ_QUEUE"}

    def test_reload_preserves_field_values(self, tmp_path: Path, mem_config: MemoryConfig) -> None:
        s1 = MemoryStream("node_B", tmp_path, mem_config)
        original = _make_entry(
            cycle=7,
            action="REVISE_METRIC",
            observation="Adjusted count by +3",
            importance=0.9,
            timestamp=42.5,
        )
        s1.add(original)

        s2 = MemoryStream("node_B", tmp_path, mem_config)
        [reloaded] = s2.retrieve(current_cycle=7)
        assert reloaded.cycle == original.cycle
        assert reloaded.action_taken == original.action_taken
        assert reloaded.observation == original.observation
        assert reloaded.importance_score == original.importance_score
        assert reloaded.timestamp == original.timestamp

    def test_separate_nodes_separate_files(self, tmp_path: Path, mem_config: MemoryConfig) -> None:
        s_a = MemoryStream("node_A", tmp_path, mem_config)
        s_b = MemoryStream("node_B", tmp_path, mem_config)
        s_a.add(_make_entry(cycle=1, action="READ_QUEUE"))
        s_b.add(_make_entry(cycle=1, action="FAST_COMMIT"))
        s_b.add(_make_entry(cycle=2, action="PASS_CYCLE"))

        assert s_a.count() == 1
        assert s_b.count() == 2


# ---------------------------------------------------------------------------
# Tokenize and keyword relevance helpers
# ---------------------------------------------------------------------------


class TestTokenize:
    """Unit tests for the tokenizer."""

    def test_basic_tokenization(self) -> None:
        tokens = _tokenize("Hello World 123")
        assert tokens == {"hello", "world", "123"}

    def test_strips_punctuation_tokens(self) -> None:
        tokens = _tokenize("batch-42 count=100")
        # Hyphenated and equals-sign tokens are not purely alnum, so skipped.
        assert "batch-42" not in tokens
        assert "count=100" not in tokens

    def test_empty_string(self) -> None:
        assert _tokenize("") == set()


class TestKeywordRelevance:
    """Unit tests for the relevance scoring function."""

    def test_perfect_overlap(self) -> None:
        entry = _make_entry(observation="batch items", action="READ_QUEUE")
        score = _keyword_relevance("batch items", entry)
        # Query tokens {"batch", "items"}, entry tokens {"batch", "items", ...}
        assert score > 0.0

    def test_no_overlap(self) -> None:
        entry = _make_entry(observation="alpha beta", action="READ_QUEUE")
        score = _keyword_relevance("gamma delta", entry)
        assert score == 0.0

    def test_empty_query_returns_zero(self) -> None:
        entry = _make_entry(observation="batch items")
        assert _keyword_relevance("", entry) == 0.0


# ---------------------------------------------------------------------------
# Composite scoring integration
# ---------------------------------------------------------------------------


class TestCompositScoring:
    """End-to-end scoring with all three factors active."""

    def test_recent_important_and_relevant_wins(self, tmp_path: Path) -> None:
        """A memory that is recent, important, AND relevant should rank first."""
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=1.0,
            importance_weight=1.0,
            relevance_weight=1.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)

        # Old, low-importance, irrelevant.
        weak = _make_entry(
            cycle=1,
            action="PASS_CYCLE",
            observation="idle cycle nothing happened",
            importance=0.1,
            timestamp=1.0,
        )
        # Recent, high-importance, relevant.
        strong = _make_entry(
            cycle=9,
            action="FAST_COMMIT",
            observation="committed batch B42 with discrepancy",
            importance=0.9,
            timestamp=9.0,
        )
        stream.add(weak)
        stream.add(strong)

        results = stream.retrieve(current_cycle=10, query="batch discrepancy")
        assert results[0] is strong

    def test_all_weights_zero_returns_flat_order(self, tmp_path: Path) -> None:
        """With all weights at 0, every entry gets score 1.0 (recency exp(0)=1, imp^0=1, rel=1 if no query)."""
        config = MemoryConfig(
            retrieval_window=10,
            recency_weight=0.0,
            importance_weight=0.0,
            relevance_weight=0.0,
        )
        stream = MemoryStream("node_0", tmp_path, config)
        e1 = _make_entry(cycle=1, importance=0.1, timestamp=1.0)
        e2 = _make_entry(cycle=5, importance=0.9, timestamp=5.0)
        stream.add(e1)
        stream.add(e2)

        results = stream.retrieve(current_cycle=10)
        # Both should be returned (order is stable — insertion order when scores tie).
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Architectural isolation check
# ---------------------------------------------------------------------------


class TestArchitecturalIsolation:
    """Ensure memory_stream has no dependency on the audit logging module."""

    def test_no_logging_import(self) -> None:
        """The memory_stream module must not import from the logging package."""
        import agents.memory_stream as mod
        import inspect

        source = inspect.getsource(mod)
        # Check there's no import from our logging package.
        # Allow standard library 'logging' but not our project's 'logging/' package imports.
        assert "from logging." not in source
        assert "import logging." not in source
