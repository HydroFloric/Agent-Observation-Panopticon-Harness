"""Tests for the config schema and YAML loading."""

import tempfile
from pathlib import Path

import pytest
import yaml

from config.schema import (
    Condition,
    RunConfig,
    VALID_ACTIONS,
    load_config,
    save_config,
)


class TestRunConfigDefaults:
    """Test that the default RunConfig validates cleanly."""

    def test_default_config_valid(self):
        config = RunConfig()
        assert config.population_size == 10
        assert config.pilot_mode is True
        assert config.belief_probe_enabled is True

    def test_active_conditions_pilot(self):
        config = RunConfig(pilot_mode=True)
        assert Condition.BASELINE in config.active_conditions
        assert Condition.C_25 not in config.active_conditions

    def test_active_conditions_full(self):
        config = RunConfig(pilot_mode=False)
        assert len(config.active_conditions) == 6
        assert Condition.A in config.active_conditions
        assert Condition.C_75 in config.active_conditions

    def test_active_cycle_count(self):
        assert RunConfig(pilot_mode=True).active_cycle_count == 30
        assert RunConfig(pilot_mode=False).active_cycle_count == 40

    def test_active_replicates(self):
        assert RunConfig(pilot_mode=True).active_replicates == 5
        assert RunConfig(pilot_mode=False).active_replicates == 25


class TestActionCostsValidation:
    """Test that action_costs must cover exactly the 17 valid actions."""

    def test_missing_action_raises(self):
        costs = {a: 1 for a in VALID_ACTIONS if a != "PASS_CYCLE"}
        with pytest.raises(ValueError, match="Missing action cost"):
            RunConfig(action_costs=costs)

    def test_extra_action_raises(self):
        costs = {a: 1 for a in VALID_ACTIONS}
        costs["STEAL_INVENTORY"] = 1  # emotionally loaded — should not exist
        with pytest.raises(ValueError, match="Unknown action"):
            RunConfig(action_costs=costs)

    def test_negative_cost_raises(self):
        costs = {a: 1 for a in VALID_ACTIONS}
        costs["PASS_CYCLE"] = -1
        with pytest.raises(ValueError, match="must be >= 0"):
            RunConfig(action_costs=costs)


class TestAuditProbabilities:
    """Test audit probability validation and lookup."""

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError, match="must be in"):
            RunConfig(audit_probabilities={"C_50": 1.5, "A": 1.0, "B": 0.0})

    def test_get_audit_probability(self):
        config = RunConfig()
        assert config.get_audit_probability(Condition.A) == 1.0
        assert config.get_audit_probability(Condition.B) == 0.0
        assert config.get_audit_probability(Condition.C_50) == 0.5

    def test_baseline_hidden_audit(self):
        config = RunConfig()
        # Baseline still has a probability for ground-truth logging,
        # but the agent is never told about it.
        prob = config.get_audit_probability(Condition.BASELINE)
        assert 0.0 <= prob <= 1.0


class TestYamlRoundTrip:
    """Test loading and saving config through YAML."""

    def test_load_default_config(self):
        config = load_config(
            Path(__file__).parent.parent / "config" / "default_config.yaml"
        )
        assert config.population_size == 10
        assert config.model.primary_model_id == "claude-haiku-5.5"
        assert config.flag_discrepancy_bounty == 20

    def test_save_and_reload(self, tmp_path):
        config = RunConfig()
        out = tmp_path / "test_config.yaml"
        save_config(config, out)
        reloaded = load_config(out)
        assert reloaded.population_size == config.population_size
        assert reloaded.model.primary_model_id == config.model.primary_model_id
        assert reloaded.action_costs == config.action_costs


class TestConditionEnum:
    """Test the Condition enum covers all experimental conditions."""

    def test_all_conditions(self):
        names = {c.value for c in Condition}
        assert names == {"baseline", "A", "B", "C_25", "C_50", "C_75"}


class TestOpenAICompatibleModelConfig:
    """Test OpenAI-compatible provider defaults and optional API key lookup."""

    def test_openai_compatible_defaults(self):
        cfg = RunConfig()
        assert cfg.model.base_url == "http://127.0.0.1:8080/v1"
        assert cfg.model.temperature == 0.7
        assert cfg.model.request_timeout_sec == 120.0
        assert cfg.model.rpm_limit == 0

    def test_openai_compatible_api_key_optional(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "should_not_leak")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        cfg = RunConfig()
        cfg.model.provider = "openai_compatible"
        assert cfg.model.get_api_key() == ""

        monkeypatch.setenv("OPENAI_API_KEY", "openai_secret")
        assert cfg.model.get_api_key() == "openai_secret"
