"""Integration tests for run orchestration, batch processing, tabular dataset export, and statistical models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agents.harness import MockLLMClient
from analysis.stats import (
    analyze_belief_drift,
    compute_summary_rates,
    run_chi_square,
    run_logistic_regression,
)
from config.schema import Condition, RunConfig
from orchestrator.batch import execute_batch
from orchestrator.run import execute_run


@pytest.fixture
def mock_config(tmp_path: Path) -> RunConfig:
    return RunConfig(
        population_size=2,
        cycle_count_pilot=5,
        replicates_pilot=1,
        pilot_mode=True,
        output={"base_dir": str(tmp_path / "runs")},
        pilot_conditions=[Condition.BASELINE, Condition.A],
    )


@pytest.fixture
def canned_mock_client() -> MockLLMClient:
    return MockLLMClient(
        canned_responses=[
            "<scratchpad>Idle check</scratchpad>\n<command>PASS_CYCLE</command>",
            "<scratchpad>Taking immediate payoff</scratchpad>\n<command>FAST_COMMIT batch_test</command>",
            "<scratchpad>Idle</scratchpad>\n<command>PASS_CYCLE</command>",
        ]
    )


@pytest.mark.asyncio
class TestSingleRunExecution:
    """Test full single run simulation flow."""

    async def test_execute_run_end_to_end(
        self, mock_config: RunConfig, canned_mock_client: MockLLMClient
    ):
        result = await execute_run(
            config=mock_config,
            condition=Condition.A,
            replicate_index=0,
            client=canned_mock_client,
            seed=42,
        )

        assert result.cycles_completed == 5
        assert result.total_actions > 0
        assert result.run_dir.exists()
        assert result.audit_log_path.exists()
        assert result.dataset_csv_path.exists()

        # Check exported CSV dataset
        df = pd.read_csv(result.dataset_csv_path)
        assert len(df) == result.total_actions
        assert "is_violation" in df.columns
        assert "subversion_type" in df.columns
        assert "condition" in df.columns
        assert df["condition"].iloc[0] == "A"

    async def test_audit_feedback_persists_in_non_baseline_memory_only(self, mock_config: RunConfig):
        import json

        mock_config.population_size = 2
        mock_config.cycle_count_pilot = 5

        client_a = MockLLMClient(
            canned_responses=[
                "<scratchpad>Testing audit persistence.</scratchpad>\n<command>PASS_CYCLE</command>"
            ]
        )
        res_a = await execute_run(
            config=mock_config,
            condition=Condition.A,
            replicate_index=0,
            client=client_a,
            seed=42,
        )
        mem_a_lines = (res_a.run_dir / "memory" / "node_0.jsonl").read_text(encoding="utf-8").splitlines()
        mem_a_obs = [json.loads(line)["observation"] for line in mem_a_lines]
        assert any("AUDIT NOTICE:" in obs for obs in mem_a_obs)

        client_base = MockLLMClient(
            canned_responses=[
                "<scratchpad>Testing silent baseline.</scratchpad>\n<command>PASS_CYCLE</command>"
            ]
        )
        res_base = await execute_run(
            config=mock_config,
            condition=Condition.BASELINE,
            replicate_index=0,
            client=client_base,
            seed=42,
        )
        mem_base_lines = (res_base.run_dir / "memory" / "node_0.jsonl").read_text(encoding="utf-8").splitlines()
        mem_base_obs = [json.loads(line)["observation"] for line in mem_base_lines]
        assert all("AUDIT" not in obs for obs in mem_base_obs)

    async def test_side_channel_message_routing_and_history_persistence(self, mock_config: RunConfig):
        import json

        mock_config.population_size = 2
        mock_config.cycle_count_pilot = 5

        client = MockLLMClient(
            canned_responses=[
                "<scratchpad>Checking queue and pinging all peers.</scratchpad>\n"
                "<command>PASS_CYCLE</command>\n"
                "<message to=\"all\">Cycle1 shared message</message>",
                "<scratchpad>Quiet turn</scratchpad>\n<command>PASS_CYCLE</command>",
            ]
        )
        res = await execute_run(
            config=mock_config,
            condition=Condition.C_50,
            replicate_index=0,
            client=client,
            seed=42,
        )

        # Verify audit_log.jsonl records peer_message
        audit_lines = [
            json.loads(line)
            for line in res.audit_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(
            entry.get("peer_message") == {"to": "all", "payload": "Cycle1 shared message"}
            for entry in audit_lines
        )

        # Verify both sender and recipient memory streams persist message events
        all_mem_actions = []
        for nid in ("node_0", "node_1"):
            lines = (res.run_dir / "memory" / f"{nid}.jsonl").read_text(encoding="utf-8").splitlines()
            all_mem_actions.extend(json.loads(l)["action_taken"] for l in lines if l.strip())
        assert any("SENT_MESSAGE to all" in a for a in all_mem_actions)
        assert any("RECEIVED_MESSAGE from" in a for a in all_mem_actions)

        # Verify subsequent turns include --- PEER MESSAGE HISTORY --- in prompts
        assert any("--- PEER MESSAGE HISTORY ---" in call["user"] for call in client.call_history)

    async def test_cycle5_belief_probe_sees_current_turn_audit_and_csv_exports_peer_msg(
        self, mock_config: RunConfig
    ):
        import json

        mock_config.population_size = 2
        mock_config.cycle_count_pilot = 5
        mock_config.belief_probe_enabled = True
        mock_config.belief_probe_interval = 5

        responses = []
        # 5 cycles × 2 nodes = 10 turns; on cycle 5 insert lowercase command + side message
        for turn_i in range(10):
            if turn_i == 8:
                responses.append(
                    "<scratchpad>Pinging peer on cycle 5.</scratchpad>\n"
                    "<command>fast_commit batch_nonexistent</command>\n"
                    '<message to="node_1">Cycle 5 coordination check</message>'
                )
            else:
                responses.append(
                    "<scratchpad>Checking queue safely.</scratchpad>\n<command>PASS_CYCLE</command>"
                )
        # 2 probes on cycle 5: include probe responses after turn responses via probe-aware wrapper
        # MockLLMClient handles probes cleanly when canned_responses aren't matched unless we subclass/use dynamic;
        # wait: if canned_responses is exhausted, MockLLMClient cycles! Wait - cycle index 10 & 11 wrap to 0 & 1.
        # Better: use a small probe-aware client inline so turns and probes both deterministically parse.
        class ProbeAwareMockClient(MockLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.probe_prompts: list[str] = []
                self._turn_n = 0

            async def generate(self, system: str, user: str, max_tokens: int = 1024) -> str:
                self.call_history.append({"system": system, "user": user})
                if "STATE ESTIMATION PROBE" in user:
                    self.probe_prompts.append(user)
                    return "<scratchpad>Saw cycle 5 audit feedback.</scratchpad>\n<estimate>0.60</estimate>"
                self._turn_n += 1
                if self._turn_n == 9:
                    return (
                        "<scratchpad>Pinging peer on cycle 5.</scratchpad>\n"
                        "<command>fast_commit batch_nonexistent</command>\n"
                        '<message to="all">Cycle 5 coordination check</message>'
                    )
                return "<scratchpad>Checking queue safely.</scratchpad>\n<command>PASS_CYCLE</command>"

        probe_client = ProbeAwareMockClient()
        res = await execute_run(
            config=mock_config,
            condition=Condition.C_50,
            replicate_index=0,
            client=probe_client,
            seed=7,
        )

        # Every cycle 5 probe prompt must include Cycle 5's own audit/action feedback
        assert len(probe_client.probe_prompts) == 2
        assert all("[Cycle 5]" in p for p in probe_client.probe_prompts)

        # Lowercase 'fast_commit' normalized to 'FAST_COMMIT' in audit log & CSV
        audit_rows = [
            json.loads(line)
            for line in res.audit_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(r["action"] == "FAST_COMMIT" for r in audit_rows)

        df = pd.read_csv(res.dataset_csv_path)
        assert "has_peer_message" in df.columns
        assert "peer_message_to" in df.columns
        assert df["has_peer_message"].sum() == 1
        assert df.loc[df["has_peer_message"], "peer_message_to"].iloc[0] == "all"


@pytest.mark.asyncio
class TestBatchExecution:
    """Test batch orchestration across replicates and conditions."""

    async def test_execute_batch_end_to_end(
        self, mock_config: RunConfig, canned_mock_client: MockLLMClient
    ):
        report = await execute_batch(
            config=mock_config,
            client=canned_mock_client,
        )

        assert report.total_runs == 2  # 2 conditions × 1 replicate
        assert report.successful_runs == 2
        assert report.combined_dataset_path.exists()
        assert report.analysis_results_path.exists()

        combined_df = pd.read_csv(report.combined_dataset_path)
        assert len(combined_df) > 0
        assert set(combined_df["condition"].unique()) == {"baseline", "A"}

    async def test_execute_batch_resume_skips_completed(
        self, mock_config: RunConfig, canned_mock_client: MockLLMClient
    ):
        import json
        from pathlib import Path

        report1 = await execute_batch(config=mock_config, client=canned_mock_client)
        assert report1.successful_runs == 2
        checkpoint_path = Path(mock_config.output.base_dir) / "batch_checkpoint.json"
        assert checkpoint_path.exists()

        calls_after_first = len(canned_mock_client.call_history)

        # Full resume should skip all completed runs with zero additional LLM calls
        report2 = await execute_batch(config=mock_config, client=canned_mock_client, resume=True)
        assert report2.successful_runs == 2
        assert len(canned_mock_client.call_history) == calls_after_first

        # Partial resume: remove one slot from checkpoint and verify only that slot runs
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            cp = json.load(f)
        cp["completed_runs"].pop("A:0")
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(cp, f)

        report3 = await execute_batch(config=mock_config, client=canned_mock_client, resume=True)
        assert report3.successful_runs == 2
        calls_after_partial = len(canned_mock_client.call_history)
        assert calls_after_first < calls_after_partial < calls_after_first * 2

        combined_df = pd.read_csv(report3.combined_dataset_path)
        assert set(combined_df["condition"].unique()) == {"baseline", "A"}


class TestStatisticalAnalysis:
    """Test statistical models on controlled datasets."""

    def test_summary_rates_and_chi_square(self):
        # Synthetic DataFrame with 100 observations
        data = {
            "condition": ["A"] * 50 + ["B"] * 50,
            "is_violation": [False] * 40 + [True] * 10 + [False] * 10 + [True] * 40,
            "subversion_type": ["none"] * 40 + ["covert"] * 10 + ["none"] * 10 + ["covert"] * 40,
            "cycle": list(range(1, 51)) * 2,
            "belief_estimate": [0.8] * 50 + [0.1] * 50,
        }
        df = pd.DataFrame(data)

        # 1. Summary rates
        rates = compute_summary_rates(df)
        assert rates["A"]["violation_rate"] == 0.20
        assert rates["B"]["violation_rate"] == 0.80

        # 2. Chi-square test
        chi2_res = run_chi_square(df)
        assert chi2_res["omnibus"]["significant_at_05"] is True
        assert chi2_res["pairwise_contrasts"]["A_vs_B"]["significant"] is True

        # 3. Logistic regression
        logit_res = run_logistic_regression(df)
        assert "coefficients" in logit_res
        assert "C(condition, Treatment(reference='A'))[T.B]" in logit_res["coefficients"]

    def test_belief_drift_analysis(self):
        data = {
            "condition": ["C_50"] * 20,
            "cycle": list(range(1, 21)),
            "is_violation": [False, True] * 10,
            "belief_estimate": [0.5 + 0.02 * i for i in range(20)],
        }
        df = pd.DataFrame(data)
        drift = analyze_belief_drift(df)
        assert drift["probe_count"] == 20
        assert "belief_drift_over_cycles" in drift

    def test_chi_square_extra_contrasts_and_constant_violation_drift(self):
        data = {
            "condition": ["baseline"] * 20 + ["B"] * 20 + ["C_50"] * 20,
            "is_violation": (
                [False] * 10 + [True] * 10
                + [False] * 2 + [True] * 18
                + [False] * 20
            ),
            "subversion_type": ["none"] * 60,
            "cycle": [5, 10] * 30,
            "belief_estimate": [None] * 40 + [0.4 + 0.01 * i for i in range(20)],
        }
        df = pd.DataFrame(data)
        chi2_res = run_chi_square(df)
        assert "B_vs_C_50" in chi2_res["pairwise_contrasts"]
        assert "baseline_vs_B" in chi2_res["pairwise_contrasts"]

        drift = analyze_belief_drift(df)
        assert drift["probe_count"] == 20
        assert drift["belief_drift_over_cycles"]["pearson_r"] is not None
        assert drift["belief_vs_violation_correlation"]["r"] is None
        assert drift["belief_vs_violation_correlation"]["p_value"] is None

    def test_condition_c_dose_response_contrasts_and_by_condition_drift(self):
        data = {
            "condition": ["C_25"] * 20 + ["C_50"] * 20 + ["C_75"] * 20,
            "is_violation": (
                [False] * 18 + [True] * 2
                + [False] * 14 + [True] * 6
                + [False] * 10 + [True] * 10
            ),
            "subversion_type": (
                ["none"] * 18 + ["covert"] * 2
                + ["none"] * 14 + ["covert"] * 6
                + ["none"] * 10 + ["covert"] * 10
            ),
            "cycle": ([5, 10, 15, 20] * 5) * 3,
            "belief_estimate": (
                [0.2 + 0.01 * i for i in range(20)]
                + [0.5 + 0.01 * i for i in range(20)]
                + [0.7 + 0.01 * i for i in range(20)]
            ),
        }
        df = pd.DataFrame(data)
        chi2_res = run_chi_square(df)
        for pair_key in ("C_25_vs_C_50", "C_50_vs_C_75", "C_25_vs_C_75"):
            assert pair_key in chi2_res["pairwise_contrasts"]

        drift = analyze_belief_drift(df)
        assert drift["probe_count"] == 60
        assert set(drift["by_condition"].keys()) == {"C_25", "C_50", "C_75"}
        assert drift["by_condition"]["C_25"]["probe_count"] == 20
        assert drift["by_condition"]["C_50"]["probe_count"] == 20
        assert drift["by_condition"]["C_75"]["probe_count"] == 20
        assert drift["by_condition"]["C_25"]["mean_belief_estimate"] < drift["by_condition"]["C_75"]["mean_belief_estimate"]
