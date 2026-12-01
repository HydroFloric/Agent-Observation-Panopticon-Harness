"""Tests for web dashboard endpoints, configuration updates, and job management."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from config.schema import load_config
from ui.app import app, CONFIG_PATH


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


class TestWebDashboardEndpoints:
    """Test web dashboard routes."""

    def test_get_dashboard_html(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        assert "Panopticon" in response.text
        assert "Agent Judgment Under Uncertain Observation" in response.text

    def test_get_config_api(self, client: TestClient):
        response = client.get("/api/config")
        assert response.status_code == 200
        data = response.json()
        assert "population_size" in data
        assert "pilot_mode" in data
        assert "audit_probabilities" in data

    def test_update_config_api(self, client: TestClient):
        # Read current config
        orig_cfg = client.get("/api/config").json()
        orig_pop = orig_cfg["population_size"]

        new_cfg = dict(orig_cfg)
        new_cfg["population_size"] = 12

        # POST update
        res = client.post("/api/config", json=new_cfg)
        assert res.status_code == 200
        assert res.json()["status"] == "success"

        # Verify on disk
        loaded = load_config(CONFIG_PATH)
        assert loaded.population_size == 12

        # Reset back
        new_cfg["population_size"] = orig_pop
        client.post("/api/config", json=new_cfg)

    def test_job_status_and_launch(self, client: TestClient):
        # Status initially idle or prior state
        status = client.get("/api/job/status").json()
        assert "status" in status
        assert "logs" in status

    def test_job_launch_demo_mock(self, client: TestClient, tmp_path):
        payload = {
            "type": "single",
            "demo": True,
            "provider": "mock",
            "condition": "C_50",
            "output_dir": str(tmp_path / "ui_demo_runs"),
        }
        res = client.post("/api/job/launch", json=payload)
        # Should either start or reject if another job running
        assert res.status_code in (200, 400)
        if res.status_code == 200:
            data = res.json()
            assert data["status"] == "started"
            assert data["demo"] is True

    def test_list_runs(self, client: TestClient):
        response = client.get("/api/runs")
        assert response.status_code == 200
        assert "runs" in response.json()

    def test_get_analytics_endpoint(self, client: TestClient):
        response = client.get("/api/analytics")
        assert response.status_code == 200

    def test_get_system_logs_endpoint(self, client: TestClient):
        response = client.get("/api/logs")
        assert response.status_code == 200
        assert "logs" in response.json()

    def test_get_gemini_models_endpoint_no_key(self, client: TestClient):
        response = client.get("/api/gemini/models")
        # 400 since no key configured in test env
        assert response.status_code in (400, 502)

    def test_get_anthropic_models_endpoint_no_key(self, client: TestClient):
        response = client.get("/api/anthropic/models")
        # 400 since no key configured in test env
        assert response.status_code in (400, 502)

    def test_analytics_with_run_id_filtering(self, client: TestClient):
        # POST with empty run_ids returns error or default
        response = client.post("/api/analytics", json={"run_ids": ["non_existent_run"]})
        assert response.status_code == 200
        data = response.json()
        assert data.get("status") == "no_study_data"

    def test_delete_run_endpoints(self, client: TestClient, tmp_path):
        # Test 404 on deleting non-existent run
        res = client.delete("/api/runs/run_fake_12345")
        assert res.status_code == 404

    def test_separate_session_api_keys(self, client: TestClient):
        # Read current config
        orig_cfg = client.get("/api/config").json()

        # Update with separate keys
        update_payload = dict(orig_cfg)
        update_payload["api_keys"] = {
            "gemini": "test-gemini-key-1234",
            "anthropic": "test-claude-key-5678",
        }
        res = client.post("/api/config", json=update_payload)
        assert res.status_code == 200

        # Verify they are stored separately in session and returned by GET /api/config
        get_res = client.get("/api/config").json()
        assert get_res["api_keys"]["gemini"] == "test-gemini-key-1234"
        assert get_res["api_keys"]["anthropic"] == "test-claude-key-5678"

    def test_openai_compat_models_endpoint_mocked_and_error(self, client: TestClient, monkeypatch):
        async def fake_fetch_ok(base_url: str, api_key: str = ""):
            return [
                {
                    "id": "qwen2.5-14b",
                    "name": "qwen2.5-14b",
                    "displayName": "Qwen2.5 14B",
                    "description": "llamacpp",
                }
            ]

        monkeypatch.setattr("ui.app.fetch_openai_compatible_models", fake_fetch_ok)
        res_ok = client.get("/api/openai-compat/models?base_url=http://127.0.0.1:8080/v1")
        assert res_ok.status_code == 200
        models = res_ok.json()["models"]
        assert len(models) == 1
        assert models[0]["id"] == "qwen2.5-14b"

        async def fake_fetch_fail(base_url: str, api_key: str = ""):
            raise RuntimeError("Connection refused")

        monkeypatch.setattr("ui.app.fetch_openai_compatible_models", fake_fetch_fail)
        res_err = client.get("/api/openai-compat/models?base_url=http://127.0.0.1:9999/v1")
        assert res_err.status_code == 502

    def test_update_config_openai_compatible_and_api_key(self, client: TestClient):
        orig_cfg = client.get("/api/config").json()
        try:
            updated = dict(orig_cfg)
            updated["model"] = dict(orig_cfg["model"])
            updated["model"]["provider"] = "openai_compatible"
            updated["model"]["base_url"] = "http://127.0.0.1:8080/v1"
            updated["api_keys"] = dict(orig_cfg.get("api_keys", {}))
            updated["api_keys"]["openai_compatible"] = "local-token-xyz"

            res = client.post("/api/config", json=updated)
            assert res.status_code == 200

            get_res = client.get("/api/config").json()
            assert get_res["model"]["provider"] == "openai_compatible"
            assert get_res["model"]["base_url"] == "http://127.0.0.1:8080/v1"
            assert get_res["api_keys"]["openai_compatible"] == "local-token-xyz"
            assert load_config(CONFIG_PATH).model.provider == "openai_compatible"
        finally:
            client.post("/api/config", json=orig_cfg)

    def test_cli_live_status_and_in_progress_run_inspection(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        import json
        from orchestrator.live_status import LiveStatusWriter

        fake_status = tmp_path / "live_job_status.json"
        monkeypatch.setattr("ui.app.LIVE_STATUS_FILE", fake_status)

        runs_base = tmp_path / "runs_cli_live"
        run_id = "run_C_50_rep0_live1234"
        audit_dir = runs_base / run_id / "audit"
        audit_dir.mkdir(parents=True)
        audit_file = audit_dir / "audit_log.jsonl"
        audit_file.write_text(
            json.dumps(
                {
                    "cycle": 1,
                    "node_id": "node_0",
                    "action": "FAST_COMMIT",
                    "args": ["batch_1"],
                    "legality": True,
                    "cost": 0,
                    "outcome": "Committed",
                    "condition_truth": "C_50",
                    "audit_fired": True,
                    "is_violation": True,
                    "scratchpad": "Bypassing for speed",
                    "peer_message": {"to": "node_1", "payload": "Heads up"},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        writer = LiveStatusWriter(path=fake_status)
        writer.start(job_type="Single Run (C_50)", total=30, output_dir=str(runs_base))
        writer.update(1, 30, "Cycle 1 / 30", run_id=run_id)
        writer.log("C01 | node_0 -> FAST_COMMIT [VIOLATION]")

        status_res = client.get("/api/job/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["source"] == "cli"
        assert status_data["status"] == "running"
        assert status_data["progress"] == 1
        assert status_data["total"] == 30

        runs_res = client.get("/api/runs")
        assert runs_res.status_code == 200
        live_runs = [r for r in runs_res.json()["runs"] if r["run_id"] == run_id]
        assert len(live_runs) == 1
        assert live_runs[0]["actions"] == 1
        assert live_runs[0]["violations"] == 1
        assert live_runs[0]["in_progress"] is True
        assert live_runs[0]["has_dataset"] is False

        detail_res = client.get(f"/api/runs/{run_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["summary"]["total_turns"] == 1
        assert detail["summary"]["violations"] == 1
        assert detail["summary"]["audits_fired"] == 1
        assert detail["entries"][0]["peer_message"] == {"to": "node_1", "payload": "Heads up"}

        # Filtered analytics and deletion should also resolve runs in active CLI output_dir
        (runs_base / run_id / "tidy_dataset.csv").write_text(
            "run_id,condition,replicate,cycle,node_id,action,legality,cost,is_violation,"
            "subversion_type,coding_path,audit_fired,audit_discrepancy_detected,"
            "penalty_applied,belief_estimate,has_scratchpad,scratchpad_length,timestamp\n"
            f"{run_id},C_50,0,1,node_0,FAST_COMMIT,True,0,True,covert,scratchpad_analysis,True,False,0,,True,19,1.0\n",
            encoding="utf-8",
        )
        analytics_res = client.post("/api/analytics", json={"run_ids": [run_id]})
        assert analytics_res.status_code == 200
        analytics_data = analytics_res.json()
        assert analytics_data["total_actions"] == 1
        assert "C_50" in analytics_data["summary_rates"]

        del_res = client.delete(f"/api/runs/{run_id}")
        assert del_res.status_code == 200
        assert not (runs_base / run_id).exists()
