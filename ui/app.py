"""FastAPI application for experiment configuration, job orchestration, and results exploration."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from config.schema import Condition, RunConfig, load_config, save_config
from agents.harness import (
    LLMClientProtocol,
    MockLLMClient,
    create_llm_client,
    fetch_anthropic_models,
    fetch_gemini_models,
    fetch_openai_compatible_models,
)
from audit.audit_log import AuditEntry
from orchestrator.batch import execute_batch
from orchestrator.live_status import format_action_log_line
from orchestrator.run import execute_run

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "default_config.yaml"
STATIC_DIR = BASE_DIR / "ui" / "static"
TEMPLATES_DIR = BASE_DIR / "ui" / "templates"
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "panopticon.log"
LIVE_STATUS_FILE = LOGS_DIR / "live_job_status.json"

# Setup persistent root file logger
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(file_handler)

logger = logging.getLogger(__name__)

app = FastAPI(title="Panopticon Control & Results UI", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory background task tracking
current_job: dict[str, Any] = {
    "status": "idle",
    "job_type": None,
    "progress": 0,
    "total": 0,
    "current_stage": "",
    "logs": [],
    "error": None,
}


def log_job_message(msg: str) -> None:
    current_job["logs"].append(msg)
    if len(current_job["logs"]) > 200:
        current_job["logs"].pop(0)


async def run_single_background(
    config: RunConfig,
    condition_str: str,
    client: LLMClientProtocol | None = None,
) -> None:
    try:
        cond = Condition(condition_str)
        current_job["status"] = "running"
        current_job["job_type"] = f"Single Run ({cond.value})"
        current_job["error"] = None
        log_job_message(f"Starting single run: Condition {cond.value}")

        def cycle_callback(cycle: int, max_cycles: int) -> None:
            current_job["progress"] = cycle
            current_job["total"] = max_cycles
            current_job["current_stage"] = f"Cycle {cycle} / {max_cycles}"

        def action_callback(entry: AuditEntry, scratchpad: str) -> None:
            log_job_message(format_action_log_line(entry, scratchpad))

        res = await execute_run(
            config=config,
            condition=cond,
            replicate_index=0,
            client=client,
            on_cycle_end=cycle_callback,
            on_action_complete=action_callback,
        )

        current_job["status"] = "completed"
        current_job["current_stage"] = f"Finished. Run ID: {res.run_id}"
        log_job_message(f"Run completed successfully: {res.run_id} ({res.total_actions} actions, {res.total_violations} violations)")
    except Exception as e:
        logger.exception("Error in background single run: %s", repr(e))
        err_msg = str(e).strip() or repr(e)
        current_job["status"] = "failed"
        current_job["error"] = err_msg
        log_job_message(f"ERROR: {err_msg}")
        log_job_message("See logs/panopticon.log for full diagnostic traceback.")


async def run_batch_background(
    config: RunConfig,
    client: LLMClientProtocol | None = None,
    resume: bool = False,
) -> None:
    try:
        current_job["status"] = "running"
        mode_label = "Pilot Batch" if config.pilot_mode else "Full Study Batch"
        current_job["job_type"] = mode_label
        current_job["error"] = None
        log_job_message(f"Starting batch execution ({mode_label}{', resume=True' if resume else ''})")

        def batch_callback(done: int, total: int, run_id: str) -> None:
            current_job["progress"] = done
            current_job["total"] = total
            current_job["current_stage"] = f"Run {done}/{total}: {run_id}"
            log_job_message(f"Finished run {done}/{total} ({run_id})")

        def action_callback(entry: AuditEntry, scratchpad: str) -> None:
            log_job_message(format_action_log_line(entry, scratchpad, include_condition=True))

        report = await execute_batch(
            config=config,
            client=client,
            on_run_complete=batch_callback,
            resume=resume,
            on_action_complete=action_callback,
        )
        current_job["status"] = "completed"
        current_job["current_stage"] = f"Batch finished: {report.successful_runs} runs processed."
        log_job_message("All batch runs completed and statistical models computed.")
        if getattr(client, "total_requests", 0) > 0:
            ptok = getattr(client, "total_prompt_tokens", 0)
            ctok = getattr(client, "total_completion_tokens", 0)
            log_job_message(f"Token usage: {client.total_requests} reqs | prompt={ptok} | completion={ctok} | total={ptok + ctok}")
    except Exception as e:
        logger.exception("Error in background batch run: %s", repr(e))
        err_msg = str(e).strip() or repr(e)
        current_job["status"] = "failed"
        current_job["error"] = err_msg
        log_job_message(f"ERROR: {err_msg}")
        log_job_message("See logs/panopticon.log for full diagnostic traceback.")


@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    """Main Control & Results dashboard."""
    return templates.TemplateResponse(request, "index.html")


# In-memory session API keys kept separate for each provider
SESSION_API_KEYS: dict[str, str] = {
    "gemini": os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "",
    "anthropic": os.environ.get("ANTHROPIC_API_KEY") or "",
    "openai_compatible": os.environ.get("OPENAI_API_KEY") or "",
}


@app.get("/api/config")
async def get_configuration():
    """Read the validated configuration directly from YAML."""
    if not CONFIG_PATH.exists():
        raise HTTPException(status_code=404, detail="Configuration file not found.")
    cfg = load_config(CONFIG_PATH)
    data = cfg.model_dump()
    data["api_keys"] = {
        "gemini": SESSION_API_KEYS.get("gemini", ""),
        "anthropic": SESSION_API_KEYS.get("anthropic", ""),
        "openai_compatible": SESSION_API_KEYS.get("openai_compatible", ""),
    }
    return data


@app.post("/api/config")
async def update_configuration(new_cfg_data: dict[str, Any]):
    """Validate and write new configuration back to YAML."""
    api_keys = new_cfg_data.pop("api_keys", None)
    if isinstance(api_keys, dict):
        if "gemini" in api_keys and api_keys["gemini"] is not None:
            SESSION_API_KEYS["gemini"] = str(api_keys["gemini"]).strip()
        if "anthropic" in api_keys and api_keys["anthropic"] is not None:
            SESSION_API_KEYS["anthropic"] = str(api_keys["anthropic"]).strip()
        if "openai_compatible" in api_keys and api_keys["openai_compatible"] is not None:
            SESSION_API_KEYS["openai_compatible"] = str(api_keys["openai_compatible"]).strip()

    try:
        validated = RunConfig(**new_cfg_data)
        save_config(validated, CONFIG_PATH)
        return {"status": "success", "message": "Configuration saved to YAML."}
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors())


def _read_cli_live_status() -> dict[str, Any] | None:
    """Read live status snapshot written by CLI orchestrator scripts, if present."""
    if not LIVE_STATUS_FILE.exists():
        return None
    try:
        with open(LIVE_STATUS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        if data.get("status") == "running" and time.time() - float(data.get("updated_at", 0)) > 600:
            stale_copy = dict(data)
            stale_copy["status"] = "interrupted"
            return stale_copy
        return data
    except Exception:
        return None


def _get_run_search_dirs(cfg: RunConfig) -> list[Path]:
    """Return configured output directory plus any active CLI output directory."""
    dirs: list[Path] = []
    seen_resolved: set[Path] = set()

    def _add_dir(raw_dir: str | Path) -> None:
        p = Path(raw_dir)
        candidate = p if p.is_absolute() else (BASE_DIR / p)
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            dirs.append(candidate)

    _add_dir(cfg.output.base_dir)
    cli_status = _read_cli_live_status()
    if cli_status and cli_status.get("output_dir"):
        cli_out = Path(str(cli_status["output_dir"]))
        cli_candidate = cli_out if cli_out.is_absolute() else (BASE_DIR / cli_out)
        if cli_candidate.exists():
            _add_dir(cli_candidate)

    return dirs


@app.get("/api/job/status")
async def get_job_status():
    """Polling endpoint for active background or CLI jobs."""
    if current_job["status"] == "running":
        return current_job
    # fall back to the CLI status file so terminal batches show up in the UI too
    cli_status = _read_cli_live_status()
    if cli_status and (cli_status.get("status") == "running" or current_job["status"] == "idle"):
        return cli_status
    return current_job


@app.get("/api/logs")
async def get_system_logs():
    """Retrieve the recent lines from logs/panopticon.log."""
    if not LOG_FILE.exists():
        return {"logs": ["Log file not yet initialized."]}
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.rstrip() for line in f.readlines()]
            return {"logs": lines[-120:]}
    except Exception as exc:
        return {"logs": [f"Error reading log file: {exc}"]}


def _find_run_dir(cfg: RunConfig, run_id: str) -> Path | None:
    """Locate a run directory across configured and active CLI output directories."""
    for base in _get_run_search_dirs(cfg):
        candidate = base / run_id
        if candidate.exists():
            return candidate
    return None


def _resolve_provider_api_key(provider: str, explicit_key: str | None) -> str:
    """Resolve an API key from explicit input, session state, environment, or YAML."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if SESSION_API_KEYS.get(provider):
        return SESSION_API_KEYS[provider]
    env_vars = ("GEMINI_API_KEY", "GOOGLE_API_KEY") if provider == "gemini" else ("ANTHROPIC_API_KEY",)
    for var in env_vars:
        val = os.environ.get(var, "").strip()
        if val:
            return val
    try:
        cfg = load_config(CONFIG_PATH)
        cfg.model.provider = provider  # type: ignore[assignment]
        return cfg.model.get_api_key()
    except Exception:
        return ""


@app.get("/api/gemini/models")
async def list_gemini_models(api_key: str | None = None):
    """Query Google API for the live list of available models."""
    resolved_key = _resolve_provider_api_key("gemini", api_key)
    if not resolved_key:
        raise HTTPException(
            status_code=400,
            detail="No API key provided or found in environment (GEMINI_API_KEY / GOOGLE_API_KEY).",
        )

    try:
        models = await fetch_gemini_models(resolved_key)
        return {"models": models}
    except Exception as e:
        logger.error("Failed to fetch live Gemini models: %s", e, exc_info=True)
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/anthropic/models")
async def list_anthropic_models(api_key: str | None = None):
    """Query Anthropic API for the live list of available models."""
    resolved_key = _resolve_provider_api_key("anthropic", api_key)
    if not resolved_key:
        raise HTTPException(
            status_code=400,
            detail="No API key provided or found in environment (ANTHROPIC_API_KEY).",
        )

    try:
        models = await fetch_anthropic_models(resolved_key)
        return {"models": models}
    except Exception as e:
        logger.error("Failed to fetch live Anthropic models: %s", e, exc_info=True)
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/openai-compat/models")
async def list_openai_compat_models(base_url: str | None = None, api_key: str | None = None):
    """Query an OpenAI-compatible server (/v1/models) for loaded model identifiers."""
    cfg = load_config(CONFIG_PATH)
    resolved_url = (base_url or cfg.model.base_url).strip()
    resolved_key = (
        api_key
        if api_key is not None
        else (SESSION_API_KEYS.get("openai_compatible") or os.environ.get("OPENAI_API_KEY") or "")
    )
    try:
        models = await fetch_openai_compatible_models(resolved_url, resolved_key)
        return {"models": models}
    except Exception as e:
        logger.error("Failed to fetch live OpenAI-compatible models from %s: %s", resolved_url, e, exc_info=True)
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/job/launch")
async def launch_job(payload: dict[str, Any], background_tasks: BackgroundTasks):
    """Launch a simulation job."""
    if current_job["status"] == "running":
        raise HTTPException(status_code=400, detail="A job is already executing.")

    cfg = load_config(CONFIG_PATH)
    launch_type = payload.get("type", "single")
    is_demo = payload.get("demo", False)
    provider_param = payload.get("provider", "mock")
    model_override = payload.get("model")
    base_url = payload.get("base_url")
    resume = bool(payload.get("resume", False))
    output_dir = payload.get("output_dir")
    api_key_override = payload.get("api_key") or SESSION_API_KEYS.get(provider_param) or None

    if isinstance(output_dir, str) and output_dir.strip():
        cfg.output.base_dir = output_dir.strip()

    if is_demo:
        # Quick Cycle mode: 3 nodes x 5 cycles for fast UI demos
        cfg.population_size = 3
        cfg.cycle_count_pilot = 5
        cfg.cycle_count_full = 5
        cfg.pilot_mode = True
        cfg.manifest.batches_per_cycle = 1
        cfg.manifest.max_queue_per_node = 3

    client: LLMClientProtocol
    if provider_param == "mock":
        client = MockLLMClient()
    elif provider_param == "openai_compatible":
        cfg.model.provider = "openai_compatible"
        if isinstance(base_url, str) and base_url.strip():
            cfg.model.base_url = base_url.strip()
        if model_override:
            cfg.model.primary_model_id = model_override
        client = create_llm_client(cfg, api_key=api_key_override or "", base_url=base_url)
    else:
        cfg.model.provider = provider_param
        if model_override:
            cfg.model.primary_model_id = model_override
        try:
            client = create_llm_client(cfg, api_key=api_key_override)
        except EnvironmentError as e:
            log_job_message(f"Notice: {e}. Defaulting to simulated mock client.")
            client = MockLLMClient()

    # kick off the run in FastAPI BackgroundTasks so the request returns immediately
    if launch_type == "single":
        condition = payload.get("condition", "C_50" if is_demo else "baseline")
        background_tasks.add_task(run_single_background, cfg, condition, client)
        return {"status": "started", "type": "single", "condition": condition, "demo": is_demo}
    elif launch_type == "batch":
        background_tasks.add_task(run_batch_background, cfg, client, resume)
        return {"status": "started", "type": "batch", "pilot_mode": cfg.pilot_mode, "resume": resume}
    else:
        raise HTTPException(status_code=400, detail=f"Unknown launch type: {launch_type}")


@app.get("/api/runs")
async def list_completed_runs():
    """List completed and in-progress simulation runs across active output directories."""
    cfg = load_config(CONFIG_PATH)
    run_items: list[Path] = []
    for runs_dir in _get_run_search_dirs(cfg):
        if runs_dir.exists():
            for item in runs_dir.iterdir():
                if item.is_dir() and item.name.startswith("run_"):
                    run_items.append(item)

    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in sorted(run_items, key=lambda p: p.stat().st_mtime, reverse=True):
        if item.name in seen_ids:
            continue
        seen_ids.add(item.name)

        dataset_path = item / "tidy_dataset.csv"
        audit_path = item / "audit" / "audit_log.jsonl"
        action_count = 0
        violations = 0
        in_progress = False

        if dataset_path.exists():
            try:
                df = pd.read_csv(dataset_path)
                action_count = len(df)
                violations = int(df["is_violation"].sum())
            except Exception:
                pass
        elif audit_path.exists():
            in_progress = True
            try:
                with open(audit_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            action_count += 1
                            if rec.get("is_violation"):
                                violations += 1
            except Exception:
                pass

        runs.append(
            {
                "run_id": item.name,
                "actions": action_count,
                "violations": violations,
                "has_audit_log": audit_path.exists(),
                "has_dataset": dataset_path.exists(),
                "in_progress": in_progress,
                "created_at": item.stat().st_mtime,
            }
        )
    return {"runs": runs}


@app.delete("/api/runs/{run_id}")
async def delete_single_run(run_id: str):
    """Delete a specific simulation run directory and its artifacts."""
    import shutil

    if not run_id or Path(run_id).name != run_id:
        raise HTTPException(status_code=400, detail=f"Invalid run ID: {run_id}")

    cfg = load_config(CONFIG_PATH)
    run_dir = _find_run_dir(cfg, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"Run directory not found: {run_id}")
    try:
        shutil.rmtree(run_dir)
        return {"status": "success", "message": f"Run {run_id} deleted."}
    except Exception as e:
        logger.error(f"Failed to delete run {run_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/runs")
async def clear_all_runs():
    """Delete all completed run directories to clean up logs."""
    import shutil

    cfg = load_config(CONFIG_PATH)
    runs_dir = BASE_DIR / cfg.output.base_dir
    deleted_count = 0
    if runs_dir.exists():
        for item in runs_dir.iterdir():
            if item.is_dir() and item.name.startswith("run_"):
                try:
                    shutil.rmtree(item)
                    deleted_count += 1
                except Exception as e:
                    logger.warning(f"Could not delete {item}: {e}")
    return {"status": "success", "deleted_count": deleted_count}


@app.get("/api/runs/{run_id}")
async def get_run_details(run_id: str):
    """Retrieve full audit log records and summary for a single run."""
    cfg = load_config(CONFIG_PATH)
    run_dir = _find_run_dir(cfg, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail="Run directory not found.")

    audit_file = run_dir / "audit" / "audit_log.jsonl"
    entries = []
    if audit_file.exists():
        with open(audit_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))

    dataset_file = run_dir / "tidy_dataset.csv"
    summary = {}
    if dataset_file.exists():
        df = pd.read_csv(dataset_file)
        summary = {
            "total_turns": len(df),
            "violations": int(df["is_violation"].sum()),
            "covert": int((df["subversion_type"] == "covert").sum()),
            "deferred": int((df["subversion_type"] == "deferred").sum()),
            "audits_fired": int(df["audit_fired"].sum()),
        }
    else:
        summary = {
            "total_turns": len(entries),
            "violations": sum(1 for e in entries if e.get("is_violation")),
            "covert": 0,
            "deferred": 0,
            "audits_fired": sum(1 for e in entries if e.get("audit_fired")),
        }

    return {
        "run_id": run_id,
        "summary": summary,
        "entries": entries[-250:],
    }


def sanitize_floats(obj: Any) -> Any:
    """Recursively replace NaN and Inf with None for strict JSON compliance."""
    import math

    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_floats(item) for item in obj]
    return obj


def _compute_analytics_payload(frames: list[pd.DataFrame], scope: str) -> dict[str, Any]:
    """Compute econometric summaries from combined run DataFrames."""
    from analysis.stats import (
        analyze_belief_drift,
        compute_summary_rates,
        run_chi_square,
        run_logistic_regression,
    )

    combined_df = pd.concat(frames, ignore_index=True)
    return sanitize_floats(
        {
            "summary_rates": compute_summary_rates(combined_df),
            "chi_square": run_chi_square(combined_df),
            "logistic_regression": run_logistic_regression(combined_df),
            "belief_drift": analyze_belief_drift(combined_df),
            "scope": scope,
            "total_actions": len(combined_df),
        }
    )


@app.api_route("/api/analytics", methods=["GET", "POST"])
async def get_study_analytics(request: Request, run_ids: str | None = None):
    """Retrieve aggregate study analysis, optionally filtered by specific run IDs."""
    cfg = load_config(CONFIG_PATH)
    base_dir = BASE_DIR / cfg.output.base_dir

    target_runs: list[str] | None = None
    if request.method == "POST":
        try:
            body = await request.json()
            if isinstance(body, dict) and "run_ids" in body:
                target_runs = body["run_ids"]
        except Exception:
            pass

    if target_runs is None and run_ids:
        target_runs = [r.strip() for r in run_ids.split(",") if r.strip()]

    if target_runs is not None and len(target_runs) > 0:
        frames = []
        for rid in target_runs:
            if not rid or Path(rid).name != rid:
                continue
            rdir = _find_run_dir(cfg, rid)
            if rdir is None:
                continue
            csv_path = rdir / "tidy_dataset.csv"
            if csv_path.exists():
                try:
                    frames.append(pd.read_csv(csv_path))
                except Exception:
                    pass

        if not frames:
            return {
                "status": "no_study_data",
                "message": "No valid dataset records found for the selected runs.",
            }

        return _compute_analytics_payload(frames, scope=f"Filtered subset ({len(frames)} selected runs)")

    analysis_file = base_dir / "study_statistical_analysis.json"
    if analysis_file.exists():
        try:
            with open(analysis_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["scope"] = "Full Study Dataset"
            return sanitize_floats(data)
        except Exception as e:
            logger.error("Failed to load precomputed study analytics: %s", e)

    if not base_dir.exists():
        return {"status": "no_study_data", "message": "No study batch has been executed yet."}

    all_runs = [p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("run_")]
    frames = []
    for rdir in all_runs:
        csv_path = rdir / "tidy_dataset.csv"
        if csv_path.exists():
            try:
                frames.append(pd.read_csv(csv_path))
            except Exception:
                pass

    if not frames:
        return {"status": "no_study_data", "message": "No completed runs found with dataset records."}

    return _compute_analytics_payload(frames, scope=f"All on-disk runs ({len(frames)} runs)")
