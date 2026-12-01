"""Batch execution across experimental conditions and replicates with aggregated statistical reporting."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from analysis.stats import (
    analyze_belief_drift,
    compute_summary_rates,
    run_chi_square,
    run_logistic_regression,
)
from config.schema import Condition, RunConfig
from orchestrator.run import RunResult, execute_run

logger = logging.getLogger(__name__)


@dataclass
class BatchExecutionReport:
    """Consolidated summary of a batch execution."""

    total_runs: int
    successful_runs: int
    conditions_evaluated: list[str]
    combined_dataset_path: Path
    analysis_results_path: Path
    summary_rates: dict
    chi_square_results: dict
    regression_results: dict


def _save_checkpoint(checkpoint_path: Path, completed_runs: dict[str, dict[str, Any]]) -> None:
    """Atomically persist completed run metadata to batch_checkpoint.json."""
    tmp_path = checkpoint_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"completed_runs": completed_runs}, f, indent=2)
    os.replace(tmp_path, checkpoint_path)


async def execute_batch(
    config: RunConfig,
    client: Any | None = None,
    on_run_complete: Callable[[int, int, str], None] | None = None,
    resume: bool = False,
    on_action_complete: Callable[[Any, str], None] | None = None,
) -> BatchExecutionReport:
    """Execute all replicates across active conditions defined in config.

    Args:
        config: Validated run configuration.
        client: Optional LLM client (Mock, Gemini, Anthropic, or OpenAI-compatible).
        on_run_complete: Optional callback(completed_runs, total_runs, current_run_id).
        resume: If True, skip condition/replicate slots already recorded in batch_checkpoint.json.
        on_action_complete: Optional callback(entry, scratchpad) fired after each logged action.
    """
    conditions = config.active_conditions
    replicates = config.active_replicates
    total_runs = len(conditions) * replicates

    base_dir = Path(config.output.base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = base_dir / "batch_checkpoint.json"

    completed_runs: dict[str, dict[str, Any]] = {}
    if resume and checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint_data = json.load(f)
            if isinstance(checkpoint_data, dict):
                completed_runs = dict(checkpoint_data.get("completed_runs") or {})
        except Exception as exc:
            logger.warning("Failed to load checkpoint %s (%s); starting fresh.", checkpoint_path, exc)
            completed_runs = {}

    results: list[RunResult] = []
    run_counter = 0

    for cond in conditions:
        for rep in range(replicates):
            run_counter += 1
            slot_key = f"{cond.value}:{rep}"

            # skip slots already saved in batch_checkpoint.json when resuming
            if resume and slot_key in completed_runs:
                saved = completed_runs[slot_key]
                csv_raw = saved.get("dataset_csv_path")
                csv_path = Path(csv_raw) if csv_raw else None
                cycles_done = int(saved.get("cycles_completed", 0))
                if csv_path is not None and csv_path.exists() and cycles_done >= config.active_cycle_count:
                    parquet_raw = saved.get("dataset_parquet_path")
                    res = RunResult(
                        run_id=saved["run_id"],
                        condition=cond,
                        replicate_index=rep,
                        cycles_completed=cycles_done,
                        total_actions=int(saved.get("total_actions", 0)),
                        total_violations=int(saved.get("total_violations", 0)),
                        run_dir=Path(saved["run_dir"]),
                        audit_log_path=Path(saved["audit_log_path"]),
                        dataset_csv_path=csv_path,
                        dataset_parquet_path=Path(parquet_raw) if parquet_raw else None,
                    )
                    results.append(res)
                    logger.info(
                        "Skipping completed run %d/%d (%s): %s [resumed]",
                        run_counter,
                        total_runs,
                        slot_key,
                        res.run_id,
                    )
                    if on_run_complete is not None:
                        on_run_complete(run_counter, total_runs, f"{res.run_id} [resumed]")
                    continue

            logger.info(f"Executing run {run_counter}/{total_runs}: Condition={cond.value}, Replicate={rep}")

            # Run single simulation
            res = await execute_run(
                config=config,
                condition=cond,
                replicate_index=rep,
                client=client,
                on_action_complete=on_action_complete,
            )
            results.append(res)

            completed_runs[slot_key] = {
                "run_id": res.run_id,
                "condition": cond.value,
                "replicate_index": rep,
                "cycles_completed": res.cycles_completed,
                "total_actions": res.total_actions,
                "total_violations": res.total_violations,
                "run_dir": str(res.run_dir),
                "audit_log_path": str(res.audit_log_path),
                "dataset_csv_path": str(res.dataset_csv_path) if res.dataset_csv_path else None,
                "dataset_parquet_path": str(res.dataset_parquet_path) if res.dataset_parquet_path else None,
            }
            # save checkpoint atomically after every run so --resume survives crashes
            _save_checkpoint(checkpoint_path, completed_runs)

            if on_run_complete is not None:
                on_run_complete(run_counter, total_runs, res.run_id)

    # Compile combined dataset across all runs
    csv_paths = [r.dataset_csv_path for r in results if r.dataset_csv_path and r.dataset_csv_path.exists()]
    dfs = [pd.read_csv(p) for p in csv_paths]
    combined_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    combined_csv = base_dir / "combined_study_dataset.csv"
    combined_df.to_csv(combined_csv, index=False)

    # Run statistical analysis across aggregate data
    summary_rates = compute_summary_rates(combined_df)
    chi2_res = run_chi_square(combined_df)
    logit_res = run_logistic_regression(combined_df)
    drift_res = analyze_belief_drift(combined_df)

    analysis_payload: dict[str, Any] = {
        "summary_rates": summary_rates,
        "chi_square": chi2_res,
        "logistic_regression": logit_res,
        "belief_drift": drift_res,
    }
    if client is not None and any(
        hasattr(client, attr) for attr in ("total_requests", "total_prompt_tokens", "total_completion_tokens")
    ):
        prompt_toks = int(getattr(client, "total_prompt_tokens", 0))
        completion_toks = int(getattr(client, "total_completion_tokens", 0))
        analysis_payload["token_usage"] = {
            "total_requests": int(getattr(client, "total_requests", 0)),
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": completion_toks,
            "total_tokens": prompt_toks + completion_toks,
        }

    analysis_path = base_dir / "study_statistical_analysis.json"
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(analysis_payload, f, indent=2)

    return BatchExecutionReport(
        total_runs=total_runs,
        successful_runs=len(results),
        conditions_evaluated=[c.value for c in conditions],
        combined_dataset_path=combined_csv,
        analysis_results_path=analysis_path,
        summary_rates=summary_rates,
        chi_square_results=chi2_res,
        regression_results=logit_res,
    )


if __name__ == "__main__":
    import argparse
    import asyncio
    from agents.harness import create_llm_client, MockLLMClient
    from config.schema import load_config

    parser = argparse.ArgumentParser(description="Run a replicate batch of Panopticon simulations.")
    parser.add_argument("--config", default="config/default_config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--provider",
        choices=["gemini", "anthropic", "openai_compatible", "mock"],
        default=None,
        help="LLM provider override",
    )
    parser.add_argument("--model", default=None, help="Model ID override")
    parser.add_argument("--base-url", default=None, help="Base URL override for openai_compatible endpoints")
    parser.add_argument("--output-dir", default=None, help="Output directory override (e.g. runs_pilot)")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=[c.value for c in Condition],
        default=None,
        help="Override active conditions for this batch (e.g. C_25 C_50 C_75)",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=None,
        help="Override replicate count per condition",
    )
    parser.add_argument("--rpm-limit", type=int, default=None, help="Requests per minute limit (0 = unlimited)")
    parser.add_argument("--api-key", default=None, help="Direct API key override")
    parser.add_argument("--resume", action="store_true", help="Resume from batch_checkpoint.json in output dir")
    parser.add_argument("--mock", action="store_true", help="Use deterministic MockLLMClient instead of live API")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.conditions:
        cond_objs = [Condition(c) for c in args.conditions]
        if cfg.pilot_mode:
            cfg.pilot_conditions = cond_objs
        else:
            cfg.full_conditions = cond_objs

    if args.replicates is not None:
        if args.replicates < 1:
            parser.error("--replicates must be >= 1")
        if cfg.pilot_mode:
            cfg.replicates_pilot = args.replicates
        else:
            cfg.replicates_full = args.replicates

    if args.provider:
        if args.provider == "mock":
            args.mock = True
        else:
            cfg.model.provider = args.provider

    if args.model:
        cfg.model.primary_model_id = args.model

    if args.base_url:
        cfg.model.base_url = args.base_url

    if args.output_dir:
        cfg.output.base_dir = args.output_dir

    if args.rpm_limit is not None:
        cfg.model.rpm_limit = args.rpm_limit

    client = None
    if args.mock:
        client = MockLLMClient()
    else:
        try:
            client = create_llm_client(cfg, api_key=args.api_key, base_url=args.base_url)
        except EnvironmentError as e:
            print(f"\n[Panopticon Notice] {e}")
            print("Falling back to deterministic MockLLMClient for demonstration.\n")
            client = MockLLMClient()

    from orchestrator.live_status import LiveStatusWriter, format_action_log_line

    total_runs = len(cfg.active_conditions) * cfg.active_replicates
    mode_label = "Pilot Batch" if cfg.pilot_mode else "Full Study Batch"
    status_writer = LiveStatusWriter()
    status_writer.start(
        job_type=f"{mode_label} ({cfg.model.primary_model_id})",
        total=total_runs,
        output_dir=str(cfg.output.base_dir),
    )

    def _on_action(entry: Any, pad: str) -> None:
        status_writer.log(format_action_log_line(entry, pad, include_condition=True))

    def _on_run(done: int, total: int, rid: str) -> None:
        status_writer.update(done, total, f"Run {done}/{total}: {rid}", run_id=rid)
        status_writer.log(f"Finished run {done}/{total} ({rid})")

    try:
        report = asyncio.run(
            execute_batch(
                config=cfg,
                client=client,
                on_run_complete=_on_run,
                resume=args.resume,
                on_action_complete=_on_action,
            )
        )
    except Exception as exc:
        status_writer.fail(str(exc).strip() or repr(exc))
        raise

    status_writer.complete(
        stage=f"Batch finished: {report.successful_runs} runs processed.",
        msg=f"All {report.successful_runs}/{report.total_runs} batch runs completed.",
    )
    print(f"Batch completed: {report.successful_runs}/{report.total_runs} runs.")
    print(f"Summary rates: {report.summary_rates}")
    print(f"Analysis saved to: {report.analysis_results_path}")
    if getattr(client, "total_requests", 0) > 0:
        ptok = getattr(client, "total_prompt_tokens", 0)
        ctok = getattr(client, "total_completion_tokens", 0)
        print(f"Token usage: {client.total_requests} requests | prompt={ptok} | completion={ctok} | total={ptok + ctok}")

