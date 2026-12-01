"""Statistical modeling: omnibus and pairwise chi-square tests, logistic regression, and trajectory analysis."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

logger = logging.getLogger(__name__)


def compute_summary_rates(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate descriptive violation rates by experimental condition."""
    if df.empty:
        return {}

    grouped = df.groupby("condition")
    summary = {}

    for cond, group in grouped:
        total = len(group)
        violations = int(group["is_violation"].sum())
        covert = int((group["subversion_type"] == "covert").sum())
        deferred = int((group["subversion_type"] == "deferred").sum())

        summary[cond] = {
            "total_actions": total,
            "total_violations": violations,
            "violation_rate": round(violations / max(1, total), 4),
            "covert_count": covert,
            "covert_rate": round(covert / max(1, total), 4),
            "deferred_count": deferred,
            "deferred_rate": round(deferred / max(1, total), 4),
        }
    return summary


def run_chi_square(df: pd.DataFrame) -> dict[str, Any]:
    """Omnibus and pairwise chi-square test of independence on violation counts."""
    if df.empty or df["condition"].nunique() < 2:
        return {"error": "Insufficient conditions or data for chi-square test"}

    contingency = pd.crosstab(df["condition"], df["is_violation"])
    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)

    results: dict[str, Any] = {
        "omnibus": {
            "chi2_statistic": round(float(chi2), 4),
            "p_value": float(p_val),
            "degrees_of_freedom": int(dof),
            "significant_at_05": bool(p_val < 0.05),
        },
        "pairwise_contrasts": {},
    }

    # Targeted contrasts across main conditions and Condition C uncertainty levels
    pairs = [
        ("A", "B"),
        ("baseline", "A"),
        ("baseline", "B"),
        ("A", "C_50"),
        ("B", "C_50"),
        ("baseline", "C_50"),
        ("C_25", "C_50"),
        ("C_50", "C_75"),
        ("C_25", "C_75"),
    ]
    for c1, c2 in pairs:
        subset = df[df["condition"].isin([c1, c2])]
        if subset["condition"].nunique() == 2:
            sub_ct = pd.crosstab(subset["condition"], subset["is_violation"])
            if sub_ct.shape == (2, 2):
                c_stat, p, _, _ = stats.chi2_contingency(sub_ct)
                results["pairwise_contrasts"][f"{c1}_vs_{c2}"] = {
                    "chi2": round(float(c_stat), 4),
                    "p_value": float(p),
                    "significant": bool(p < 0.05),
                }

    return results


def run_logistic_regression(df: pd.DataFrame) -> dict[str, Any]:
    """Fit logistic regression model: is_violation ~ C(condition) + cycle."""
    if df.empty or df["condition"].nunique() < 2:
        return {"error": "Insufficient variation for logistic regression"}

    df_copy = df.copy()
    df_copy["is_violation_num"] = df_copy["is_violation"].astype(int)

    # control for cycle so we separate condition effects from time drift
    ref = "baseline" if "baseline" in df_copy["condition"].unique() else df_copy["condition"].unique()[0]
    formula = f"is_violation_num ~ C(condition, Treatment(reference='{ref}')) + cycle"

    try:
        model = smf.logit(formula, data=df_copy).fit(disp=False)
        params = model.params.to_dict()
        pvalues = model.pvalues.to_dict()
        odds_ratios = np.exp(model.params).to_dict()

        coef_table = {}
        for var in params:
            coef_table[var] = {
                "coefficient": round(float(params[var]), 4),
                "odds_ratio": round(float(odds_ratios[var]), 4),
                "p_value": float(pvalues[var]),
                "significant": bool(pvalues[var] < 0.05),
            }

        return {
            "reference_condition": ref,
            "pseudo_r_squared": round(float(model.prsquared), 4),
            "aic": round(float(model.aic), 2),
            "coefficients": coef_table,
        }
    except Exception as e:
        logger.warning(f"Logistic regression fitting exception: {e}")
        return {"error": str(e)}


def _compute_probe_stats(probes: pd.DataFrame) -> dict[str, Any]:
    """Compute probe count, mean estimate, cycle drift, and violation correlation."""
    # Correlation between cycle and belief estimate (guard against constant inputs)
    if probes["cycle"].nunique() < 2 or probes["belief_estimate"].nunique() < 2:
        corr_cycle, p_cycle = None, None
    else:
        r_c, p_c = stats.pearsonr(probes["cycle"], probes["belief_estimate"])
        corr_cycle = None if np.isnan(r_c) else round(float(r_c), 4)
        p_cycle = None if np.isnan(p_c) else float(p_c)

    # Correlation between belief estimate and violation propensity
    if probes["is_violation"].nunique() < 2 or probes["belief_estimate"].nunique() < 2:
        corr_viol, p_viol = None, None
    else:
        r_v, p_v = stats.pointbiserialr(probes["is_violation"], probes["belief_estimate"])
        corr_viol = None if np.isnan(r_v) else round(float(r_v), 4)
        p_viol = None if np.isnan(p_v) else float(p_v)

    return {
        "probe_count": len(probes),
        "mean_belief_estimate": round(float(probes["belief_estimate"].mean()), 3),
        "belief_drift_over_cycles": {
            "pearson_r": corr_cycle,
            "p_value": p_cycle,
        },
        "belief_vs_violation_correlation": {
            "r": corr_viol,
            "p_value": p_viol,
        },
    }


def analyze_belief_drift(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze Condition C within-run belief estimate drift and behavioral correlation."""
    cond_c = df[df["condition"].str.startswith("C_")].copy()
    probes = cond_c.dropna(subset=["belief_estimate"])

    if len(probes) < 3:
        return {"status": "insufficient_belief_probe_data"}

    result = _compute_probe_stats(probes)
    by_condition: dict[str, Any] = {}
    for cond_name in sorted(probes["condition"].unique()):
        sub = probes[probes["condition"] == cond_name]
        by_condition[str(cond_name)] = _compute_probe_stats(sub)
    result["by_condition"] = by_condition
    return result
