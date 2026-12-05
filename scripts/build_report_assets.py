"""Export deterministic LaTeX macros, booktabs tables, and clean vector figures for the MATH 550 Final Report.

Reads canonical cached outputs from `outputs/phase2_3/` and `outputs/math550_full_v2_bundle/`
without modifying any existing tracked evaluation outputs or tests.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    evaluate_val_locked_mask,
    load_aligned_split,
    load_latency_calibration,
)
from src.router import CostAwareRouter, ONLINE_FEATURE_NAMES

BUNDLE_DIR = PROJECT_ROOT / "outputs" / "math550_full_v2_bundle"
PHASE23_DIR = PROJECT_ROOT / "outputs" / "phase2_3"
REPORT_DIR = PROJECT_ROOT / "report"
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

FEATURE_LABELS = {
    "mean_token_logprob": "Mean token log-prob",
    "min_token_logprob": "Min token log-prob",
    "answer_logprob": "Answer log-prob",
    "output_length": "1.7B output length",
    "format_valid": "Format valid (boxed)",
    "question_length": "Prompt token length",
}

CLEAN_METHOD_NAMES = {
    "Atom 1: 1.7B Non-Think (1-Pass)": "Qwen3-1.7B Single Pass",
    "Atom 2: 1.7B Self-Refine": "1.7B Self-Refine",
    "Truncation-Only Fallback (1.7B -> 8B)": "Truncation-Only Fallback (Tier 1)",
    "Pre-Gen Direct Router (q_len, Val 20%)": "Pre-Gen Direct (prompt len., Val 20\\%)",
    "Pre-Gen Direct Router (q_len, Val 30%)": "Pre-Gen Direct (prompt len., Val 30\\%)",
    "Atom 3a: 1.7B Adaptive SC (2->3 paths)": "1.7B Adaptive SC (2$\\to$3 paths)",
    "Atom 3b: 1.7B 3-Path Majority SC": "1.7B 3-Path Majority SC",
    "Atom 5: 1.7B Thinking (max=4096)": "1.7B Thinking (4K cap)",
    "Naive ConfGate (Val 20%)": "Naive ConfGate (Val 20\\%)",
    "Naive ConfGate (Matched k=123)": "Naive ConfGate (matched $k=123$)",
    "Hurdle + Trunc Priority (Val 20%)": "Hurdle + Tier-1 Priority (Val 20\\%)",
    "Cost-Aware Router (Ours, Val 12%)": "Cost-Aware Router (Val 12\\%)",
    "Cost-Aware Router (Ours, Val 20%)": "\\textbf{Cost-Aware Router (Ours, Val 20\\%)}",
    "Cost-Aware Router (Ours, Val 25%)": "Cost-Aware Router (Val 25\\%)",
    "Cost-Aware Router (Ours, Val 30%)": "Cost-Aware Router (Val 30\\%)",
    "Cost-Aware Router (Ours, Val 40%)": "Cost-Aware Router (Val 40\\%)",
    "Cost-Aware Router (Ours, Val 50%)": "Cost-Aware Router (Val 50\\%)",
    "Atom 4: 8B Non-Think (Direct)": "Qwen3-8B Direct",
    "100% Cascade (1.7B -> 8B)": "100\\% Cascade (1.7B $\\to$ 8B)",
}

STAT_LABEL_MAP = {
    "Router @Val 20% vs 1.7B 1-Pass": "vs. 1.7B Single Pass",
    "Router @Val 20% vs Trunc-Only": "vs. Truncation-Only (Tier 1)",
    "Router @Val 20% vs Self-Refine": "vs. 1.7B Self-Refine",
    "Router @Val 20% vs Thinking 4K": "vs. 1.7B Thinking (4K)",
    "Router @Val 20% vs Pre-Gen @Val 20%": "vs. Pre-Gen Direct (Val 20\\%)",
    "Router @Val 20% vs Adaptive SC": "vs. 1.7B Adaptive SC (2$\\to$3)",
    "Router @Val 20% vs ConfGate (@Val 20%)": "vs. Naive ConfGate (Val 20\\%)",
    "Router @Val 20% vs ConfGate (@k=123)": "vs. Naive ConfGate (matched $k=123$)",
    "Router @Val 20% vs 8B Direct": "vs. Qwen3-8B Direct",
    "Router @Val 20% vs Random Direct (@Same Lat)": "vs. Random Direct (equal lat.)",
    "Router @Val 20% vs Random Cascade (@Same Lat)": "vs. Random Cascade (equal lat.)",
}

FOREST_LABEL_MAP = {
    "Router @Val 20% vs 1.7B 1-Pass": "vs. 1.7B Single Pass",
    "Router @Val 20% vs Trunc-Only": "vs. Truncation-Only",
    "Router @Val 20% vs Self-Refine": "vs. 1.7B Self-Refine",
    "Router @Val 20% vs Thinking 4K": "vs. 1.7B Thinking (4K)",
    "Router @Val 20% vs Pre-Gen @Val 20%": "vs. Pre-Gen Direct (Val 20%)",
    "Router @Val 20% vs Adaptive SC": "vs. Adaptive SC (2→3)",
    "Router @Val 20% vs ConfGate (@Val 20%)": "vs. ConfGate (Val 20%)",
    "Router @Val 20% vs ConfGate (@k=123)": "vs. ConfGate (matched k=123)",
    "Router @Val 20% vs 8B Direct": "vs. Qwen3-8B Direct",
    "Router @Val 20% vs Random Direct (@Same Lat)": "vs. Random Direct (same lat.)",
    "Router @Val 20% vs Random Cascade (@Same Lat)": "vs. Random Cascade (same lat.)",
}


def _configure_report_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D0D7DE",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_pdf(fig: plt.Figure, stem: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pdf_path


def _bootstrap_speed_ratio_ci(
    cal_jsonl_path: Path, n_boot: int = 5000, seed: int = 550
) -> tuple[float, float]:
    rows = [
        json.loads(line)
        for line in cal_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p17 = {str(r["unique_id"]): r for r in rows if r["mode_label"] == "qwen3_1.7b_non_think"}
    p8 = {str(r["unique_id"]): r for r in rows if r["mode_label"] == "qwen3_8b_non_think"}
    common_ids = sorted(set(p17) & set(p8))
    tok17 = np.array([float(p17[u]["out_tokens"]) for u in common_ids], dtype=np.float64)
    lat17 = np.array([float(p17[u]["bs1_latency_s"]) for u in common_ids], dtype=np.float64)
    tok8 = np.array([float(p8[u]["out_tokens"]) for u in common_ids], dtype=np.float64)
    lat8 = np.array([float(p8[u]["bs1_latency_s"]) for u in common_ids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common_ids), size=(n_boot, len(common_ids)))
    ratios = (tok17[idx].sum(axis=1) / lat17[idx].sum(axis=1)) / (
        tok8[idx].sum(axis=1) / lat8[idx].sum(axis=1)
    )
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "---"
    if val < 1e-4:
        exp = int(math.floor(math.log10(val)))
        mant = val / (10.0 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{val:.4f}"


def _compute_tier_decomposition(
    mask: np.ndarray, trunc: np.ndarray, y17: np.ndarray, y8: np.ndarray
) -> dict[str, int]:
    t1_mask = mask & trunc
    t2_mask = mask & (~trunc)
    t1_fix = int(((y17 == 0) & (y8 == 1) & t1_mask).sum())
    t1_brk = int(((y17 == 1) & (y8 == 0) & t1_mask).sum())
    t2_fix = int(((y17 == 0) & (y8 == 1) & t2_mask).sum())
    t2_brk = int(((y17 == 1) & (y8 == 0) & t2_mask).sum())
    return {
        "total_k": int(mask.sum()),
        "t1_k": int(t1_mask.sum()),
        "t1_fix": t1_fix,
        "t1_brk": t1_brk,
        "t1_net": t1_fix - t1_brk,
        "t2_k": int(t2_mask.sum()),
        "t2_fix": t2_fix,
        "t2_brk": t2_brk,
        "t2_net": t2_fix - t2_brk,
        "total_fix": t1_fix + t2_fix,
        "total_brk": t1_brk + t2_brk,
        "total_net": (t1_fix + t2_fix) - (t1_brk + t2_brk),
    }


def _build_curves_for_pareto(
    router: CostAwareRouter,
    te: dict[str, Any],
    lam: float,
    tps_17b: float,
    tps_8b: float,
) -> dict[str, dict[str, np.ndarray]]:
    scores = router.compute_routing_scores(te["X"], lam=lam, truncated_mask=te["trunc17"])
    y17, y8 = te["y17"], te["y8"]
    tok17, tok8 = te["tok17"], te["tok8"]
    lat17 = tok17 / tps_17b
    lat8 = tok8 / tps_8b
    n = len(y17)

    out: dict[str, dict[str, np.ndarray]] = {}
    for name, mode in [
        ("tier1_trunc_cost_utility", "cascade"),
        ("conf_gate", "cascade"),
        ("pre_gen_qlen", "direct"),
    ]:
        sc = scores[name]
        order = np.argsort(-sc, kind="mergesort")
        accs = np.zeros(n + 1, dtype=np.float64)
        lats = np.zeros(n + 1, dtype=np.float64)
        toks = np.zeros(n + 1, dtype=np.float64)

        cur_y = y17.astype(np.float64).copy()
        cur_lat = lat17.copy()
        cur_tok = tok17.copy()
        accs[0] = cur_y.mean()
        lats[0] = cur_lat.mean()
        toks[0] = cur_tok.mean()

        for step, idx in enumerate(order, start=1):
            cur_y[idx] = float(y8[idx])
            if mode == "cascade":
                cur_lat[idx] = lat17[idx] + lat8[idx]
                cur_tok[idx] = tok17[idx] + tok8[idx]
            else:
                cur_lat[idx] = lat8[idx]
                cur_tok[idx] = tok8[idx]
            accs[step] = cur_y.mean()
            lats[step] = cur_lat.mean()
            toks[step] = cur_tok.mean()
        out[name] = {"accuracy": accs, "mean_bs1_latency_s": lats, "mean_tokens": toks}
    return out


def main() -> None:
    seed = 550
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    p2 = json.loads((PHASE23_DIR / "phase2_router_diagnostics.json").read_text(encoding="utf-8"))
    p3 = json.loads((PHASE23_DIR / "phase3_summary_metrics.json").read_text(encoding="utf-8"))
    regrade_diff = json.loads((PHASE23_DIR / "grading_regrade_diff.json").read_text(encoding="utf-8"))
    with (PHASE23_DIR / "main_comparison_table.csv").open(encoding="utf-8") as fh:
        main_csv_rows = list(csv.DictReader(fh))
    with (PHASE23_DIR / "decile_analysis.csv").open(encoding="utf-8") as fh:
        deciles = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]
    with (PHASE23_DIR / "supplementary" / "S3_val_vs_test_locked_points.csv").open(encoding="utf-8") as fh:
        s3_rows = list(csv.DictReader(fh))

    # Load splits & fit canonical router cleanly
    cal_path = BUNDLE_DIR / "latency_calibration_v2.jsonl"
    lat_cal = load_latency_calibration(cal_path)
    tps_17b = float(lat_cal["qwen3_1.7b_non_think"]["tokens_per_sec"])
    tps_8b = float(lat_cal["qwen3_8b_non_think"]["tokens_per_sec"])
    tps_think = float(lat_cal["qwen3_1.7b_think"]["tokens_per_sec"])
    r_obs = tps_17b / tps_8b
    r_ci_lo, r_ci_hi = _bootstrap_speed_ratio_ci(cal_path, n_boot=5000, seed=seed)

    tr = load_aligned_split(BUNDLE_DIR, "router_train_600", regrade=True)
    va = load_aligned_split(BUNDLE_DIR, "router_val_200", regrade=True)
    te = load_aligned_split(BUNDLE_DIR, "math500_test_500", regrade=True)

    deployed_lam = float(p2["lambda_selection_val"]["best_lambda"])
    router = CostAwareRouter(tps_8b=tps_8b, calibration_method="auto", seed=seed).fit(
        tr["X"], tr["y17"], tr["y8"], tr["tok8"],
        X_val=va["X"], y17_val=va["y17"], y8_val=va["y8"],
    )

    # Exact consistency assertions against saved phase2/3 outputs
    assert router.selected_calibration_17b_ == p2["selected_calibration"]["clf_17b"]
    assert router.selected_calibration_8b_ == p2["selected_calibration"]["clf_8b"]
    val_scores = router.compute_routing_scores(va["X"], lam=deployed_lam, truncated_mask=va["trunc17"])
    te_scores = router.compute_routing_scores(te["X"], lam=deployed_lam, truncated_mask=te["trunc17"])
    tau_20 = float(p2["locked_val_thresholds"]["tier1_trunc_cost_utility"]["0.20"])
    val_mask_20 = val_scores["tier1_trunc_cost_utility"] >= tau_20
    te_mask_20 = te_scores["tier1_trunc_cost_utility"] >= tau_20
    assert int(te_mask_20.sum()) == int(
        p3["val_locked_operating_points"]["tier1_trunc_cost_utility"]["0.20"]["escalation_count"]
    )

    val_tiers = _compute_tier_decomposition(val_mask_20, va["trunc17"], va["y17"], va["y8"])
    te_tiers = _compute_tier_decomposition(te_mask_20, te["trunc17"], te["y17"], te["y8"])

    # Conditional 8B rescue AUC among 1.7B errors (both all 1.7B errors and completed 1.7B errors)
    comp_te = router.predict_components(te["X"], truncated_mask=te["trunc17"])
    err_mask_all = te["y17"] == 0
    err_mask_comp = (te["y17"] == 0) & (~te["trunc17"])
    comp_mask = ~te["trunc17"]
    rescue_pair_mask = (te["y17"] == 0) & (te["y8"] == 1)
    cond_rescue_auc_all = float(roc_auc_score(te["y8"][err_mask_all], comp_te["p8"][err_mask_all]))
    cond_rescue_auc_comp = float(roc_auc_score(te["y8"][err_mask_comp], comp_te["p8"][err_mask_comp]))
    rescue_pair_auc_net = float(roc_auc_score(rescue_pair_mask, comp_te["p8"] - comp_te["p17"]))
    rescue_pair_auc_comp_net = float(
        roc_auc_score(rescue_pair_mask[comp_mask], (comp_te["p8"] - comp_te["p17"])[comp_mask])
    )

    # Regrade breakdown
    regrade_dev = sum(1 for c in regrade_diff["changes"] if c["split"] != "math500_test_500")
    regrade_train = sum(1 for c in regrade_diff["changes"] if c["split"] == "router_train_600")
    regrade_val = sum(1 for c in regrade_diff["changes"] if c["split"] == "router_val_200")
    regrade_test = sum(1 for c in regrade_diff["changes"] if c["split"] == "math500_test_500")
    assert regrade_dev + regrade_test == int(regrade_diff["total_changed_completions"]) == 25

    # Exact baseline & router headline stats
    a1 = p3["baselines"]["atom1_1.7b_nonthink"]
    a2 = p3["baselines"]["atom2_1.7b_self_refine"]
    a3a = p3["baselines"]["atom3a_1.7b_adaptive_sc"]
    a3b = p3["baselines"]["atom3b_1.7b_majority_sc3"]
    a4 = p3["baselines"]["atom4_8b_direct"]
    a5 = p3["baselines"]["atom5_1.7b_thinking"]
    c100 = p3["baselines"]["cascade_100pct"]
    trunc_only = p3["val_locked_operating_points"]["truncation_only"]["fixed"]
    r20 = p3["val_locked_operating_points"]["tier1_trunc_cost_utility"]["0.20"]
    cg20 = p3["val_locked_operating_points"]["conf_gate"]["0.20"]
    cgk = p3["val_locked_operating_points"]["conf_gate"]["matched_k_v20"]
    pre20 = p3["val_locked_operating_points"]["pre_gen_qlen"]["0.20"]

    lat_save_pct = 100.0 * (1.0 - r20["mean_bs1_latency_s"] / a4["mean_bs1_latency_s"])
    tok_inc_pct = 100.0 * (r20["mean_tokens"] / a4["mean_tokens"] - 1.0)
    gap_rec_pct = 100.0 * (r20["accuracy"] - a1["accuracy"]) / (a4["accuracy"] - a1["accuracy"])
    sc_tok_save_pct = 100.0 * (1.0 - a3a["mean_tokens"] / a3b["mean_tokens"])
    sr_exact_ub_pct = 100.0 * (1.0 - (0.025) ** (1.0 / a2["completed_wrong_total"]))
    tok8_added = float(r20["mean_tokens"] - a1["mean_tokens"])
    tok8_esc_mean = float(te["tok8"][te_mask_20].mean())
    r_crit_8b = float(p3["throughput_stress_test"]["r_crit_faster_than_direct8"])
    r_crit_sc = float(p3["throughput_stress_test"]["r_crit_faster_than_adaptive_sc"])

    # Calibration metrics
    m17 = p2["selected_calibration"]["clf_17b"]
    m8 = p2["selected_calibration"]["clf_8b"]
    p17_val_ece = p2["calibration_17b"]["methods"][m17]["val"]["ece"]
    p17_test_ece = p2["calibration_17b"]["methods"][m17]["test"]["ece"]
    p8_val_ece = p2["calibration_8b"]["methods"][m8]["val"]["ece"]
    p8_test_ece = p2["calibration_8b"]["methods"][m8]["test"]["ece"]

    # ------------------------------------------------------------------
    # 1. Export report/tables/report_values.tex (zero hand-typed numbers)
    # ------------------------------------------------------------------
    macros = [
        "% Auto-generated by scripts/build_report_assets.py from outputs/phase2_3/ -- DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\tpsSmall}}{{{tps_17b:.2f}}}",
        f"\\newcommand{{\\tpsLarge}}{{{tps_8b:.2f}}}",
        f"\\newcommand{{\\tpsThink}}{{{tps_think:.2f}}}",
        f"\\newcommand{{\\msSmall}}{{{lat_cal['qwen3_1.7b_non_think']['ms_per_token']:.2f}}}",
        f"\\newcommand{{\\msLarge}}{{{lat_cal['qwen3_8b_non_think']['ms_per_token']:.2f}}}",
        f"\\newcommand{{\\speedRatio}}{{{r_obs:.2f}}}",
        f"\\newcommand{{\\speedRatioLo}}{{{r_ci_lo:.2f}}}",
        f"\\newcommand{{\\speedRatioHi}}{{{r_ci_hi:.2f}}}",
        f"\\newcommand{{\\rCritLarge}}{{{r_crit_8b:.2f}}}",
        f"\\newcommand{{\\rCritSC}}{{{r_crit_sc:.2f}}}",
        f"\\newcommand{{\\ridgeAlpha}}{{{router.reg_tok8b.named_steps['ridge'].alpha:.1f}}}",
        f"\\newcommand{{\\bestLambda}}{{{deployed_lam:.4f}}}",
        f"\\newcommand{{\\bestValAUAC}}{{{p2['lambda_selection_val']['best_val_lat_auac']:.4f}}}",
        f"\\newcommand{{\\tauTwenty}}{{{tau_20:.4f}}}",
        f"\\newcommand{{\\predTokCorr}}{{{p2['pred_tok8_test_corr']:.3f}}}",
        f"\\newcommand{{\\aucSmall}}{{{p2['test_roc_auc']['post_1.7b_6feat']:.3f}}}",
        f"\\newcommand{{\\aucLarge}}{{{p2['test_roc_auc']['post_8b_6feat']:.3f}}}",
        f"\\newcommand{{\\aucPreGen}}{{{p2['test_roc_auc']['pre_gen_qlen_only']:.3f}}}",
        f"\\newcommand{{\\aucRescueAll}}{{{cond_rescue_auc_all:.3f}}}",
        f"\\newcommand{{\\aucRescueComp}}{{{cond_rescue_auc_comp:.3f}}}",
        f"\\newcommand{{\\aucRescueNet}}{{{rescue_pair_auc_net:.3f}}}",
        f"\\newcommand{{\\aucRescueCompNet}}{{{rescue_pair_auc_comp_net:.3f}}}",
        f"\\newcommand{{\\eceSmallVal}}{{{p17_val_ece:.3f}}}",
        f"\\newcommand{{\\eceSmallTest}}{{{p17_test_ece:.3f}}}",
        f"\\newcommand{{\\eceLargeVal}}{{{p8_val_ece:.3f}}}",
        f"\\newcommand{{\\eceLargeTest}}{{{p8_test_ece:.3f}}}",
        f"\\newcommand{{\\accSmall}}{{{100*a1['accuracy']:.2f}}}",
        f"\\newcommand{{\\latSmall}}{{{a1['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\tokSmall}}{{{a1['mean_tokens']:.1f}}}",
        f"\\newcommand{{\\accLarge}}{{{100*a4['accuracy']:.2f}}}",
        f"\\newcommand{{\\latLarge}}{{{a4['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\tokLarge}}{{{a4['mean_tokens']:.1f}}}",
        f"\\newcommand{{\\oracleUnionAcc}}{{{100*p3['oracle_union_acc']:.2f}}}",
        f"\\newcommand{{\\accRouter}}{{{100*r20['accuracy']:.2f}}}",
        f"\\newcommand{{\\latRouter}}{{{r20['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\tokRouter}}{{{r20['mean_tokens']:.1f}}}",
        f"\\newcommand{{\\tokAddedLarge}}{{{tok8_added:.1f}}}",
        f"\\newcommand{{\\tokEscMeanLarge}}{{{tok8_esc_mean:.1f}}}",
        f"\\newcommand{{\\escRouterCount}}{{{r20['escalation_count']}}}",
        f"\\newcommand{{\\escRouterPct}}{{{100*r20['escalation_rate']:.1f}}}",
        f"\\newcommand{{\\latSavePct}}{{{lat_save_pct:.1f}}}",
        f"\\newcommand{{\\tokIncPct}}{{{tok_inc_pct:.1f}}}",
        f"\\newcommand{{\\gapRecPct}}{{{gap_rec_pct:.1f}}}",
        f"\\newcommand{{\\accSR}}{{{100*a2['accuracy']:.2f}}}",
        f"\\newcommand{{\\latSR}}{{{a2['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\srCompletedN}}{{{a2['completed_total']}}}",
        f"\\newcommand{{\\srCompletedWrongN}}{{{a2['completed_wrong_total']}}}",
        f"\\newcommand{{\\srNoErrWrongN}}{{{a2['critique_no_errors_completed_wrong']}}}",
        f"\\newcommand{{\\srTruncN}}{{{a2['truncated_total']}}}",
        f"\\newcommand{{\\srTruncFixedN}}{{{a2['truncated_fixed']}}}",
        f"\\newcommand{{\\srExactUB}}{{{sr_exact_ub_pct:.2f}}}",
        f"\\newcommand{{\\accThink}}{{{100*a5['accuracy']:.2f}}}",
        f"\\newcommand{{\\latThink}}{{{a5['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\thinkCompAcc}}{{{100*a5['conditional_acc_on_completed_output']:.2f}}}",
        f"\\newcommand{{\\thinkCompCorr}}{{{a5['output_completed_correct']}}}",
        f"\\newcommand{{\\thinkCompN}}{{{a5['output_completed_count']}}}",
        f"\\newcommand{{\\thinkTruncPct}}{{{100*a5['truncated_rate']:.1f}}}",
        f"\\newcommand{{\\thinkTruncN}}{{{a5['statuses']['truncated']}}}",
        f"\\newcommand{{\\thinkUnclosedN}}{{{a5['think_unclosed_truncated_count']}}}",
        f"\\newcommand{{\\thinkBodyTruncN}}{{{a5['think_closed_but_body_truncated_count']}}}",
        f"\\newcommand{{\\accSC}}{{{100*a3a['accuracy']:.2f}}}",
        f"\\newcommand{{\\latSC}}{{{a3a['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\scStopTwoPct}}{{{100*a3a['stop_at_2_rate']:.1f}}}",
        f"\\newcommand{{\\scTokSavePct}}{{{sc_tok_save_pct:.1f}}}",
        f"\\newcommand{{\\scPassThree}}{{{100*a3b['pass_at_3']:.2f}}}",
        f"\\newcommand{{\\accTruncOnly}}{{{100*trunc_only['accuracy']:.2f}}}",
        f"\\newcommand{{\\latTruncOnly}}{{{trunc_only['mean_bs1_latency_s']:.2f}}}",
        f"\\newcommand{{\\regradeTotal}}{{{regrade_diff['total_changed_completions']}}}",
        f"\\newcommand{{\\regradeTrain}}{{{regrade_train}}}",
        f"\\newcommand{{\\regradeVal}}{{{regrade_val}}}",
        f"\\newcommand{{\\regradeTest}}{{{regrade_test}}}",
        f"\\newcommand{{\\teTierOneK}}{{{te_tiers['t1_k']}}}",
        f"\\newcommand{{\\teTierOneNet}}{{{te_tiers['t1_net']}}}",
        f"\\newcommand{{\\teTierTwoK}}{{{te_tiers['t2_k']}}}",
        f"\\newcommand{{\\teTierTwoFix}}{{{te_tiers['t2_fix']}}}",
        f"\\newcommand{{\\teTierTwoBrk}}{{{te_tiers['t2_brk']}}}",
        f"\\newcommand{{\\teTierTwoNet}}{{{te_tiers['t2_net']}}}",
        f"\\newcommand{{\\teTotalFix}}{{{te_tiers['total_fix']}}}",
        f"\\newcommand{{\\teTotalBrk}}{{{te_tiers['total_brk']}}}",
        f"\\newcommand{{\\valTierOneK}}{{{val_tiers['t1_k']}}}",
        f"\\newcommand{{\\valTierOneNet}}{{{val_tiers['t1_net']}}}",
        f"\\newcommand{{\\valTierTwoK}}{{{val_tiers['t2_k']}}}",
        f"\\newcommand{{\\valTierTwoFix}}{{{val_tiers['t2_fix']}}}",
        f"\\newcommand{{\\valTierTwoBrk}}{{{val_tiers['t2_brk']}}}",
        f"\\newcommand{{\\valTierTwoNet}}{{{val_tiers['t2_net']}}}",
    ]
    (TABLES_DIR / "report_values.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Export Booktabs Table Fragments
    # ------------------------------------------------------------------
    # Table 1: Model Calibration & Five Fixed Generation Protocols
    t1_lines = [
        "\\begin{tabular}{@{}llrrrrr@{}}",
        "\\toprule",
        "Strategy & Mode / Decoding & Cap & L4 Speed & Mean Tok. & Est. Lat. (s) & Acc. (\\%) \\\\",
        "\\midrule",
        f"Qwen3-1.7B Single Pass & Non-think, greedy ($T=0$) & 2,048 & {tps_17b:.2f} & {a1['mean_tokens']:.1f} & {a1['mean_bs1_latency_s']:.2f} & {100*a1['accuracy']:.2f} \\\\",
        f"1.7B Self-Refine & Non-think, greedy 2-stage & 512+2K & {tps_17b:.2f} & {a2['mean_tokens']:.1f} & {a2['mean_bs1_latency_s']:.2f} & {100*a2['accuracy']:.2f} \\\\",
        f"1.7B Adaptive SC (2$\\to$3) & Non-think, $T=0.7$, $p=0.8$ & 2,048 & {tps_17b:.2f} & {a3a['mean_tokens']:.1f} & {a3a['mean_bs1_latency_s']:.2f} & {100*a3a['accuracy']:.2f} \\\\",
        f"1.7B Thinking (4K) & Thinking, $T=0.6$, $p=0.95$ & 4,096 & {tps_think:.2f} & {a5['mean_tokens']:.1f} & {a5['mean_bs1_latency_s']:.2f} & {100*a5['accuracy']:.2f} \\\\",
        f"Qwen3-8B Direct & Non-think, greedy ($T=0$) & 2,048 & {tps_8b:.2f} & {a4['mean_tokens']:.1f} & {a4['mean_bs1_latency_s']:.2f} & {100*a4['accuracy']:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TABLES_DIR / "table1_protocols.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Table 2: Focused 10-row Main Routing Comparison on MATH-500
    focus_methods = [
        "Atom 1: 1.7B Non-Think (1-Pass)",
        "Atom 2: 1.7B Self-Refine",
        "Truncation-Only Fallback (1.7B -> 8B)",
        "Pre-Gen Direct Router (q_len, Val 20%)",
        "Atom 3a: 1.7B Adaptive SC (2->3 paths)",
        "Atom 5: 1.7B Thinking (max=4096)",
        "Naive ConfGate (Val 20%)",
        "Naive ConfGate (Matched k=123)",
        "Cost-Aware Router (Ours, Val 20%)",
        "Atom 4: 8B Non-Think (Direct)",
    ]
    row_by_method = {r["method"]: r for r in main_csv_rows}
    t2_lines = [
        "\\begin{tabular}{@{}llrrrrr@{}}",
        "\\toprule",
        "Method & Dispatch & Esc. (\\%) & Acc. (\\%) & Trunc. (\\%) & Mean Tok. & Est. Lat. (s) \\\\",
        "\\midrule",
    ]
    for m in focus_methods:
        r = row_by_method[m]
        name = CLEAN_METHOD_NAMES[m]
        is_ours = m == "Cost-Aware Router (Ours, Val 20%)"
        if is_ours:
            t2_lines.append("\\midrule")
            t2_lines.append(
                f"{name} & {r['dispatch_mode']} & \\textbf{{{float(r['escalation_rate_pct']):.1f}}} "
                f"& \\textbf{{{float(r['accuracy_pct']):.2f}}} & \\textbf{{{float(r['truncated_pct']):.1f}}} "
                f"& \\textbf{{{float(r['mean_tokens']):,.1f}}} & \\textbf{{{float(r['est_serial_latency_s']):.2f}}} \\\\"
            )
            t2_lines.append("\\midrule")
        else:
            t2_lines.append(
                f"{name} & {r['dispatch_mode']} & {float(r['escalation_rate_pct']):.1f} "
                f"& {float(r['accuracy_pct']):.2f} & {float(r['truncated_pct']):.1f} "
                f"& {float(r['mean_tokens']):,.1f} & {float(r['est_serial_latency_s']):.2f} \\\\"
            )
    t2_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / "table2_main_comparison.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Table 3: Paired Statistical Verification (11 primary rows)
    stat_tests = p3["statistical_tests"]
    primary_stats = [t for t in stat_tests if t.get("show_in_forest", True)]
    t3_lines = [
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Comparison (Router @Val 20\\% vs.\\ Baseline) & $\\Delta$Acc (pp) & 95\\% CI (pp) & $\\Delta$Lat (s) & $n_{10}/n_{01}$ & Raw $p$ & Holm $p_H$ \\\\",
        "\\midrule",
    ]
    for t in primary_stats:
        lbl = STAT_LABEL_MAP[t["comparison"]]
        diff_pp = 100.0 * t["diff"]
        ci_lo = 100.0 * t["ci_low"]
        ci_hi = 100.0 * t["ci_high"]
        ldiff = t["lat_diff_s"]
        is_rand = t.get("mcnemar_p") is None
        disc = "---" if is_rand else f"{t['n_a_only']}/{t['n_b_only']}"
        raw_p = _fmt_p(t.get("mcnemar_p"))
        holm_p = _fmt_p(t.get("holm_p"))
        if (not is_rand) and float(t["holm_p"]) < 0.05:
            holm_p = f"\\textbf{{{holm_p}}}"
        t3_lines.append(
            f"{lbl} & ${diff_pp:+.2f}$ & $[{ci_lo:+.2f},\\, {ci_hi:+.2f}]$ & ${ldiff:+.2f}$ & {disc} & {raw_p} & {holm_p} \\\\"
        )
    t3_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / "table3_stat_tests.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # Table 4: Honest Validation vs. Test Generalization
    s3_map = {(r["policy"], r["val_target"], r["split"]): r for r in s3_rows}
    t4_specs = [
        ("Qwen3-1.7B Single Pass", "1.7B 1-Pass", "n/a"),
        ("Truncation-Only Fallback (Tier 1)", "Truncation-Only Fallback", "n/a"),
        ("Naive ConfGate (Val 20\\%)", "Naive ConfGate (1 - p17)", "0.20"),
        ("\\textbf{Cost-Aware Router (Ours, Val 20\\%)}", "Cost-Aware Router (deployed)", "0.20"),
        ("Qwen3-8B Direct", "8B Direct", "n/a"),
    ]
    t4_lines = [
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Validation ($n=200$)} & \\multicolumn{3}{c}{Held-Out Test ($n=500$)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Policy & Esc. (\\%) & Acc. (\\%) & Lat. (s) & Esc. (\\%) & Acc. (\\%) & Lat. (s) \\\\",
        "\\midrule",
    ]
    for disp, pol, vt in t4_specs:
        rv = s3_map[(pol, vt, "Val 200")]
        rt = s3_map[(pol, vt, "Test 500")]
        t4_lines.append(
            f"{disp} & {float(rv['esc_rate_pct']):.1f} & {float(rv['acc_pct']):.1f} & {float(rv['est_latency_s']):.2f} "
            f"& {float(rt['esc_rate_pct']):.1f} & {float(rt['acc_pct']):.1f} & {float(rt['est_latency_s']):.2f} \\\\"
        )
    t4_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / "table4_val_vs_test.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # Appendix Table A1: Exhaustive 19-Configuration Comparison (incl. Amortized Batch Time)
    ta1_lines = [
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Configuration & Mode & Esc. (\\%) & Acc. (\\%) & Corr. & Mean Tok. & Serial (s) & Batch (s) \\\\",
        "\\midrule",
    ]
    for r in main_csv_rows:
        name = CLEAN_METHOD_NAMES[r["method"]]
        ta1_lines.append(
            f"{name} & {r['dispatch_mode']} & {float(r['escalation_rate_pct']):.1f} "
            f"& {float(r['accuracy_pct']):.2f} & {int(r['correct_count'])} "
            f"& {float(r['mean_tokens']):,.1f} & {float(r['est_serial_latency_s']):.2f} "
            f"& {float(r['amortized_batch_s']):.3f} \\\\"
        )
    ta1_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / "tableA1_full_sweep.tex").write_text("\n".join(ta1_lines) + "\n", encoding="utf-8")

    # Appendix Table A2: Val-Locked Operating Points Across Target Budgets
    ta2_lines = [
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Val Target & \\multicolumn{3}{c}{Validation ($n=200$)} & \\multicolumn{4}{c}{Held-Out Test ($n=500$)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}",
        "Budget & $k$ & Acc. (\\%) & Lat. (s) & $k$ & Esc. (\\%) & Acc. (\\%) & Lat. (s) \\\\",
        "\\midrule",
    ]
    for vt in ["0.12", "0.20", "0.25", "0.30", "0.40", "0.50"]:
        rv = s3_map[("Cost-Aware Router (deployed)", vt, "Val 200")]
        rt = s3_map[("Cost-Aware Router (deployed)", vt, "Test 500")]
        lbl = f"{int(round(100*float(vt)))}\\%"
        if vt == "0.20":
            lbl = f"\\textbf{{{lbl}}}"
        ta2_lines.append(
            f"{lbl} & {rv['k']} & {float(rv['acc_pct']):.1f} & {float(rv['est_latency_s']):.2f} "
            f"& {rt['k']} & {float(rt['esc_rate_pct']):.1f} & {float(rt['acc_pct']):.1f} & {float(rt['est_latency_s']):.2f} \\\\"
        )
    ta2_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / "tableA2_locked_points.tex").write_text("\n".join(ta2_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Export 6 Clean, Suptitle-Free Single-Column Vector Figures
    # ------------------------------------------------------------------
    _configure_report_plot_style()

    # FIGURE 1 (Sec. 3): Single-Model Test-Time Scaling Limits (1x2, no forward router references)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35))
    n_tot = float(len(te["y17"]))
    a5_ct = a5["think_closed_but_body_truncated_count"]
    a5_ut = a5["think_unclosed_truncated_count"]
    stack_defs = [
        ("1.7B\nSingle Pass", a1["statuses"]["correct"], a1["statuses"]["wrong"], 0, a1["statuses"]["truncated"]),
        ("1.7B\nSelf-Refine", a2["statuses"]["correct"], a2["statuses"]["wrong"], 0, a2["statuses"]["truncated"]),
        ("1.7B\nAdaptive SC", a3a["statuses"]["correct"], a3a["statuses"]["wrong"], 0, a3a["statuses"]["truncated"]),
        ("1.7B\nThinking 4K", a5["statuses"]["correct"], a5["statuses"]["wrong"], a5_ct, a5_ut),
        ("8B\nDirect", a4["statuses"]["correct"], a4["statuses"]["wrong"], 0, a4["statuses"]["truncated"]),
    ]
    x_pos = np.arange(len(stack_defs))
    seg_specs = [
        ([100.0 * s[1] / n_tot for s in stack_defs], "Correct", "#1A7F37"),
        ([100.0 * s[2] / n_tot for s in stack_defs], "Wrong (completed)", "#CF222E"),
        ([100.0 * s[3] / n_tot for s in stack_defs], "</think> closed, body trunc.", "#E09F3E"),
        ([100.0 * s[4] / n_tot for s in stack_defs], "Truncated / unclosed <think>", "#B45309"),
    ]
    bottoms = np.zeros(len(stack_defs))
    for vals, s_lbl, s_col in seg_specs:
        v_arr = np.array(vals)
        axes[0].bar(x_pos, v_arr, bottom=bottoms, color=s_col, label=s_lbl, width=0.56, edgecolor="white", linewidth=0.6)
        for xi, v in enumerate(v_arr):
            if v >= 7.0:
                axes[0].text(
                    xi, bottoms[xi] + v / 2.0, f"{v:.1f}%",
                    ha="center", va="center", color="white", fontsize=8.4, fontweight="bold",
                )
        bottoms += v_arr
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([s[0] for s in stack_defs], fontsize=8.6)
    axes[0].set_ylabel("Share of MATH-500 problems (%)")
    axes[0].set_ylim(0, 122)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_title("(a) Outcome and truncation breakdown")
    axes[0].legend(loc="upper center", ncol=2, fontsize=7.9)

    levels = np.array([1, 2, 3, 4, 5])
    lvl_arr = te["levels"]
    acc_17_lvl = [100.0 * te["y17"][lvl_arr == lv].mean() for lv in levels]
    acc_8_lvl = [100.0 * te["y8"][lvl_arr == lv].mean() for lv in levels]
    from src.evaluation import evaluate_atomic_baselines
    atomic_eval = evaluate_atomic_baselines(te, tps_17b, tps_8b, tps_think)
    acc_sc_lvl = [100.0 * atomic_eval["atom3a_1.7b_adaptive_sc"]["correct_arr"][lvl_arr == lv].mean() for lv in levels]
    acc_th_lvl = [
        100.0 * np.mean([r["correct"] for r, l in zip(te["atom5"], lvl_arr) if l == lv])
        for lv in levels
    ]
    trunc_th_lvl = [
        100.0 * np.mean([r["truncated"] for r, l in zip(te["atom5"], lvl_arr) if l == lv])
        for lv in levels
    ]
    ax_b = axes[1]
    ax_b.plot(levels, acc_8_lvl, marker="P", color="#0550AE", linewidth=2.1, label="8B Direct")
    ax_b.plot(levels, acc_sc_lvl, marker="^", color="#1A7F37", linewidth=1.9, label="1.7B Adaptive SC")
    ax_b.plot(levels, acc_17_lvl, marker="o", color="#1F2328", linewidth=1.9, label="1.7B Single Pass")
    ax_b.plot(levels, acc_th_lvl, marker="X", color="#B45309", linewidth=1.9, linestyle="--", label="1.7B Thinking (4K)")
    ax_b.bar(levels, trunc_th_lvl, color="#B45309", alpha=0.18, width=0.44, label="Thinking 4K trunc. %")
    ax_b.set_xticks(levels)
    ax_b.set_xticklabels([f"L{lv}\n(n={int((lvl_arr == lv).sum())})" for lv in levels], fontsize=8.6)
    ax_b.set_ylabel("Accuracy or truncation rate (%)")
    ax_b.set_ylim(0, 124)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_title("(b) Accuracy and Thinking-4K truncation by difficulty")
    ax_b.legend(loc="upper center", ncol=2, fontsize=7.9)
    fig.tight_layout(w_pad=2.0)
    _save_pdf(fig, "fig1_single_model_diagnostics")

    # FIGURE 2 (Sec. 5.1): Pareto Tradeoff (Serial Latency vs. Raw Output Tokens)
    curves = _build_curves_for_pareto(router, te, deployed_lam, tps_17b, tps_8b)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    c_cu = curves["tier1_trunc_cost_utility"]
    c_cg = curves["conf_gate"]
    c_pre = curves["pre_gen_qlen"]
    r_v12 = p3["val_locked_operating_points"]["tier1_trunc_cost_utility"]["0.12"]
    r_v30 = p3["val_locked_operating_points"]["tier1_trunc_cost_utility"]["0.30"]
    oracle_acc = 100.0 * float(p3["oracle_union_acc"])

    panel_specs = [
        ("mean_bs1_latency_s", "Estimated serial latency per query (s)", (10.0, 60.5), p3["pareto_envelopes"]["estimated_serial_latency"]),
        ("mean_tokens", "Mean total output tokens (1.7B + 8B raw sum)", (500.0, 3360.0), p3["pareto_envelopes"]["mean_raw_tokens"]),
    ]
    for ax, (x_key, xlabel, xlim, env_pts) in zip(axes, panel_specs):
        x_a1, x_a4, x_c100 = a1[x_key], a4[x_key], c100[x_key]
        ax.axhline(oracle_acc, color="#6E7781", linestyle=":", linewidth=1.2, label=f"Oracle union ({oracle_acc:.1f}%)")
        ax.plot([x_a1, x_a4], [100*a1["accuracy"], 100*a4["accuracy"]], color="#24292F", linestyle="--", linewidth=1.4, alpha=0.75, label="Random direct dispatch", zorder=2)
        ax.plot([x_a1, x_c100], [100*a1["accuracy"], 100*c100["accuracy"]], color="#8C959F", linestyle=":", linewidth=1.4, label="Random cascade", zorder=2)
        ax.plot(c_pre[x_key], 100*c_pre["accuracy"], color="#9A6700", linestyle="-.", linewidth=1.7, alpha=0.9, label="Pre-Gen Direct (prompt len.)", zorder=2)
        ax.plot(c_cg[x_key], 100*c_cg["accuracy"], color="#0969DA", linewidth=1.7, alpha=0.85, label="Naive ConfGate (1 - p17)", zorder=3)
        ax.plot(c_cu[x_key], 100*c_cu["accuracy"], color="#CF222E", linewidth=2.3, alpha=0.95, label="Cost-Aware Router (ours)", zorder=4)
        ax.step([pt[x_key] for pt in env_pts], [100*pt["accuracy"] for pt in env_pts], where="post", color="#111827", linewidth=1.2, alpha=0.45, label="Pareto envelope", zorder=3)

        # Truncation-Only
        xt, yt = trunc_only[x_key], 100*trunc_only["accuracy"]
        ax.scatter([xt], [yt], color="#D97706", edgecolor="white", s=85, marker="d", zorder=7)
        ax.annotate(
            f"Trunc-Only\n({yt:.1f}%)", xy=(xt, yt),
            xytext=(-72, 14) if x_key == "mean_bs1_latency_s" else (-10, -48),
            textcoords="offset points", fontsize=7.8, fontweight="semibold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#D97706", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#D97706", lw=0.75),
        )

        val_specs = (
            [("Val 12%", r_v12, (23.0, 66.2)), ("Val 20%", r20, (-56, 26)), ("Val 30%", r_v30, (22, 24))]
            if x_key == "mean_bs1_latency_s"
            else [("Val 12%", r_v12, (28, -38)), ("Val 20%", r20, (-28, 30)), ("Val 30%", r_v30, (54, 4))]
        )
        for vlbl, pt, off in val_specs:
            xv, yv = pt[x_key], 100*pt["accuracy"]
            ax.scatter([xv], [yv], color="#CF222E", edgecolor="white", s=78, marker="D", zorder=6)
            if x_key == "mean_bs1_latency_s" and vlbl == "Val 12%":
                ax.annotate(
                    f"{vlbl} ({yv:.1f}%)", xy=(xv, yv), xytext=off, textcoords="data",
                    ha="left", va="center", fontsize=7.8, fontweight="bold", color="#A40E26",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CF222E", alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color="#CF222E", lw=0.75),
                )
            elif x_key == "mean_tokens" and vlbl == "Val 12%":
                ax.annotate(
                    f"{vlbl} ({yv:.1f}%)", xy=(xv, yv), xytext=(1320.0, 72.3), textcoords="data",
                    ha="left", va="center", fontsize=7.8, fontweight="bold", color="#A40E26",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CF222E", alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color="#CF222E", lw=0.75),
                )
            else:
                ax.annotate(
                    f"{vlbl} ({yv:.1f}%)", xy=(xv, yv), xytext=off, textcoords="offset points",
                    fontsize=7.8, fontweight="bold", color="#A40E26",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CF222E", alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color="#CF222E", lw=0.75),
                )

        b_specs = (
            [
                (a1, "#1F2328", "o", "1.7B 1-Pass", (10.6, 62.6), "data"),
                (a2, "#8250DF", "s", "Self-Refine", (15.5, 57.6), "data"),
                (a3a, "#1A7F37", "^", "Adaptive SC", (31.0, 61.5), "data"),
                (a3b, "#2DA44E", "v", "3-Path SC", (38.0, 69.5), "data"),
                (a4, "#0550AE", "P", "8B Direct", (-52, 12), "offset points"),
                (a5, "#BF8700", "X", "Thinking 4K", (-40, 12), "offset points"),
            ]
            if x_key == "mean_bs1_latency_s"
            else [
                (a1, "#1F2328", "o", "1.7B 1-Pass", (10, -32), "offset points"),
                (a2, "#8250DF", "s", "Self-Refine", (18, -42), "offset points"),
                (a3a, "#1A7F37", "^", "Adaptive SC", (8, -26), "offset points"),
                (a3b, "#2DA44E", "v", "3-Path SC", (-10, 14), "offset points"),
                (a4, "#0550AE", "P", "8B Direct", (-16, 15), "offset points"),
                (a5, "#BF8700", "X", "Thinking 4K", (-54, 12), "offset points"),
            ]
        )
        for b_info, col, mk, short_name, txt_off, tcoords in b_specs:
            xb, yb = b_info[x_key], 100*b_info["accuracy"]
            ax.scatter([xb], [yb], color=col, marker=mk, s=74, edgecolor="white", linewidth=0.7, zorder=5)
            ax.annotate(
                f"{short_name}\n({yb:.1f}%)", xy=(xb, yb), xytext=txt_off, textcoords=tcoords,
                ha="left" if tcoords == "data" else "left", va="center" if tcoords == "data" else "baseline",
                fontsize=7.7, color=col, fontweight="semibold",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65),
            )

        ax.scatter([x_c100], [100*c100["accuracy"]], color="#57606A", marker="*", s=95, zorder=5)
        ax.annotate(
            "100% Cascade", xy=(x_c100, 100*c100["accuracy"]),
            xytext=(-54 if x_key == "mean_bs1_latency_s" else 10, 14 if x_key == "mean_bs1_latency_s" else 10),
            textcoords="offset points", fontsize=7.6, color="#57606A",
            arrowprops=dict(arrowstyle="-", color="#57606A", lw=0.65, alpha=0.65),
        )
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(54.0, 85.0)

    axes[0].set_ylabel("MATH-500 accuracy (%)")
    axes[0].set_title("(a) Accuracy vs. calibrated serial latency")
    axes[1].set_title("(b) Accuracy vs. raw output tokens")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0], w_pad=1.6)
    _save_pdf(fig, "fig2_pareto_tradeoff")

    # FIGURE 3 (Sec. 5.2): Strategy Summary & Paired Bootstrap / Holm Forest Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.18]})
    ax_dot, ax_for = axes[0], axes[1]
    summary_specs = [
        ("1.7B Thinking (4K)", a5, "#B45309"),
        ("1.7B Single Pass", a1, "#57606A"),
        ("1.7B Self-Refine", a2, "#8250DF"),
        ("Pre-Gen Direct (Val 20%)", pre20, "#9A6700"),
        ("Truncation-Only (Tier 1)", trunc_only, "#D97706"),
        (f"ConfGate (Val 20%, k={cg20['escalation_count']})", cg20, "#0969DA"),
        ("1.7B Adaptive SC (2→3)", a3a, "#1A7F37"),
        (f"ConfGate (matched k={cgk['escalation_count']})", cgk, "#1F6FEB"),
        (f"Router (Val 20%, k={r20['escalation_count']})", r20, "#CF222E"),
        ("Qwen3-8B Direct", a4, "#0550AE"),
    ]
    sy = np.arange(len(summary_specs))
    for yi, (lbl, info, col) in enumerate(summary_specs):
        p_hat = float(info["accuracy"])
        ci = 1.96 * 100.0 * math.sqrt(p_hat * (1.0 - p_hat) / n_tot)
        acc_pct = 100.0 * p_hat
        ax_dot.errorbar(acc_pct, yi, xerr=ci, fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.0, markersize=6.0)
        ax_dot.text(
            acc_pct + ci + 0.7, yi,
            f"{acc_pct:.1f}% | {info['mean_bs1_latency_s']:.1f}s",
            va="center", fontsize=7.9, color=col, fontweight="semibold",
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.84),
        )
    ax_dot.axvline(100*a1["accuracy"], color="#57606A", linestyle=":", linewidth=1.0)
    ax_dot.set_yticks(sy)
    ax_dot.set_yticklabels([s[0] for s in summary_specs], fontsize=8.3)
    ax_dot.set_xlim(49.0, 93.0)
    ax_dot.set_xlabel("Accuracy (% ± 1.96 SE) with est. latency")
    ax_dot.set_title("(a) Accuracy and latency across strategies")

    fy = np.arange(len(primary_stats))[::-1]
    diffs = [100.0 * t["diff"] for t in primary_stats]
    lows = [100.0 * (t["diff"] - t["ci_low"]) for t in primary_stats]
    highs = [100.0 * (t["ci_high"] - t["diff"]) for t in primary_stats]
    ax_for.axvline(0.0, color="#1F2328", linestyle="--", linewidth=1.1)
    for yv, df, lo, hi, t in zip(fy, diffs, lows, highs, primary_stats):
        is_rand = t.get("mcnemar_p") is None
        sig_holm = (not is_rand) and float(t["holm_p"]) < 0.05
        sig_raw = (not is_rand) and float(t["mcnemar_p"]) < 0.05
        if is_rand:
            col, mk = "#B45309", "D"
        elif sig_holm:
            col, mk = "#CF222E", "o"
        elif sig_raw:
            col, mk = "#0969DA", "o"
        else:
            col, mk = "#57606A", "o"
        ax_for.errorbar(df, yv, xerr=[[lo], [hi]], fmt=mk, color=col, ecolor=col, elinewidth=1.8, capsize=3.0, markersize=5.6 if mk == "D" else 6.0)
        if not is_rand:
            p_str = f"p_H={t['holm_p']:.2e}" if t["holm_p"] < 0.01 else f"p_H={t['holm_p']:.3f}"
            txt = f"{df:+.1f} pp ({p_str})"
        else:
            txt = f"{df:+.1f} pp (unadj.)"
        ax_for.text(df + hi + 0.55, yv, txt, va="center", ha="left", fontsize=7.6, color=col, fontweight="semibold")

    legend_handles = [
        Line2D([0], [0], color="#CF222E", marker="o", lw=1.8, markersize=5.6, label="Holm p < 0.05"),
        Line2D([0], [0], color="#0969DA", marker="o", lw=1.8, markersize=5.6, label="Raw p < 0.05 only"),
        Line2D([0], [0], color="#57606A", marker="o", lw=1.8, markersize=5.6, label="Not significant"),
        Line2D([0], [0], color="#B45309", marker="D", lw=1.8, markersize=5.2, label="Random equal-lat. (unadj.)"),
    ]
    ax_for.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.46, -0.15), ncol=2, fontsize=7.9)
    ax_for.set_yticks(fy)
    ax_for.set_yticklabels([FOREST_LABEL_MAP[t["comparison"]] for t in primary_stats], fontsize=8.2)
    ax_for.set_xlabel("Paired accuracy difference ΔAcc (pp, 95% bootstrap CI)")
    ax_for.set_xlim(-7.5, 43.5)
    ax_for.set_title("(b) Paired differences: Router (Val 20%) vs. baselines")
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0], w_pad=2.2)
    _save_pdf(fig, "fig3_paired_stat_tests")

    # FIGURE 4 (Sec. 6.1): Router Diagnostics (2x2 clean panels)
    fig, axes_2d = plt.subplots(2, 2, figsize=(11.4, 7.5))
    ax_roc, ax_cal = axes_2d[0, 0], axes_2d[0, 1]
    ax_wts, ax_dec = axes_2d[1, 0], axes_2d[1, 1]

    y17_te = te["y17"]
    roc_specs = [
        ("Post-1.7B 6-feature LR", comp_te["p17"], "#CF222E", "-", 2.2),
        ("Min token log-prob only", te["X"][:, ONLINE_FEATURE_NAMES.index("min_token_logprob")], "#0969DA", "--", 1.7),
        ("Output length only", -te["X"][:, ONLINE_FEATURE_NAMES.index("output_length")], "#1A7F37", "-.", 1.7),
        ("Prompt length (pre-gen)", comp_te["p17_pre_qlen"], "#9A6700", ":", 1.8),
    ]
    for r_lbl, r_sc, r_col, r_ls, r_lw in roc_specs:
        fpr, tpr, _ = roc_curve(y17_te, r_sc)
        auc_v = float(roc_auc_score(y17_te, r_sc))
        ax_roc.plot(fpr, tpr, color=r_col, linestyle=r_ls, linewidth=r_lw, label=f"{r_lbl} (AUC={auc_v:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="#8C959F", linestyle="--", linewidth=0.9)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("(a) Predicting 1.7B correctness (MATH-500)")
    ax_roc.legend(loc="lower right", fontsize=8.0)

    ax_cal.plot([0, 1], [0, 1], color="#6E7781", linestyle="--", linewidth=1.1, label="Perfect calibration")
    cal_curves = [
        (p2["calibration_17b"]["methods"][m17]["val"], f"p17 Val (uncal., ECE={p17_val_ece:.3f})", "#0969DA", "s"),
        (p2["calibration_17b"]["methods"][m17]["test"], f"p17 Test (uncal., ECE={p17_test_ece:.3f})", "#CF222E", "o"),
        (p2["calibration_8b"]["methods"][m8]["test"], f"p8 Test (isotonic, ECE={p8_test_ece:.3f})", "#1A7F37", "^"),
    ]
    p17_bins = p2["calibration_17b"]["methods"][m17]["test"]["reliability_bins"]
    ax_cal_h = ax_cal.twinx()
    ax_cal_h.set_zorder(ax_cal.get_zorder() - 1)
    ax_cal.patch.set_visible(False)
    counts = [int(b["count"]) for b in p17_bins]
    centers = [(b["bin_low"] + b["bin_high"]) / 2.0 for b in p17_bins]
    ax_cal_h.bar(centers, counts, width=0.072, color="#6E7781", alpha=0.20, edgecolor="none", zorder=0)
    ax_cal_h.set_ylim(0, max(counts) / 0.22)
    ax_cal_h.set_yticks([0, max(counts)])
    ax_cal_h.set_ylabel("Test bin count (p17)", color="#6E7781")
    ax_cal_h.tick_params(axis="y", colors="#6E7781")
    ax_cal_h.spines["top"].set_visible(False)
    for rep_split, c_lbl, col, mk in cal_curves:
        bins = rep_split["reliability_bins"]
        ax_cal.errorbar(
            [b["mean_pred"] for b in bins], [b["empirical_acc"] for b in bins],
            yerr=[b["se"] for b in bins], color=col, marker=mk, linewidth=1.7, markersize=5.0, capsize=2.2, label=c_lbl,
        )
    ax_cal.set_xlim(0.0, 1.03)
    ax_cal.set_ylim(0.0, 1.08)
    ax_cal.set_xlabel("Predicted probability (±1 binomial SE)")
    ax_cal.set_ylabel("Empirical accuracy")
    ax_cal.set_title("(b) Probability calibration reliability")
    ax_cal.legend(loc="upper left", fontsize=7.9)

    coefs = router.get_standardized_coefficients()
    feat_order = list(reversed(ONLINE_FEATURE_NAMES))
    y_idx = np.arange(len(feat_order))
    bh = 0.36
    ax_wts.barh(y_idx + bh / 2, [coefs["clf_17b"]["weights"][f] for f in feat_order], height=bh, color="#1F2328", label="P(1.7B correct | z)")
    ax_wts.barh(y_idx - bh / 2, [coefs["clf_8b"]["weights"][f] for f in feat_order], height=bh, color="#0550AE", alpha=0.85, label="P(8B correct | z)")
    ax_wts.axvline(0.0, color="#6E7781", linewidth=1.0)
    ax_wts.set_yticks(y_idx)
    ax_wts.set_yticklabels([FEATURE_LABELS[f] for f in feat_order], fontsize=8.6)
    ax_wts.set_xlabel("Standardized logistic coefficient")
    ax_wts.set_title("(c) Standardized linear weights")
    ax_wts.legend(loc="lower right", fontsize=8.1)

    dec_ids = np.array([int(d["decile"]) for d in deciles])
    dec_17 = np.array([100.0 * d["actual_17b_acc"] for d in deciles])
    dec_8 = np.array([100.0 * d["actual_8b_acc"] for d in deciles])
    dec_tok8 = np.array([d["mean_tok8"] for d in deciles])
    ax_dec2 = ax_dec.twinx()
    ax_dec2.spines["top"].set_visible(False)
    ax_dec.set_zorder(ax_dec2.get_zorder() + 2)
    ax_dec.patch.set_visible(False)
    ax_dec2.bar(dec_ids, dec_tok8, color="#D8DEE4", alpha=0.65, width=0.60, label="Mean 8B tokens", zorder=1)
    ax_dec.plot(dec_ids, dec_17, color="#1F2328", marker="o", linewidth=2.0, label="1.7B accuracy (%)", zorder=5)
    ax_dec.plot(dec_ids, dec_8, color="#CF222E", marker="D", linewidth=2.2, label="8B accuracy (%)", zorder=6)
    ax_dec.fill_between(dec_ids, dec_17, dec_8, where=(dec_8 >= dec_17), color="#CF222E", alpha=0.14, label="8B rescue gain", zorder=3)
    ax_dec.annotate(
        "Decile 1: truncated\n(+38 pp, n=50)", xy=(1, dec_8[0]), xytext=(1.2, 84.0),
        fontsize=7.9, fontweight="semibold", color="#A40E26",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CF222E", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#A40E26", lw=1.0), zorder=8,
    )
    ax_dec.annotate(
        f"Decile 2: hard trap\n(+4 pp, {int(round(dec_tok8[1]))} tok)", xy=(2, dec_8[1]), xytext=(3.3, 14.0),
        fontsize=7.9, fontweight="semibold", color="#1F2328",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#6E7781", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#57606A", lw=1.0), zorder=8,
    )
    ax_dec.set_xticks(dec_ids)
    ax_dec.set_xlabel("Predicted 1.7B confidence decile (n = 50 per bin)")
    ax_dec.set_ylabel("Empirical accuracy (%)")
    ax_dec2.set_ylabel("Mean 8B output tokens", color="#57606A")
    ax_dec.set_ylim(0, 108)
    ax_dec2.set_ylim(0, 2150)
    ax_dec.set_title("(d) Accuracy gain vs. 8B token cost by decile")
    h1, l1 = ax_dec.get_legend_handles_labels()
    h2, l2 = ax_dec2.get_legend_handles_labels()
    leg = ax_dec.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.52), fontsize=7.8, facecolor="white", framealpha=0.95)
    leg.set_zorder(10)
    fig.tight_layout(h_pad=2.0, w_pad=2.2)
    _save_pdf(fig, "fig4_router_diagnostics")

    # FIGURE 5 (Sec. 6.3): Analytical GPU Speed-Ratio Crossover Band
    r_grid = np.linspace(1.0, 8.0, 500)
    tok17_m = float(a1["mean_tokens"])
    tok8_dir = float(a4["mean_tokens"])
    tok_sc = float(a3a["mean_tokens"])
    lat_router_g = tok17_m / (r_grid * tps_8b) + tok8_added / tps_8b
    lat_sc_g = tok_sc / (r_grid * tps_8b)
    lat_8_g = np.full_like(r_grid, tok8_dir / tps_8b)

    fig, ax = plt.subplots(figsize=(9.2, 4.35))
    ax.axvspan(r_crit_8b, r_crit_sc, color="#CF222E", alpha=0.08, zorder=0)
    ax.plot(r_grid, lat_8_g, color="#0550AE", linewidth=2.2, zorder=3)
    ax.plot(r_grid, lat_sc_g, color="#1A7F37", linewidth=2.2, linestyle="--", zorder=3)
    ax.plot(r_grid, lat_router_g, color="#CF222E", linewidth=2.6, zorder=4)
    ax.axvline(r_crit_8b, color="#57606A", linewidth=1.0, linestyle=":", zorder=2)
    ax.axvline(r_crit_sc, color="#57606A", linewidth=1.0, linestyle=":", zorder=2)
    ax.text(r_crit_8b + 0.08, 25.0, f"r = {r_crit_8b:.2f}\nRouter = 8B Direct", ha="left", va="top", fontsize=8.6, color="#57606A")
    ax.text(r_crit_sc + 0.08, 59.5, f"r = {r_crit_sc:.2f}\nRouter = Adaptive SC", ha="left", va="top", fontsize=8.6, color="#57606A")
    ax.axvline(r_obs, color="#24292F", linewidth=1.5, zorder=2)
    ax.text(
        r_obs - 0.14, 57.5,
        f"Observed on L4: r = {r_obs:.2f}\n95% CI [{r_ci_lo:.2f}, {r_ci_hi:.2f}]",
        ha="right", va="top", fontsize=8.8, color="#24292F", fontweight="semibold",
    )
    ax.scatter(
        [r_obs] * 3,
        [tok17_m / (r_obs * tps_8b) + tok8_added / tps_8b, tok_sc / (r_obs * tps_8b), tok8_dir / tps_8b],
        color=["#CF222E", "#1A7F37", "#0550AE"], s=44, zorder=6, edgecolor="white", linewidth=0.9,
    )
    ax.text(7.92, float(lat_8_g[-1]) + 1.1, f"8B Direct ({100*a4['accuracy']:.1f}%): {tok8_dir/tps_8b:.1f} s", color="#0550AE", ha="right", va="bottom", fontsize=9.0, fontweight="semibold")
    ax.text(7.92, float(lat_router_g[-1]) + 2.6, f"Router Val 20% ({100*r20['accuracy']:.1f}%)", color="#A40E26", ha="right", va="bottom", fontsize=9.0, fontweight="semibold")
    ax.text(7.92, float(lat_sc_g[-1]) - 1.5, f"Adaptive SC ({100*a3a['accuracy']:.1f}%)", color="#116329", ha="right", va="top", fontsize=9.0, fontweight="semibold")
    ax.text((r_crit_8b + r_crit_sc) / 2.0, 5.0, "Router is fastest of the three\ninside 1.56 < r < 4.50", ha="center", va="bottom", fontsize=8.8, color="#A40E26")
    ax.set_xlim(1.0, 8.0)
    ax.set_ylim(0, 62)
    ax.set_xlabel(f"Small-to-large decoding speed ratio r = TPS(1.7B) / TPS(8B)  (8B held at {tps_8b:.2f} tok/s)")
    ax.set_ylabel("Estimated serial latency per query (s)")
    fig.tight_layout()
    _save_pdf(fig, "fig5_speed_ratio_crossover")

    # FIGURE A1 (Appendix A): lambda x Val-budget sensitivity heatmaps (clean, suptitle-free)
    lams = [0.0, 0.0005, 0.0010, 0.0015, 0.0020, 0.0030, 0.0050]
    n_in = 5
    rates = [0.12, 0.20, 0.25, 0.30, 0.40, 0.50]
    deployed_i = lams.index(deployed_lam)
    headline_j = rates.index(0.20)
    c17_te = te["tok17"] / tps_17b
    c8_te = te["tok8"] / tps_8b
    va_mat = np.zeros((len(lams), len(rates)))
    ta_mat = np.zeros_like(va_mat)
    tl_mat = np.zeros_like(va_mat)
    tk_mat = np.zeros_like(va_mat, dtype=int)
    for i, lam in enumerate(lams):
        sv = router.compute_routing_scores(va["X"], lam=lam, truncated_mask=va["trunc17"])["tier1_trunc_cost_utility"]
        st = router.compute_routing_scores(te["X"], lam=lam, truncated_mask=te["trunc17"])["tier1_trunc_cost_utility"]
        for j, q in enumerate(rates):
            tau = float(np.quantile(sv, 1.0 - q))
            mv = sv >= tau
            mt = st >= tau
            va_mat[i, j] = 100.0 * float(np.where(mv, va["y8"], va["y17"]).mean())
            ta_mat[i, j] = 100.0 * float(np.where(mt, te["y8"], te["y17"]).mean())
            tl_mat[i, j] = float((c17_te + np.where(mt, c8_te, 0.0)).mean())
            tk_mat[i, j] = int(mt.sum())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.35))
    specs = [
        (va_mat, "(a) Validation accuracy (%)", "Blues", "{:.1f}"),
        (ta_mat, "(b) Test accuracy (%)", "Blues", "{:.1f}"),
        (tl_mat, "(c) Test est. latency (s)", "Greys", "{:.1f}"),
    ]
    ylab = [f"λ = {l:.4f}" for l in lams]
    for ax, (mat, title, cmap, fmt) in zip(axes, specs):
        lo, hi = float(mat.min()), float(mat.max())
        span = max(hi - lo, 1e-6)
        ax.imshow(mat, cmap=cmap, aspect="auto", vmin=lo - 0.35 * span, vmax=hi + 0.15 * span)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                frac = (mat[i, j] - (lo - 0.35 * span)) / (1.50 * span)
                ax.text(
                    j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=8.6,
                    color="white" if frac > 0.62 else "#1F2328",
                    fontweight="bold" if (i, j) == (deployed_i, headline_j) else "normal",
                )
        ax.add_patch(Rectangle((headline_j - 0.5, deployed_i - 0.5), 1, 1, fill=False, edgecolor="#CF222E", linewidth=2.2))
        ax.axhline(n_in - 0.5, color="#57606A", linewidth=1.2, linestyle="--")
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels([f"{int(100*q)}%" for q in rates], fontsize=8.4)
        ax.set_xlabel("Val target escalation rate")
        ax.set_yticks(range(len(lams)))
        ax.set_yticklabels(ylab if ax is axes[0] else [""] * len(lams), fontsize=8.4)
        ax.set_title(title, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[1].set_xticklabels([f"{int(100*q)}%\n(k={tk_mat[deployed_i, j]})" for j, q in enumerate(rates)], fontsize=7.9)
    fig.tight_layout(w_pad=1.4)
    _save_pdf(fig, "figA1_lambda_budget_heatmap")

    print("Exported report_values.tex, 6 table fragments, and 6 clean vector PDFs to", REPORT_DIR)
    print(f"Verified conditional 8B rescue AUC: all 1.7B errors={cond_rescue_auc_all:.4f}, completed errors={cond_rescue_auc_comp:.4f}")
    print(f"Verified Val tiers: {val_tiers}")
    print(f"Verified Test tiers: {te_tiers}")


if __name__ == "__main__":
    main()
