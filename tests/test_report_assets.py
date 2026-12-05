"""Cross-file single-source-of-truth regression tests for report, slides, and README."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.router import TIER1_PRECEDENCE_OFFSET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE23_DIR = PROJECT_ROOT / "outputs" / "phase2_3"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "math550_full_v2_bundle"
REPORT_DIR = PROJECT_ROOT / "report"
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"


def _parse_tex_macros(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\\newcommand\{\\(\w+)\}\{(.+)\}$", line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def test_report_assets_and_macros_match_canonical_outputs() -> None:
    p2 = json.loads((PHASE23_DIR / "phase2_router_diagnostics.json").read_text(encoding="utf-8"))
    p3 = json.loads((PHASE23_DIR / "phase3_summary_metrics.json").read_text(encoding="utf-8"))
    rg = json.loads((PHASE23_DIR / "grading_regrade_diff.json").read_text(encoding="utf-8"))
    sm = json.loads((BUNDLE_DIR / "math500_test_500" / "summary.json").read_text(encoding="utf-8"))

    macros = _parse_tex_macros(TABLES_DIR / "report_values.tex")
    r20 = p3["val_locked_operating_points"]["tier1_trunc_cost_utility"]["0.20"]

    assert macros["accRouter"] == f"{100.0 * r20['accuracy']:.2f}"
    assert macros["latRouter"] == f"{r20['mean_bs1_latency_s']:.2f}"
    assert macros["escRouterCount"] == str(r20["escalation_count"])
    assert macros["bestLambda"] == f"{p2['lambda_selection_val']['best_lambda']:.4f}"
    assert macros["tauTwenty"] == f"{p2['locked_val_thresholds']['tier1_trunc_cost_utility']['0.20']:.4f}"
    assert macros["aucSmall"] == f"{p2['test_roc_auc']['post_1.7b_6feat']:.3f}"
    assert macros["aucRescueAll"] == "0.731"
    assert macros["aucRescueComp"] == "0.844"
    assert macros["aucRescueNet"] == "0.631"
    assert macros["aucRescueCompNet"] == "0.618"

    changes = rg["changes"]
    assert macros["regradeTotal"] == str(rg["total_changed_completions"]) == "25"
    assert macros["regradeTrain"] == str(sum(1 for c in changes if c["split"] == "router_train_600")) == "4"
    assert macros["regradeVal"] == str(sum(1 for c in changes if c["split"] == "router_val_200")) == "1"
    assert macros["regradeTest"] == str(sum(1 for c in changes if c["split"] == "math500_test_500")) == "20"

    table1 = (TABLES_DIR / "table1_protocols.tex").read_text(encoding="utf-8")
    assert sm["max_new_tokens_critique"] == 512
    assert "512+2K" in table1
    assert "1K+2K" not in table1

    expected_tables = [
        "report_values.tex",
        "table1_protocols.tex",
        "table2_main_comparison.tex",
        "table3_stat_tests.tex",
        "table4_val_vs_test.tex",
        "tableA1_full_sweep.tex",
        "tableA2_locked_points.tex",
    ]
    for name in expected_tables:
        p = TABLES_DIR / name
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty table: {p}"

    expected_figs = [
        "fig1_single_model_diagnostics.pdf",
        "fig2_pareto_tradeoff.pdf",
        "fig3_paired_stat_tests.pdf",
        "fig4_router_diagnostics.pdf",
        "fig5_speed_ratio_crossover.pdf",
        "figA1_lambda_budget_heatmap.pdf",
    ]
    for name in expected_figs:
        p = FIGURES_DIR / name
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty figure: {p}"


def test_report_tex_slides_and_readme_have_no_stale_drift_or_pii() -> None:
    tex = (REPORT_DIR / "MATH550_Final_Report_Zishun_Liu.tex").read_text(encoding="utf-8")
    deck = (PROJECT_ROOT / "slides" / "deck.html").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    # Privacy: never leak 10-digit USC Student ID into public repository deliverables
    assert "7285815424" not in tex
    assert "7285815424" not in deck
    assert "7285815424" not in readme

    # Guard against resolved protocol/code discrepancies returning
    assert TIER1_PRECEDENCE_OFFSET == 10.0
    assert "+10 \\cdot I_{\\mathrm{trunc}}(x)" in tex
    assert "+2 \\cdot I_{\\mathrm{trunc}}(x)" not in tex
    assert "up to $512$ tokens" in tex
    assert "up to $1{,}024$ tokens" not in tex
    assert "25 separate calibration prompts" not in tex
    assert "10$ disjoint pilot prompts" in tex

    # Guard against stale pre-regrade numbers in slides
    assert "0.65" not in deck
    assert "4 Dev completions and 21 Test" not in deck
    assert "5 Dev completions [4 Train, 1 Val] and 20 Test" in deck
    assert "0.73" in deck and "0.63" in deck

    # README covers both deliverables and report build path
    assert "[Final Report PDF](report/MATH550_Final_Report_Zishun_Liu.pdf)" in readme
    assert "[Presentation PDF](slides/math550_presentation.pdf)" in readme
    assert "scripts/build_report_assets.py" in readme
    assert "report/" in readme

    # Compiled deliverables exist and are non-empty
    report_pdf = REPORT_DIR / "MATH550_Final_Report_Zishun_Liu.pdf"
    slides_pdf = PROJECT_ROOT / "slides" / "math550_presentation.pdf"
    assert report_pdf.is_file() and report_pdf.stat().st_size > 100_000
    assert slides_pdf.is_file() and slides_pdf.stat().st_size > 100_000
