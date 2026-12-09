# Cost-Aware Two-Tier LLM Cascade Routing on MATH-500

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This project evaluates a cost-aware cascade from Qwen3-1.7B to Qwen3-8B on MATH-500 (n = 500). The evaluation uses strictly disjoint 600/200 Dev Train/Val splits and an audited four-state symbolic grader (correct, wrong, invalid, truncated).

[Final Report PDF](report/MATH550_Final_Report_Zishun_Liu.pdf) · [Presentation PDF](slides/math550_presentation.pdf) · [Comparison table](outputs/phase2_3/main_comparison_table.md) · [Statistical tests](outputs/phase2_3/statistical_tests.md) · [Figures](outputs/phase2_3/figures/)

## Key findings (MATH-500, n = 500)

- The selected router reaches **75.40%** at **27.28 s** estimated serial latency. Compared with 8B Direct (78.40%, 45.82 s), it reduces estimated latency by 40.5% while using 36.7% more raw tokens.
- Tier 1 sends 53 truncated drafts to 8B and adds 20 net correct on Test. Tier 2 sends 70 completed drafts and adds 12 net correct on Test, with zero net gain on Validation.
- Holm–Bonferroni adjustment across the 13-test exact McNemar family confirms gains over Single Pass, Self-Refine, Thinking 4K, and Truncation-Only (p_H = 0.0376 for Truncation-Only). The router saves 5.59 s/query against ConfGate at k = 123. The paired tests do not establish an accuracy difference versus ConfGate, Adaptive SC, or 8B Direct.

## Results

| Method | Mode | Esc. (%) | Acc. (%) | Trunc. (%) | Mean tok. | Est. serial latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B Single Pass | single | 0.0 | 69.00 | 10.6 | 777.4 | 11.56 |
| 1.7B Self-Refine | single | 0.0 | 70.60 | 0.4 | 1173.1 | 17.45 |
| Truncation-Only Fallback (1.7B -> 8B) | cascade | 10.6 | 73.00 | 5.4 | 955.5 | 22.31 |
| Pre-Gen Direct Router (q_len, Val 20%) | direct | 21.8 | 72.60 | 10.6 | 757.2 | 22.95 |
| 1.7B Adaptive SC (2->3 paths) | single | 0.0 | 73.80 | 5.0 | 1950.6 | 29.01 |
| 1.7B Thinking (4K cap) | single | 0.0 | 56.80 | 42.2 | 3151.1 | 49.02 |
| Naive ConfGate (Val 20%) | cascade | 18.4 | 73.20 | 8.2 | 1064.7 | 28.90 |
| Naive ConfGate (Matched k=123) | cascade | 24.6 | 74.00 | 8.8 | 1130.6 | 32.88 |
| Cost-Aware Router (Ours, Val 20%) | cascade | 24.6 | 75.40 | 5.6 | 1037.9 | 27.28 |
| Qwen3-8B Direct | direct | 100.0 | 78.40 | 9.6 | 759.4 | 45.82 |

## Visual summary

![Accuracy vs. estimated serial latency Pareto frontier on MATH-500](outputs/phase2_3/figures/fig1_pareto_frontier.png)

![Two-tier cascade mechanism decomposition across truncated and completed drafts](outputs/phase2_3/figures/fig2_mechanism_decomposition.png)

Additional diagnostics and sensitivity plots are available in [outputs/phase2_3/figures/](outputs/phase2_3/figures/) and [outputs/phase2_3/supplementary/](outputs/phase2_3/supplementary/).

## Repository tree

```text
project/
  src/                  Core library: splits, grader, router, evaluation, plots
  scripts/              Data preparation, phase evaluation, report & notebook builders
  data/                 Raw references and disjoint dataset splits
  outputs/
    math550_full_v2_bundle/  Cached model completions for offline replay
    phase2_3/               Tables, diagnostics, figures, supplementary analysis
  report/               LaTeX final report source, generated tables, vector figures, and PDF
  notebooks/             Colab data collection and environment preflight
  slides/               16-page HTML/CSS presentation source and PDF builder
  tests/                Regression and end-to-end tests (80 collected pytest cases)
  requirements.txt      Lightweight local dependencies
```

## Reproduction

Python 3.12+ is required. The cached bundle in `outputs/math550_full_v2_bundle/` supports offline reproduction without a GPU.

```powershell
python -m pip install -r requirements.txt
python scripts/run_phase2_phase3.py
python scripts/build_report_assets.py
python -m pytest -q
```

To recompile the LaTeX report PDF (requires a TeX distribution such as TeX Live with `pdflatex`):

```powershell
cd report
pdflatex -interaction=nonstopmode -halt-on-error MATH550_Final_Report_Zishun_Liu.tex
pdflatex -interaction=nonstopmode -halt-on-error MATH550_Final_Report_Zishun_Liu.tex
```

The replay uses the cached completions and checked-in splits. The optional Colab environment preflight consists of [scripts/build_vllm_probe.py](scripts/build_vllm_probe.py) and [notebooks/track_a_vllm_probe.ipynb](notebooks/track_a_vllm_probe.ipynb). Slide rebuilds require the optional `pillow`, `playwright`, and `pymupdf` packages and an installed Chrome browser. [Slide build instructions](slides/README.md)

## Limitations

1. Estimated serial latency scales output tokens linearly using average L4 BS = 1 throughput from 25 end-to-end timing runs across 10 pilot prompts; it does not separately model per-query prefill variance, queueing, or model-switching overhead. The router has lower estimated latency than both 8B Direct and Adaptive SC within the crossover band 1.56 < r < 4.50.
2. Completed-draft routing accuracy varies across splits (0 net gain on Validation vs. +12 on Test), reflecting finite validation size and same-family capacity limits.
3. Accuracy comes from static replay of cached completions on one benchmark under the repaired four-state grader.

## License

Source code and analysis scripts in this repository are licensed under the [MIT License](LICENSE). Upstream MATH-500 benchmark problems and cached model generations remain governed by their respective upstream licenses and terms.
