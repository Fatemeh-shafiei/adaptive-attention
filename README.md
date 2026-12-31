# Adaptive Attention — Phase 1

This repository contains the Phase 1 implementations and measurements for selecting between Full Attention and Local Attention based on input length and execution constraints. The project uses `EleutherAI/pythia-70m` on CPU and WikiText-2 raw validation. Phase 1 measures fixed attention modes; the runtime mode selector belongs to Phase 2.

## Project contents

| Path | Description |
|---|---|
| `notebooks/phase1_experiments.ipynb` | Colab notebook with model setup, Full and Local implementations, correctness checks, PPL evaluation, benchmarking, and Stage 11 analysis |
| `results/phase1/csv/correctness_results.csv` | Expanded correctness checks and numerical errors |
| `results/phase1/csv/ppl_results.csv` | Full and Local PPL results, eligibility, and result provenance |
| `results/phase1/csv/benchmark_raw.csv` | One warm-up and five measured timing rows per configuration |
| `results/phase1/csv/benchmark_summary.csv` | Median latency, P95 latency, and Peak RSS for 20 configurations |
| `results/phase1/figures/` | SVG figures for notebook viewing and PDF figures used in the report |
| `report/Report.tex` | Persian XeLaTeX report source |
| `report/Report.pdf` | Compiled final report |

## Run the experiments

1. Open `notebooks/phase1_experiments.ipynb` in Google Colab using its **Open in Colab** badge.
2. Select a CPU runtime. Stage 1 records the host and library versions used by that session.
3. Run the notebook from top to bottom. The notebook downloads the model and dataset, runs Stages 1–10, and writes the CSV files under `results/phase1/csv/`.
4. Stage 11 reads the saved CSVs only. It does not load or run the model. It validates result coverage, displays four figures, and saves them under `results/phase1/figures/`.

The recorded run used Python 3.13.18, PyTorch 2.14.1+cpu, Transformers 5.24.1, two CPU threads, and 12.67 GiB of host RAM. Results can vary across machines and runtime sessions. The notebook records the environment again when it runs.

## Experiment configuration

- Model: `EleutherAI/pythia-70m` (`GPTNeoXForCausalLM`, 70,426,624 parameters)
- Dataset: `Salesforce/wikitext`, `wikitext-2-raw-v1`, validation split
- Input lengths: 128, 256, 512, and 1024 tokens
- Local windows: 64, 128, 256, and 512 tokens
- Block-wise Local query block: 64 positions
- Correctness tolerance: `rtol=1e-3`, `atol=1e-4`
- Benchmark: one warm-up and five measured forwards per configuration

The Reference Local implementation builds the full score matrix and is used for correctness checks only. The Block-wise implementation computes the required key ranges and is the Local backend used for PPL and timing measurements. When `W >= L`, Local attention covers all available earlier tokens and is mathematically equivalent to Full.

## Read the results

PPL uses all 251,171 predictable validation tokens, aggregated as `exp(total NLL / target count)`. Windows advance by `L-1`, so each target is counted once and the first target in each later window has one token of context. This boundary-context choice is documented in the report.

No measured Local configuration with `W < L` met the 5% PPL-increase limit. The `W >= L` rows are equivalent to Full; one representative full-validation equivalence case was computed and the other equivalent rows reuse Full PPL. The CSV records this provenance. The report also discusses the trade-off between PPL, latency, and Peak RSS.

## Report

The report is written in Persian with XeLaTeX to preserve right-to-left text and mixed English terms. It uses the bundled Vazirmatn v33.003 font files in `report/fonts/`, so the report does not depend on fonts installed on the host. The font license is included beside the font files. The compiled PDF is `report/Report.pdf`; its source is `report/Report.tex`. To rebuild it from the repository root:

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error Report.tex
```

The report includes the measured tables and figures. Long implementation code remains in the notebook.
