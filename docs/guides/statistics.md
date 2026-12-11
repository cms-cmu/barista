---
title: Statistical Analysis Guide
description: Running CMS Combine limits, significance, likelihood scans, GoF, impacts, post-fit plots, and datacard tools via src/stat_analysis.
---

Barista's statistical inference pipeline lives in [`src/stat_analysis/`](../../src/stat_analysis/README.md) and wraps CMS CombinedLimit (`CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0`) in a modular Snakemake workflow ([`src/stat_analysis/combine.smk`](../../src/stat_analysis/combine.smk)) alongside standalone publication plotters and datacard utilities.

## Running `combine.smk`

### Direct Execution

Dry-run first to verify the DAG:

```bash
./run_container snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    -n
```

Run locally or with the LPC Combine HTCondor profile (`software/snakemake/profiles/lpc_combine`):

```bash
# Local execution
./run_container snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    --cores 4

# FNAL LPC with HTCondor submission for Combine rules
snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    --profile software/snakemake/profiles/lpc_combine
```

### Modular Inclusion

Import `combine.smk` into an analysis Snakefile (such as `coffea4bees/workflows/Snakefile_PhaseF_2_stats.smk`):

```python
module combine:
    snakefile: "src/stat_analysis/combine.smk"
    config: config

use rule workspace from combine with:
    input: "path/to/datacard.txt"
    output: "path/to/workspace.root"
```

### Configuration Keys

| Key | Default | Description |
|---|---|---|
| `output_path` | `"output/v4_systematics_test/HH4b/"` | Base directory for all Combine outputs |
| `stat_only` | `False` | When `True`, skips Goodness-of-Fit (GoF) and nuisance Impacts |
| `mass` | `"125"` | Higgs mass hypothesis passed to Combine |
| `likelihood_scan_points` | — | Total points in 1D profile likelihood scan |
| `likelihood_scan_split_size` | — | Points per parallel scan chunk |
| `gof_algo` | `"saturated"` | Goodness-of-Fit algorithm |
| `num_toy_jobs` | — | Number of parallel GoF toy chunks |
| `toys_per_job` | — | Toys generated per chunk |
| `channels` | `{}` | Mapping of channel name to `signallabel`, `othersignal`, `signal`, and `metadata` |

> **Agents:** `combine.smk` resolves the Combine Apptainer image automatically (`/cvmfs/unpacked.cern.ch/...` when CVMFS is present). Always run Combine workflows on `cmslpc`, never on a local laptop.

---

## Summary Reports

Generate an HTML (and optional Markdown) summary across channels from a `stat_analysis` output directory:

```bash
./run_container python src/stat_analysis/stat_summary.py path/to/stat_dir \
    -o path/to/stat_dir/summary.html \
    --md path/to/stat_dir/summary.md \
    --label "Run2"
```

For multi-rebin studies across rebin subdirectories:

```bash
./run_container python src/stat_analysis/stat_summary_multi_rebin.py \
    -d path/to/master_stat_dir \
    -o path/to/master_stat_dir/summary.html \
    --md path/to/master_stat_dir/summary.md
```

---

## Standalone Plotters (`src/stat_analysis/plots/`)

All plotters run inside `./run_container combine python ...` with no `law` dependency:

- `plot_limits.py` — Brazil-band upper limit plot from Combine limit JSON
- `plot_limit_points.py` — Summary limit comparison points across channels, eras, or categories
- `plot_scan.py` — 1D profile likelihood scan (`--obs`, `--exp`, `--others`, `-o`)
- `plot_scan_2d.py` — 2D likelihood contour scan (`--poi1`, `--poi2`, `-i`, `-o`)
- `plot_impacts.py` — Nuisance impacts and pulls (`-i impacts.json -o impacts.pdf`)
- `plot_gof.py` — Goodness-of-Fit toy distribution and empirical $p$-value (`-o`, `--algo`, `--mass`)
- `plot_correlation.py` — Post-fit nuisance correlation matrix heatmap (`-i fitDiagnostics.root -o corr.pdf --fit fit_s`)
- `plot_s_over_b.py` — Post-fit $S/\sqrt{B}$ (or $S/B$) summary (`-i fitDiagnostics.root -o sob.pdf`)
- `make_postfit_plot.py` — Pre-fit / post-fit distribution plotter

---

## Datacard Tools (`src/stat_analysis/tools/`)

| Script | Purpose | Example |
|---|---|---|
| `prettify_datacard.py` | Align datacard columns | `python src/stat_analysis/tools/prettify_datacard.py card.txt -o card_clean.txt` |
| `yield_table.py` | Print Markdown/LaTeX yield table | `python src/stat_analysis/tools/yield_table.py card.txt --table-fmt github` |
| `bundle_datacard.py` | Copy datacard + ROOT shapes to self-contained dir | `python src/stat_analysis/tools/bundle_datacard.py card.txt bundled/` |
| `remove_empty_processes.py` | Prune zero/negligible processes | `python src/stat_analysis/tools/remove_empty_processes.py card.txt -t 0.0 -o pruned.txt` |
| `rename_parameters.py` | Rename nuisances in datacard and shapes | `python src/stat_analysis/tools/rename_parameters.py card.txt old=new -o renamed.txt` |
| `extract_fit_result.py` | Export `fit_s`/`fit_b` values and covariance to JSON | `python src/stat_analysis/tools/extract_fit_result.py fitDiagnostics.root fit_s -o fit.json` |

Interactive browser viewers for datacards and covariance JSONs are in `src/stat_analysis/tools/web/view_datacard.html` and `src/stat_analysis/tools/web/view_cov_json.html`.
