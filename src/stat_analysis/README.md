# `src/stat_analysis` — Statistical Analysis & CMS Combine Workflow

Central Snakemake workflow ([`combine.smk`](combine.smk)), signal models, standalone plotters, and datacard utilities for CMS CombinedLimit (`CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0`).

## Running `combine.smk`

### Direct Execution

```bash
# Dry-run
./run_container snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    -n

# Local execution
./run_container snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    --cores 4

# FNAL LPC with HTCondor submission
snakemake \
    --snakefile src/stat_analysis/combine.smk \
    --configfile path/to/your_config.yml \
    --profile software/snakemake/profiles/lpc_combine
```

### Modular Inclusion

```python
module combine:
    snakefile: "src/stat_analysis/combine.smk"
    config: config

use rule workspace from combine with:
    input: "path/to/datacard.txt"
    output: "path/to/workspace.root"
```

### Key Configuration Parameters

- `output_path` (default `"output/v4_systematics_test/HH4b/"`): base output directory
- `stat_only` (default `False`): skip Goodness-of-Fit (`gof_*`) and nuisance Impacts (`impacts_*`) rules
- `mass` (default `"125"`): Higgs mass hypothesis
- `likelihood_scan_points`, `likelihood_scan_split_size`: 1D profile likelihood scan grid and chunking
- `gof_algo` (default `"saturated"`), `num_toy_jobs`, `toys_per_job`: GoF toy configuration
- `channels`: dict mapping channel names to `signallabel`, `othersignal`, `signal`, and `metadata`

### Rule Parallelization

- **Fit Diagnostics**: split into parallel `fit_diagnostics_bonly` and `fit_diagnostics_sb` rules.
- **Impacts**: split into `impacts_initial_fit`, parallel `impacts_do_fits`, and local `impacts_collect` (plus `split_impacts`).
- **Likelihood scans & GoF**: chunked via `likelihood_scan_chunk` and `gof_toys_chunk`.

## Summary Scripts

- [`stat_summary.py`](stat_summary.py): generates HTML and optional Markdown (`--md`) summaries across channel subdirectories (`stat_dir -o summary.html`).
- [`stat_summary_multi_rebin.py`](stat_summary_multi_rebin.py): aggregates summaries across rebin subdirectories (`-d master_dir -o summary.html --unblind`).

## Physics Models (`models/`)

- [`models/hh_model.py`](models/hh_model.py): HH signal parameterization model
- [`models/hh_model_NNLOFix_13p6.py`](models/hh_model_NNLOFix_13p6.py): 13.6 TeV NNLO-corrected HH signal model

## Standalone Plotters (`plots/`)

Run inside the Combine container (`./run_container combine python ...`):

- [`plots/plot_impacts.py`](plots/plot_impacts.py): nuisance impacts and pulls with tight page PNG export
- [`plots/plot_scan.py`](plots/plot_scan.py): 1D profile likelihood scans (`--obs`, `--exp`, `--others`, `-o`)
- [`plots/plot_scan_2d.py`](plots/plot_scan_2d.py): 2D likelihood contour scans (`--poi1`, `--poi2`, `-i`, `-o`)
- [`plots/plot_limits.py`](plots/plot_limits.py): Brazil-band upper limits from Combine JSON
- [`plots/plot_limit_points.py`](plots/plot_limit_points.py): limit comparison points across channels/eras
- [`plots/plot_gof.py`](plots/plot_gof.py): GoF toy distribution and empirical $p$-value
- [`plots/plot_s_over_b.py`](plots/plot_s_over_b.py): post-fit $S/\sqrt{B}$ (or $S/B$) summary
- [`plots/plot_correlation.py`](plots/plot_correlation.py): post-fit nuisance correlation matrix heatmap
- [`plots/make_postfit_plot.py`](plots/make_postfit_plot.py): pre-fit / post-fit distribution plotter

## Datacard Tools (`tools/`)

- [`tools/prettify_datacard.py`](tools/prettify_datacard.py): align datacard columns
- [`tools/yield_table.py`](tools/yield_table.py): generate Markdown, grid, or LaTeX yield tables
- [`tools/bundle_datacard.py`](tools/bundle_datacard.py): copy a datacard and its ROOT shapes into a self-contained directory
- [`tools/remove_empty_processes.py`](tools/remove_empty_processes.py): prune zero/negligible processes
- [`tools/rename_parameters.py`](tools/rename_parameters.py): rename nuisance parameters in datacards and shape files
- [`tools/extract_fit_result.py`](tools/extract_fit_result.py): export `RooFitResult` / `RooWorkspace` values and covariance to JSON
- [`tools/web/view_datacard.html`](tools/web/view_datacard.html) and [`tools/web/view_cov_json.html`](tools/web/view_cov_json.html): interactive browser viewers

## Rule Graph

![Rule Graph](rulegraph.png)
