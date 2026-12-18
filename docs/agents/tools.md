---
title: Tool Catalogue
description: Need-to-tool lookup for barista and coffea4bees scripts, workflows, and utilities.
---

Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

Use this page to find the right script before writing a new one. Run analysis commands inside `./run_container` on `cmslpc` (or the target cluster), never locally.

## 1. Plotting

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Render standard analysis plots | `python src/plotting/plots.py` | `-l/--labelNames`, `-o/--outputFolder`, `-m/--metadata`, `--modifiers`, `--only`, `--max-plots`, `-s/--skip`, `-f/--format`, `--signal`, `--year`, `--category` |
| Re-plot from saved plot YAMLs | `python src/plotting/plot_from_yaml.py` | `--input_yaml_files`, `-o/--outputFolder` |
| Build static HTML plot gallery | `python src/plotting/make_gallery.py <plots_dir>` | `--title`, `-m/--metadata`, `--summary`, `--include-prefix`, `--exclude-prefix`, `-o/--output` |
| Plot Combine limits (generic) | `python src/plotting/make_limit_plot.py` | `-i/--input_files`, `-l/--labels`, `-o/--output`, `-x/--x-label`, `--stat-only`, `--rlabel` |
| Export plot YAMLs to HEPData | `python src/plotting/yaml_to_hepdata.py <input_files>` | `-o/--output-dir`, `--comment`, `--reaction`, `--cmenergies` |
| Run coffea4bees standard plots | `python coffea4bees/plots/makePlots.py` | `--thresholds` (uses `src/plotting/plots.py` config) |
| Interactive coffea4bees plotting | `python -i coffea4bees/plots/iPlot.py` | Interactive session (`ROOTPlotTools` / `iPlot_config`) |
| Plot coffea4bees limits & Brazil bands | `python coffea4bees/plots/make_limit_plot.py` | `-i/--input_files`, `-s/--significance_files`, `-l/--labels`, `-o/--output`, `--brazil`, `--era`, `--cms-label`, `--stat-only`, `--xlim` |
| Plot systematic variations (coffea) | `python coffea4bees/plots/make_syst_plots.py` | `-i/--inputfile`, `-d/--datacard`, `-v/--var`, `-s/--signal`, `-m/--metadata`, `-o/--output_dir`, `--xlabel` |
| Plot systematics from Combine ROOT | `python coffea4bees/plots/make_syst_plots_from_combine.py` | `--root-file`, `--hists`, `--folders`, `--outdir`, `--formats`, `--logy`, `--try-cmsstyle` |
| Plot classifier ROC curves | `python coffea4bees/plots/makeRocPlot.py` | Edit script config or run directly |
| Two-stage closure plots & fits | `python coffea4bees/plots/runTwoStageClosure.py` | `--classifier`, `--region`, `--input_file_data3b`, `--input_file_TT`, `--input_file_mix`, `--outputPath`, `--years`, `--rebin` |
| Web-based plot viewer | `python coffea4bees/plots/pourOver.py` | `--port`, `--pregallery`, `--output-dir`, `--new`, `--load`, `--list`, `--label` |
| Plot ensemble variance from YAML | `python coffea4bees/plots/variance_plot_from_yaml.py` | `--input_yaml_files`, `-o/--outputFolder` |

> **Legacy scripts (do not use as a template):** `coffea4bees/plots/makePlotsAN.py`, `makePlotsAN_noFvT.py`, `makePlotsAN_noFvT_muQCD.py`, `makePlotsAN_noSignal.py`, `makePlotsPaper.py`, `makePlotsPaper_NoFvT.py`.

## 2. Histograms

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Core histogram/template classes | `src/hist_tools/` (`hist.py`, `template.py`) | Import `Collection`, `Template`, `Fill`, `Systematic` |
| Quick-inspect `.coffea` keys/axes | `python src/tools/inspect_hists.py <file.coffea>` | Positional `<file.coffea>` |
| Compare two `.coffea` hist files | `python src/tools/compare_coffea_hists.py <file_a> <file_b>` | `-o/--output`, `--txt`, `--label-a`, `--label-b`, `--variables`, `--regions`, `--tags`, `--processes`, `--tolerance`, `--strict` |
| Merge `.coffea` histogram files | `python src/tools/merge_coffea_files.py` | `-f/--files`, `-o/--output` |
| Filter processes in a `.coffea` file | `python src/tools/select_processes_coffea.py <input>` | `-o/--output`, `-p/--processes` |
| Convert `.coffea` hists to JSON | `python src/tools/convert_coffea_to_json.py` | `-i/--input_file`, `--collection`, `-o/--output`, `--histos`, `--select`, `--sum`, `--mapping-config` |
| Convert hist `.coffea` to JSON (+syst) | `python src/tools/convert_hist_to_json.py` | `-i/-f/--input_file`, `-s/--syst_file`, `--histos`, `-o/--output` |
| Convert JSON hists to ROOT | `python src/tools/convert_json_to_root.py` | `-f/--file`, `-o/--output`, `--histos`, `-r/--rebin`, `--rebin-edges`, `--dirs` |

## 3. Cutflows

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Format cutflow tables from `.coffea` | `python src/tools/cutflow_table.py` | `-i/--input`, `-k/--key`, `--list-keys`, `-f/--format`, `-g/--group-by`, `-e/--efficiencies`, `-o/--output`, `--title` |
| Compare two cutflow dumps | `python src/tools/cutflow_compare.py <a> <b>` | `-o/--output`, `--txt`, `--label-a`, `--label-b`, `--tolerance`, `--sections`, `--cuts`, `--strict` |
| Background-closure cutflow table | `python src/tools/cutflow_closure.py <input>` | `-o/--output`, `--txt`, `--data`, `--ttbar`, `--multijet`, `--pseudodata`, `--compare` |
| Check systematic cutflow yields | `python src/tools/cutflow_systematics.py <input_coffea>` | `-v/--variable`, `-t/--tag`, `-r/--region`, `-p/--process`, `--tolerance`, `-k/--known-counts`, `-o/--output-html`, `-y/--output-yml` |
| Compare ttbar MC vs data-driven | `python src/tools/cutflow_ttbar_compare.py <input>` | `-o/--output`, `--txt`, `--mc`, `--estimate`, `--cuts` |
| Verify skim processed all events | `python src/tools/check_event_counts.py` | `-f/-y/--registries`, `-m/--metadata`, `--data-tier`, `-o/--output`, `--allow-errors` |

## 4. Statistics and Combine

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Run Snakemake Combine pipeline | `snakemake -s src/stat_analysis/combine.smk` | `--configfile <cfg.yml>` (uses `src/stat_analysis/helpers.py`) |
| One-page Combine HTML summary | `python src/stat_analysis/stat_summary.py <stat_dir>` | `-o/--output`, `--md`, `--channel`, `--variable`, `--label`, `--blind` |
| Multi-rebin Combine summary | `python src/stat_analysis/stat_summary_multi_rebin.py` | `-d/--dir`, `-o/--output`, `--md`, `--label`, `--unblind` |
| Combine independent expected ULs | `python src/tools/compute_combine_limits.py` | `--values <lim1> <lim2> ...` |
| Build Combine inputs from coffea | `python coffea4bees/stats_analysis/make_combine_inputs.py` | `-f/--file`, `-v/--var`, `-o/--output_dir`, `-r/--rebin`, `--variable_binning`, `-s/--syst_file`, `-b/--bkg_syst_file`, `--blind`, `--stat_only` |
| Run Combine fits/limits/impacts | `bash coffea4bees/stats_analysis/run_combine.sh <dir>` | `--limits`, `--impacts`, `--postfit`, `--systbreakdown`, `--unblind`, `--gof` |
| Run two-stage closure (stats) | `python coffea4bees/stats_analysis/runTwoStageClosure.py` | `--classifier`, `--region`, `--var`, `--rebin`, `--variable_binning`, `--outputPath`, `--years`, `--maxBasis` |
| Fit bias study on data | `python coffea4bees/stats_analysis/runFitBiasData.py` | `--classifier`, `--region`, `--input_file`, `--var`, `--rebin`, `--outputPath`, `--bkg_syst_file` |
| Closure summary HTML (Stage F2) | `python coffea4bees/stats_analysis/make_closure_summary_html.py` | `-s/--summary`, `--summary-sr`, `--summary-sb`, `-d/--output_dir`, `-o/--output`, `-r/--region`, `-c/--classifier` |

## 5. Datasets and Luminosity

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Convert runner output to dataset YAML | `python src/tools/make_dataset_yml.py` | `-i/--input`, `-o/--output`, `-n/--name` |
| Query DAS for dataset file info | `python src/tools/get_das_info.py` | `-d/--datasets`, `-o/--output_path` |
| Merge dataset YAML registries | `python src/tools/merge_yaml_datasets.py` | `-m/--main_file`, `-f/--files_to_add`, `-a/--add_to_dataset`, `-o/--output_file`, `-n/--new_output_file` |
| Diff JSON vs YAML lumi sections | `python src/tools/check_lumi_sections.py` | `-j/--json_file`, `-y/--yaml_file` |
| Compute lumi with brilcalc | `python src/tools/compute_lumi_processes.py` | `-i/--input`, `-o/--output` |

## 6. b-Tagging

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Compute MC b-tag efficiency maps | `python src/tools/compute_btag_efficiency.py` | `-i/--input`, `-o/--output`, `--corrections`, `--working-points`, `--min-jets`, `--no-plots` |
| Derive/validate b-tag SF calibration | `python src/tools/compute_btagSF_calibration.py` | `-i/--input`, `-o/--output`, `-c/--compute`, `-v/--validate`, `--sf-hist`, `--min-neff`, `--plot-variations`, `--no-plots` |

## 7. Classifiers

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Run classifier CLI (train/eval/analyze) | `CLASSIFIER_CONFIG_PATHS=coffea4bees python -m src.classifier.task.main` | Subcommands: `train`, `evaluate`, `analyze`, `monitor`, `help --all` |
| Run full classifier Snakemake pipeline | `snakemake -s src/classifier/workflow/Snakefile` | Wildcard `{model_dir}` targets (`train.done`, `evaluate.done`); uses `eval_splits.py` |
| Build Stage C training dashboard | `python src/classifier/training_summary.py` | `-m/--models-dir`, `-o/--output`, `-t/--title` |
| Check FvT fit quality gate | `python src/classifier/check_fvt_quality.py` | `--models-dir`, `--max-chi2`, `--metric`, `--output-token`, `--allow-missing` |
| Generate fit-quality HTML report | `python src/classifier/fit_quality_report.py` | `--result`, `--stage`, `--consistency`, `--wf-check`, `--name`, `--out`, `--entries` |
| Summarize loaded training yields | `python src/classifier/yields_report.py` | `--yields`, `--log`, `--ratio`, `-o/--output`, `--json` |

## 8. Configuration

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Validate workflow configs (via roast) | `bin/roast validate <config.yml>` | Checks syntax, duplicate/divergent keys, paths, era mismatches |
| Validate workflow configs directly | `python src/tools/validate_config.py <configs>` | `--ci`, `--all`, `--strict`, `--quiet`, `--json`, `--dump`, `--blame` |
| Load/merge `base:` config layers | `src/tools/config_layering.py` | Library module imported by tools and workflows |

## 9. Monitoring

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Check roast status or monitor loop | `bin/roast status <id>` / `bin/roast monitor` | See [roast-cli.md](../reference/roast-cli.md) |
| Tail running HTCondor job stdout | `python src/tools/condor_monitor.py` | Run on `cmslpc` to tail active Condor jobs |
| Monitor Slurm jobs with progress | `python src/tools/slurm_monitor.py <grep>` | `--progress-pattern`, `--snakemake-log` |
| Monitor parallel Dask runner jobs | `python src/tools/runner_monitor.py` | Polls Dask scheduler progress |
| Interactive workflow TUI console | `python src/tools/barista_console.py` | `snkmt`-style TUI with live Dask progress |

## 10. Production (`bin/roast`)

Full flag details are in [roast-cli.md](../reference/roast-cli.md).

| Subcommand | One-Line Purpose |
|---|---|
| `bin/roast init` | Write `~/.config/roast/config.json` with cluster usernames and EOS paths (`--cmslpc-user`, `--eos-path`, etc.). |
| `bin/roast validate <cfg>` | Preflight-check a workflow YAML before creating a roast. |
| `bin/roast new --config <cfg>` | Capture git SHAs and merged config into `roasts/<id>/roast.json`. |
| `bin/roast checkout <id> --host <h>` | Create an isolated checkout on `<h>` at the pinned SHAs. |
| `bin/roast submit <id> --step <s>` | Run Snakemake step `<s>` detached in tmux (pass `-n` for dry-run). |
| `bin/roast resume <id> --step <s>` | Resume an interrupted step on its host. |
| `bin/roast status <id>` / `monitor` | Show step states or run the live monitor loop. |
| `bin/roast log <id>` / `attach <id>` | Print step logs or attach to the remote tmux session. |
| `bin/roast pull <id>` / `pourover <id>` | Sync outputs locally or open `pourOver.py` on roast plots. |
| `bin/roast publish <id>` / `archive <id>` | Publish CERNBox index/notes (+ Synthesis slide deck) or archive outputs to EOS. |
| `bin/roast clean <id>` / `rm <id>` | Remove remote checkouts or delete a roast entry. |

**Synthesis slide deck (`src/tools/roast_synthesis.py`):** `bin/roast publish` automatically resolves `coffea4bees/workflows/config/synthesis_<analysis>.json` (or `--synthesis <path>`) against published `.png`/`.svg` files under `output/`, embeds an inline **Synthesis** carousel in `index.html`, and uploads standalone `synthesis.html` (with Print/PDF and side-by-side workflow **Compare ⇄**) plus `synthesis.json`.
- **To add or change Synthesis plots:** edit `coffea4bees/workflows/config/synthesis_<analysis>.json` (keep each slide's `id` stable so cross-roast comparison aligns slides; use `*` for single-segment wildcards and `**` for recursive paths; missing phases are skipped automatically), then refresh an existing published roast with `bin/roast publish <id> --docs-only`.

## 11. Data Movement

| Need | Tool / Entry Point | Key Flags |
|---|---|---|
| Copy outputs to CERNBox | `bash src/tools/copy_files_to_cernbox.sh -s <src> -d <dst>` | `-f <folder_regex>`, `-F <file_regex>`, `-t` (tar), `-j <jobs>` (default `/eos/user/<u_initial>/<user>/`) |
| Replicate FNAL EOS to CMU EOS | `python src/tools/replicate_to_cmsdata.py` | `--era`, `--output-dir`, `--no-companions`, `--submit`, `--proxy`, `--force`, `--workers`, `--dry-run` |

## 12. GPU Remote Execution

| Cluster | Tools (`software/`) | Role |
|---|---|---|
| CMU ORCHARD | `orchard/remote_train.py`, `batch_runner.py`, `stage_data.py`, `submit.sh`, `train.sbatch` | Launch classifier trainings remotely from Snakemake, stage data to local disk, pack multi-task GPU runs. |
| NCSA Delta | `delta/remote.py`, `agent.py`, `spool.py`, `train.sbatch` | Snakemake driver submits jobs via EOS spool (`spool.py`); `agent.py` pulls and submits Slurm jobs on Delta. |
| NRP Nautilus / GCP GKE | `kubernetes/nautilus_submit.py`, `nautilus_status.py`, `nautilus_cancel.py`, `gcp_setup.yaml` | Snakemake `cluster-generic` submit/status/cancel wrappers for Kubernetes pods (`bin/roast new --nautilus` or `--gcp`). |
