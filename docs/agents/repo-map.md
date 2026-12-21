---
title: Repository Map
description: Directory layout, src/ subpackages, configs and outputs, CI pipelines, and run flow for barista and its subprojects.
---

Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

`barista` is the shared CMS analysis framework (`src/`, `runner.py`, `run_container`, `bin/roast`). Analysis-specific code lives in untracked subproject checkouts at `coffea4bees/` and `bbreww/`.

## Top-Level Layout

| Path | Role |
|---|---|
| `runner.py` | Main Coffea processor entrypoint (`src/runner/cli.py` parses `-p`, `-c`, `-m`, `-y`, `-d`, `--dask`, `--condor`, `--slurm`, `--skimming`, `--test`) |
| `run_container` | Apptainer wrapper; selects Coffea, `dev`, `combine`, `classifier`, or `brilcalc` images, binds `proxy/x509_proxy`, or dispatches `pixi` (`snakemake`) |
| `bin/roast` | Wrapper executing `src/tools/roast.py` for pinned, reproducible multi-phase production runs (`validate`, `new`, `checkout`, `submit`, `status`, `monitor`, `pull`, `publish`, `archive`) |
| `pixi.toml` | Pixi environments: `default` (Snakemake + Slurm/HTCondor/XRootD), `dev`, `hepdata`, `ci`, `nautilus`, and `docs` (`docs-dev`, `docs-build`, `docs-preview`) |
| `roasts/` | Tracked production roast directories (`roasts/<id>/`) holding captured configs, provenance metadata, and generated step scripts |
| `docs/` | Source Markdown documentation (`getting-started/`, `concepts/`, `guides/`, `reference/`, `software/`, `prod/`, `agents/`) |
| `docs-site/` | Astro + Starlight site renderer; `scripts/sync-content.mjs` syncs `../docs/`, `AGENTS.md`, and READMEs into `dist/` |
| `src/` | Core analysis-independent Python framework (see below) |
| `software/` | Cluster and container infrastructure (see subdirs below) |
| `.gitlab-ci.yml` | Root GitLab CI pipeline (image build, code tests, child subproject pipelines, Astro docs `validation` and `pages`) |
| `.claude/skills/` | Shared agent skills (`mr-summary`, `session-summary`, `test-barista`, `test-coffea4bees`) |
| `.agents/skills` | Symlink to `../.claude/skills` so both Antigravity and Claude Code load the same skills |
| `AGENTS.md`, `CLAUDE.md` | Canonical repository rules (`CLAUDE.md` is a 1-line `@AGENTS.md` shim) |

### `software/` Subdirectories

| Path | Contents |
|---|---|
| `software/bin/` | Host wrappers (such as `apptainer` `cvmfsexec` wrapper for NCSA Delta) |
| `software/combine/` | `apptainer_env.sh` sourced inside the CMS Combine container |
| `software/conda/` | Legacy `environment.yml` (prefer `run_container` or `pixi.toml`) |
| `software/condor/` | `submit_classifier_lxplus.sh` for HTCondor GPU jobs on `lxplus` |
| `software/corenet_ref.txt` | Pinned `cms-cmu/CoReNet` commit SHA auto-fetched into `.corenet/<ref>/src` by `run_container`, `bin/roast`, and CI |
| `software/delta/` | NCSA Delta EOS-spool agent (`agent.py`, `agent.sh`), `env.sh`, `remote.py`, `spool.py`, `train.sbatch` |
| `software/dockerfiles/` | Container recipes (`Dockerfile_analysis*`, `ml/Dockerfile.ml`) and `stages_build.yml` |
| `software/kubernetes/` | Nautilus / GCP GKE Job scripts (`nautilus_submit.py`, `nautilus_status.py`, `nautilus_cancel.py`) and manifests (`gcp_setup.yaml`) |
| `software/orchard/` | CMU ORCHARD remote training driver (`remote_train.py`), Slurm scripts, MPS `batch_runner.py`, staging |
| `software/slurm/` | Falcon Slurm wrappers (`sbatch`, `squeue`, `scancel`), `dask-worker-python`, `open-dask-tunnel.sh` |
| `software/snakemake/` | Snakemake `profiles/` (`lpc`, `lpc_combine`, `lpc_gpu`, `lxplus`, `lxplus_gpu`, `falcon`, `bridges2`, `delta`, `nautilus`, `gcp`, `rogue`, `ci`, `default`) and `scripts/` (`submit_wrapper.py`, `status_wrapper.py`, `lxplus_condor_submit.py`) |

## `src/` Subpackages

Top-level modules: `src/aktools.py` (Awkward helpers), `src/compat.py` (Coffea `0.7.x` / `2025.x` compatibility), `src/typetools.py` (runtime type checks).

| Subpackage | Key Modules & Role |
|---|---|
| `src/classifier/` | PyTorch ML training, evaluation, and quality checks (`task/`, `ml/`, `nn/`, `monitor/`, `workflow/`, `training_summary.py`, `check_fvt_quality.py`) |
| `src/config/` | Config parsing, validation, and patching (`ConfigManager` in `_manager.py`, `parsers.py`, `_protocol.py`) |
| `src/dask_tools/` | Dask delayed wrappers, distributed histograms, and awkward helpers (`delayed.py`, `functions.py`, `hist.py`, `awkward/`) |
| `src/data/` | Physics scale factors and corrections (`Btag/`, `JEC/`, `Muon/`, `PU/`, `puId/`, `goldenJSON/`) |
| `src/data_formats/` | ROOT (`root/` `TreeReader`/`TreeWriter`), Awkward (`awkward/`), and NumPy (`numpy/`) I/O utilities |
| `src/friendtrees/` | Friend tree schema and merging (`FriendTreeSchema.py`, `dump_friend.py`, `merge_friend_meta.py`) |
| `src/hist_tools/` | Histogram construction, merging, and templates (`hist.py`, `template.py`, `object/`) |
| `src/math_tools/` | Numba JIT, statistics, quantile regression, and partitioning (`jit.py`, `statistics.py`, `quantile_regression.py`, `partition.py`, `random.py`) |
| `src/physics/` | Physics objects, selections, weights, and `corrections.yml` (`event_selection.py`, `event_weights.py`, `common.py`, `objects/`, `dihiggs/`) |
| `src/plotting/` | Matplotlib plotting, limit plots, galleries, and HEPData export (`plots.py`, `plot_from_yaml.py`, `make_limit_plot.py`, `make_gallery.py`, `yaml_to_hepdata.py`) |
| `src/runner/` | Modular backend for `runner.py` (`cli.py`, `cluster.py`, `dataset.py`, `env.py`, `orchestrator.py`, `logging.py`) |
| `src/scripts/` | Shell helpers (`common.sh`, `classifier-friendtree.sh`, `skimmer-basic-test.sh`) and memory wrappers (`memory/`) |
| `src/skimmer/` | `picoAOD` skimming and validation (`picoaod.py`, `cutflow.py`, `mc_dataset_validation.py`, `mc_weight_outliers.py`) |
| `src/stat_analysis/` | CMS Combine Snakemake workflow and summaries (`combine.smk`, `stat_summary.py`, `stat_summary_multi_rebin.py`, `helpers.py`, `models/`, `tools/`) |
| `src/storage/` | Local and EOS/XRootD filesystem abstractions (`eos.py`: `EOS`, `EOSError`) |
| `src/system/` | Deprecated compatibility shim forwarding `eos.py` to `src/storage/` |
| `src/tests/` | Unit test suite (`run_unit_tests.py`, `roast.py`, `eos_error.py`, `stat_analysis.py`, `test_*.py`) |
| `src/tools/` | CLI tools (`roast.py`, `roast_synthesis.py`, `generate_subprojects_ci.py`, `validate_config.py`, `config_layering.py`, `condor_monitor.py`, `slurm_monitor.py`, `merge_coffea_files.py`, `make_dataset_yml.py`, `get_das_info.py`) |
| `src/utils/` | Generic helpers (`addhash.py`, `argparser.py`, `fix_eos.py`, `json.py`, `regex.py`, `string.py`, `wrapper.py`) |
| `src/workflows/` | Core CI Snakemake files (`Snakefile_testCI`, `gitlab-CI/`) |

## Configs, Metadata, Outputs, and Proxies

- **Grid proxy:** `proxy/x509_proxy`. `run_container` binds it into containers and sets `X509_USER_PROXY`; CI generates it in `voms_proxy`.
- **Roast records:** `roasts/<id>/` stores `config.yml`, `roast.json` (pinned SHAs, validation status, upstream inputs), and generated `run_<step>.sh` scripts.
- **Framework corrections:** `src/physics/corrections.yml` and `src/data/`.
- **Analysis configs and metadata (`coffea4bees/`):**
  - Processor configs: `coffea4bees/analysis/metadata/`
  - Datasets, triggers, lumis, friends, weights: `coffea4bees/metadata/` (`datasets/`, `datasets_ci/`, `friends/`, `weights/`, `triggers_HH4b.yml`, `luminosities_HH4b.yml`)
  - Plot configs: `coffea4bees/plots/metadata/`
  - Statistical metadata and datacard inputs: `coffea4bees/stats_analysis/metadata/`
  - Production Snakemake configs: `coffea4bees/workflows/config/`
- **Local outputs:** `output/` (default `--output-path` in `runner.py` and Snakefiles; gitignored).

## CI Layout

- `.gitlab-ci.yml` defines stages `build` -> `setup` -> `code` -> `workflows` -> `deploy` -> `validation` -> `pages`.
- It includes `software/dockerfiles/stages_build.yml` (container image builds) and `src/workflows/gitlab-CI/stages_code.yml` (`code_roast_barista`, `code_eos_error_barista`, `unit_tests_barista`, `code_stat_analysis_combine`, `code_snakemake_dryrun_combine`).
- `src/workflows/gitlab-CI/stages_proxy.yml` defines the `voms_proxy` template for Grid proxy setup.
- `generate_subprojects_ci` runs `python3 src/tools/generate_subprojects_ci.py`, resolves matching remote branches for `coffea4bees` and `bbreww` (falling back to `master`), and emits `coffea4bees-ci.yml`, `bbreww-ci.yml`, and `subprojects-ci.yml`.
- `coffea4bees_pipeline` and `bbreww_pipeline` trigger those generated files as decoupled downstream child pipelines.
- `validation` (on MRs) and `pages` (on `master`/`main` pushes or `RUN_PAGES=true`) build `docs-site` with Node 24.

## How a Run Flows

1. **Interactive / single step:** `./run_container python runner.py -p <processor.py> -c <config.yml> -m <metadata/> -y <year> -d <datasets> -op <output_path>` runs a Coffea processor (in `coffea4bees/analysis/processors/`) over datasets and friend trees to produce `.coffea` histograms (or skimmed `picoAOD`s with `--skimming`).
2. **Plotting:** Scripts in `coffea4bees/plots/` (such as `makePlots.py` or `plot_from_yaml.py`) read `.coffea` histograms and `coffea4bees/plots/metadata/` YAMLs to render comparison and validation plots.
3. **Statistical analysis:** `coffea4bees/workflows/Snakefile_PhaseF_2_stats.smk` (and `src/stat_analysis/combine.smk`) converts histograms to JSON/ROOT, builds Combine datacards, and runs limits/scans inside `./run_container combine`.
4. **Production orchestration:** `bin/roast` pins `barista` and `coffea4bees` SHAs into `roasts/<id>/roast.json`, checks out matching remote trees, and submits Snakemake phase workflows (`Snakefile_PhaseA.smk` skims/trigger weights -> `Snakefile_PhaseB.smk` JCM/friends -> `Snakefile_PhaseC.smk` FvT train/eval/closure -> `Snakefile_PhaseD.smk` SvB train/eval -> `Snakefile_PhaseF.smk` final analysis and Combine stats).

## `bbreww/` (Read-Only Survey)

`bbreww/` is a sibling analysis subproject cloned inside `barista/` for the bbWW analysis. Top-level directories:

- `bbreww/analysis/` — bbWW processors, selections, and analysis configs
- `bbreww/archive/` — older or retired scripts and configs
- `bbreww/classifier/` — ML classifier configs and training/evaluation helpers
- `bbreww/metadata/` — dataset lists, triggers, luminosities, and friend/weight metadata
- `bbreww/plots/` — plotting scripts and YAML plot configs
- `bbreww/scripts/` — utility run and test scripts
- `bbreww/skimmer/` — skimming configs and helpers
- `bbreww/stats_analysis/` — Combine datacard and statistical analysis tools
- `bbreww/tests/` — unit and integration tests
- `bbreww/workflows/` — Snakemake and CI workflows (`workflows/Snakemake_CI`)
