# Generic Classifier Training Workflow

A single Snakemake workflow ([`Snakefile`](Snakefile)) for training, evaluating, and analyzing HCR classifiers (FvT, SvB, MvD). Each model is described by a `workflow_config.yml` file — no edits to the Snakefile needed.

For CLI details, task protocols, and backend profiles, see [the Classifier Guide](../../../docs/guides/classifier.md).

## DAG

```text
train ──► yields       (local, HTML/JSON event yields & ratios)
      ──► analyze      (CPU, HCR.LossROC plots & metrics)
      ──► evaluate     (GPU, friend trees; or evaluate_split_wf ─► evaluate_split ─► evaluate_combine)
      ──► plot_inputs_raw      (CPU, optional: plot_inputs: true)
      ──► plot_inputs_dataprep (CPU, optional: plot_inputs: true)
      ──► plot_weights         (CPU, optional: plot_weights: true)
          └──► classifier_gallery (local, HTML gallery of enabled plots)
```

- `analyze`, `yields`, and `evaluate` run in parallel after `train` completes.
- By default (`eval_splits` auto-enabled for non-test runs unless `eval_splits: false`), evaluation is split by year/era and MC (`evaluate_split_wf` → `evaluate_split` → `evaluate_combine`) and merged into `<output>/result.json`.

## How to Run

From the `barista/` root directory (inside a `tmux` session for long runs):

```bash
# Dry-run to preview the DAG
./run_container snakemake \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile <path/to/workflow_config.yml> \
    -np

# Run locally (1 core) or with a cluster profile (falcon, bridges2, lxplus_gpu, delta)
./run_container snakemake \
    --profile software/snakemake/profiles/<profile> \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile <path/to/workflow_config.yml> \
    --jobs 5
```

Run a single target (e.g., training only):

```bash
./run_container snakemake \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile <path/to/workflow_config.yml> \
    --cores 1 \
    output/my_model/train.done
```

For the `snkmt` dashboard, add `--logger snkmt` to the Snakemake command and run `pixi run snkmt console` in another terminal.

## Config File Schema

`{eos_base}` and `{label}` placeholders are resolved by the Snakefile in `output_dir`, `model`, `friend`, `train_template`, and `eval_template`:

```yaml
# Paths
eos_base:  "root://cmseos.fnal.gov//store/user/<user>/XX4b/2024_v2"
plot_base: "root://eosuser.cern.ch//eos/user/<u_initial>/<user>/www/HH4b/classifier_plots"

# Workflow settings
classifier_config_paths: coffea4bees   # passed as CLASSIFIER_CONFIG_PATHS to python -m src.classifier.task.main
wfs_base: coffea4bees/classifier/config/workflows/HH4b_2024_v2_lowpt/FvT
                                       # directory containing train.yml, evaluate.yml, and ../common.yml
label: lowpt_FvT                       # identifies this run; used in output paths and plot directories
output_dir: output/{label}/            # where flag files and logs are written

# Optional features
plot_inputs: true   # set to false (or omit) to skip plot_inputs_raw and plot_inputs_dataprep
plot_weights: true  # set to false (or omit) to skip plot_weights event diagnostics

# Model paths — {eos_base} and {label} placeholders are resolved
model:  "{eos_base}/classifier/{label}"
friend: "{eos_base}/friend/{label}"

# Template strings passed to: python -m src.classifier.task.main template "{<template>}" train.yml / evaluate.yml
train_template: "model: {eos_base}/classifier/{label}"
eval_template:  "model: {eos_base}/classifier/{label}, FvT: {eos_base}/friend/{label}"

# Path to classifier inputs JSON (needed when plot_inputs: true or plot_weights: true)
metadata: "coffea4bees/metadata/datasets/classifier_inputs_lowpt_wlowptJCM.json@@HCR_input_lowpt"
```

When `plot_base` is a local path (not `root://`), plots are written to `{plot_base}/{DATE}_{label}/`; otherwise they are written to `{output_dir}/plots/`.

### Required Keys

| Key | Description |
| --- | --- |
| `eos_base` | Base EOS path for model inputs/outputs |
| `plot_base` | Base path for plots (local path or EOS URL) |
| `label` | Short identifier for this run (used in output paths and plot dirs) |
| `classifier_config_paths` | Value for `CLASSIFIER_CONFIG_PATHS` env var |
| `wfs_base` | Directory with `train.yml`, `evaluate.yml`, and `../common.yml` |
| `output_dir` | Output directory for logs and flag files |
| `model` | Path to model output directory |
| `train_template` | Template string for training |
| `eval_template` | Template string for evaluation |

### Optional Keys

| Key | Default | Description |
| --- | --- | --- |
| `evaluate` | `true` | Set to `false` to skip evaluation |
| `eval_splits` | auto | Split evaluation by year/era + MC (`false` disables) |
| `plot_inputs` | `false` | Whether to run `plot_inputs_raw` and `plot_inputs_dataprep` |
| `plot_weights` | `false` | Whether to run `plot_weights` event weight diagnostics |
| `metadata` | `""` | Classifier inputs JSON path (required when `plot_inputs` or `plot_weights` is `true`) |
| `friend` | `""` | Friend tree path (used in templates and `plot_weights`) |
| `yields_ratio` | `[]` | Ratio expressions passed to `yields_report.py` |
| `train_host` / `eval_host` | `""` | Offload GPU rules to `orchard` or `delta` (with `orchard:` / `delta:` config block) |
| `gpu_gres` / `gpu_qos` / `gpu_mem` / `gpu_partition` | `mps:25` / `light` / `24000` / `work` | Slurm GPU resource overrides for `train` and `evaluate*` |

## Example Configs

- `coffea4bees/classifier/config/workflows/HH4b_2024_v2_lowpt/FvT/workflow_config.yml`
- `coffea4bees/classifier/config/workflows/HH4b_2024_v2_lowpt/SvB/workflow_config.yml`
- `coffea4bees/classifier/config/workflows/HH4b_Run3/MvD/workflow_config.yml`

## Event Weight Diagnostics (`plot_weights`)

The `plot_weights` rule runs `src/classifier/plot_weights.py`, parsing `train.yml` to load FvT friend trees and JCM weights, applying outlier/negative-weight filtering, and producing:

- **`weight_stats.md`:** Check effective sample size $N_{\text{eff}} / N_{\text{raw}}$ where $N_{\text{eff}} = (\sum w)^2 / \sum w^2$ (below 10–20% indicates gradient dominance by a few events), `Min >= 0` (negative weights removed), and `Max < 1.0` (extreme weights clipped).
- **`weights_dist_<label>.png`:** Inspect for heavy right-hand tails or large zero-weight spikes.
- **Kinematic profiles (`profile_pt1_<label>.png`, `profile_pt4_<label>.png`, `profile_njets_<label>.png`):** Verify smooth weight profiles with small error bars across leading jet $p_T$, 4th jet $p_T$, and selected jet count.
