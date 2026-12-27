---
title: Classifier Guide
description: Training, evaluating, and diagnosing CoReNet (FvT, SvB, MvD) neural network classifiers with Snakemake and the modular task CLI.
---

The `src/classifier/` package provides a PyTorch-based machine learning framework for training, evaluating, and diagnosing neural network classifiers across CMS HH4b and ttHbb analyses.

> **Agents:** Never train FvT on the Signal Region (SR); FvT is strictly trained in the Sideband (SB) to preserve blinding. All classifier Snakemake workflows and dry-runs should run on the target cluster (`cmslpc`, `falcon`, `bridges2`, `lxplus`, `delta`) rather than locally.

## Classifier Tasks (CoReNet / FvT / SvB / MvD)

The neural network architecture is **[CoReNet](https://github.com/cms-cmu/CoReNet)** (Combinatorial Residual Network), pulled from the pinned commit in `software/corenet_ref.txt` (or a local `./CoReNet` clone if present) and wrapped by `src/classifier/ml/models/HCR.py` (`_CoReNetNetwork`, `resolve_corenet_spec`, ONNX export via `corenet.export`). Event topologies and hyperparameters are declared in YAML under `coffea4bees/classifier/config/corenet/` (`HH4b.yml`, `HH4b_lowpt.yml`, `HH4b_boosted.yml`) and passed via `--network`.

Analysis-specific dataset definitions, model configurations, and workflows live in `coffea4bees/classifier/` and are discovered at runtime via the `CLASSIFIER_CONFIG_PATHS` environment variable (e.g., `CLASSIFIER_CONFIG_PATHS=coffea4bees`), which merges `src/classifier/config/` and `coffea4bees/classifier/config/`.

> **Note:** Existing task module names (`HCR.FvT.*`, `HCR.SvB.*`, `HCR.MvD.*`) and friend-tree keys (`@@HCR_input`) retain the `HCR` prefix as internal namespaces for config/dataset compatibility.

| Task | Purpose | Typical Config Path (`coffea4bees/classifier/config/workflows/`) |
| --- | --- | --- |
| **FvT** | Four-tag vs. Three-tag background reweighting (trained exclusively in SB) | `HH4b_2024_v2/FvT_corenet/`, `HH4b_2024_v2_lowpt/`, `HH4b_Run3/FvT_corenet/`, `ttHbb_Run2/` |
| **SvB** | Signal vs. Background discriminant (uses FvT friend trees for data) | `HH4b_2024_v2/SvB_corenet/`, `HH4b_2024_v2_lowpt/`, `HH4b_Run3/SvB_corenet/`, `ttHbb_Run2/` |
| **MvD** | Mixed vs. Data discriminant (Run 3 mixed-data background modeling) | `HH4b_Run3/MvD/` |

### CoReNet Configuration Flags

Pass these options to the model task (`HCR.*.Train`) in `train.yml`:

- **`--network file:##coffea4bees/classifier/config/corenet/<channel>.yml`**: Required CoReNet event description (`objects`, `hypotheses`, `outputs`, `combine`, `training`). `event:` and `labels:` are injected automatically from `InputBranch.feature_ancillary` and `MultiClass.trainable_labels`, and extra per-jet features from `InputBranch.feature_CanJet` / `feature_NotCanJet` are propagated automatically.
- **`--inputs "{b: CanJet, other: NotCanJet}"`**: Maps CoReNet role names to batch keys (default shown).
- **`--architecture "{n_features: 8, attention: true, use_attention_gate: false, use_kv_proj: false}"`**: Optional overrides mapped onto CoReNet `training.*` fields (`features`, `attention_gate`, `kv_projection`, and stripping `context` when `attention: false`).
- **`--layer-norm`** *(opt-in, default `False`; `HCRArch.layer_norm`)*: Enables CoReNet's native `training.layer_norm: true` (`LAYERNORM-FAST`) mode (requires `--network`). Skims input embedder statistics strictly on the training Sideband (SB), permanently freezes input embedder and `F <= 2` attention-score `GhostBatchNorm1d` layers (`_n_ghost = 0`), and uses native direct `dim=1` `ChannelLayerNorm` on hidden layers (`F > 2`, CUDA-Graph and ONNX-export safe).

Trained CoReNet models are exported to **ONNX + sidecar JSON** (`Final_onnx` output stage) and evaluated on CPU inside Coffea processors via `CoReNetEnsemble` (`coffea4bees/analysis/helpers/classifier/CoReNet.py`, pure NumPy + `onnxruntime`).

## Running with Snakemake

The unified workflow [`src/classifier/workflow/Snakefile`](../../src/classifier/workflow/Snakefile) runs training, yields reporting, evaluation, ROC/loss analysis, and optional diagnostic plotting from a single `workflow_config.yml`.

### Workflow DAG

```text
train ──► yields       (local, HTML/JSON event yields & ratios)
      ──► analyze      (CPU, LossROC plots & metrics)
      ──► evaluate     (GPU, friend trees; or evaluate_split_wf ─► evaluate_split ─► evaluate_combine)
      ──► plot_inputs_raw      (CPU, optional: plot_inputs: true)
      ──► plot_inputs_dataprep (CPU, optional: plot_inputs: true)
      ──► plot_weights         (CPU, optional: plot_weights: true)
          └──► classifier_gallery (local, collects enabled plots)
```

- `analyze`, `yields`, and `evaluate` run in parallel after `train` completes.
- By default (`eval_splits` auto-enabled for non-test runs unless `eval_splits: false`), evaluation is split by year/era and MC (`evaluate_split_wf` → `evaluate_split` → `evaluate_combine`) and summed into `<output>/result.json`.

### K-fold evaluation and `FvT.std`

A model trained with `--kfolds k` is k networks; network `i` is validated on the events with `offset % k == i` (or the `Squares`-hashed offset with `--kfold-seed`) and trained on the rest. In the friend tree, every output (`p_*`, `FvT`, ...) of an event comes from the one network that did **not** train on it. The k networks are evaluated in one pass over the data (`HCRMultiEvaluation`, or `src/classifier/eval_onnx.py` for CoReNet ONNX models); `--no-single-pass` runs one evaluator per fold instead.

The FvT friend tree also has a **`std`** branch: the per-event spread of the FvT weight over the k networks, the sample standard deviation (ddof = 1) of their k FvT values, in the same units as `FvT`. To compute it, every network is run on every event (k times the forward passes, the data are read once; one more float branch). k - 1 of those networks trained on the event, so `std` measures how much the weight depends on the training sample (the networks share (k - 2)/(k - 1) of it): read it as an estimate of the network uncertainty of `FvT`, not a complete one. The model config declares it (`std_outputs = {"FvT": "std"}` in `HCR.FvT.baseline.Eval`); `--no-std` (model option in `evaluate.yml`, read by both evaluators) skips it. It is not computed with `--no-single-pass` or for a single network. The analysis fills `FvT.std` and `FvT.frac_err = std / FvT` (`setFvTVars`) only when the branch exists: friend trees evaluated before it was added give a warning and no `std` / `frac_err` histograms.

### Common Commands

From the `barista/` root directory (inside a `tmux` session for long runs):

```bash
# Dry-run to preview the DAG
./run_container snakemake \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile coffea4bees/classifier/config/workflows/HH4b_2024_v2/SvB/workflow_config.yml \
    -np

# Run locally (1 core)
./run_container snakemake \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile coffea4bees/classifier/config/workflows/HH4b_2024_v2/SvB/workflow_config.yml \
    --cores 1

# Run only a specific target (e.g., training)
./run_container snakemake \
    --snakefile src/classifier/workflow/Snakefile \
    --configfile coffea4bees/classifier/config/workflows/HH4b_2024_v2/SvB/workflow_config.yml \
    --cores 1 \
    output/SvB_nominal/train.done
```

To inspect progress with the `snkmt` dashboard, add `--logger snkmt` to the Snakemake command and run `pixi run snkmt console` in another terminal.

### `workflow_config.yml` Schema

Placeholders `{eos_base}` and `{label}` are expanded by the Snakefile in `output_dir`, `model`, `friend`, `train_template`, and `eval_template`:

```yaml
eos_base: "root://cmseos.fnal.gov//store/user/<user>/XX4b/2024_v2"
plot_base: "root://eosuser.cern.ch//eos/user/<u_initial>/<user>/www/HH4b/Plots"

classifier_config_paths: coffea4bees
wfs_base: coffea4bees/classifier/config/workflows/HH4b_2024_v2/SvB
label: SvB_nominal
output_dir: output/{label}/

plot_inputs: true
plot_weights: false

model: "{eos_base}/classifier/{label}"
friend: "{eos_base}/friend/{label}"
train_template: "model: {eos_base}/classifier/{label}, FvT: {eos_base}/friend/FvT_nominal"
eval_template: "model: {eos_base}/classifier/{label}, SvB: {eos_base}/friend/{label}"
metadata: "coffea4bees/metadata/datasets/classifier_inputs_nominal.json@@HCR_input"
```

- **Required keys:** `eos_base`, `plot_base`, `label`, `classifier_config_paths`, `wfs_base`, `output_dir`, `model`, `train_template`, `eval_template`.
- **Optional keys:** `evaluate` (default `true`), `eval_splits` (auto-enabled unless `false` or `test: true`), `plot_inputs` (default `false`), `plot_weights` (default `false`), `metadata` (required when `plot_inputs` or `plot_weights` is `true`), `friend`, `yields_ratio`, `train_host` / `eval_host` (`orchard` or `delta`), `gpu_gres` / `gpu_qos` / `gpu_mem` / `gpu_partition`.

### Event Weight Diagnostics (`plot_weights`)

When `plot_weights: true`, `rule plot_weights` runs `src/classifier/plot_weights.py` using `train.yml` and the template parameters to apply JCM/FvT weights and outlier filtering:

- **`weight_stats.md`:** Check $N_{\text{eff}} / N_{\text{raw}}$ where $N_{\text{eff}} = (\sum w)^2 / \sum w^2$ (ratios below 10–20% indicate a small fraction of events dominates gradients). Confirm `Min >= 0` (negative weights removed) and `Max < 1.0` (extreme weights clipped).
- **`weights_dist_<label>.png`:** Inspect for heavy right-hand tails or large zero-weight spikes.
- **Kinematic profiles (`profile_pt1_<label>.png`, `profile_pt4_<label>.png`, `profile_njets_<label>.png`):** Verify smooth weight profiles with small statistical error bars across jet $p_T$ and multiplicity.

## GPU Backends

`./run_container snakemake` runs Snakemake via Pixi and auto-detects the host profile when `--profile` is omitted, or you can pass `--profile software/snakemake/profiles/<name>` explicitly.

| Backend | Profile / Config | Execution & Resource Notes |
| --- | --- | --- |
| **Local / Interactive** | `--cores 1` (or `./run_container classifier`) | Runs locally in `barista:classifier_latest`. On Slurm/Condor clusters, `./run_container classifier` without args allocates an interactive GPU session. |
| **CERN lxplus (HTCondor)** | `--profile software/snakemake/profiles/lxplus_gpu` | Auto-selected by `run_container` for classifier Snakefiles. `software/snakemake/scripts/lxplus_condor_submit.py` submits GPU rules (`train`, `evaluate*`) to HTCondor with `--nv`; CPU rules run locally. |
| **CMU Falcon** | `--profile software/snakemake/profiles/falcon` | Uses Slurm + CVMFS unpacked containers. Default GPU resources in `Snakefile` are `gpu_gres: mps:25`, `gpu_qos: light`, `gpu_mem: 24000`. Heavier jobs requiring `mps:50` must also set `gpu_qos: medium` (jobs with `>25` MPS on `light` are cancelled). |
| **PSC Bridges-2** | `--profile software/snakemake/profiles/bridges2` | `run_container snakemake` allocates an interactive `RM-shared` session for the controller, which submits to Slurm. `GPU-shared` caps memory at 22,750 MB/GPU (`mem_mb <= 22000`); `RM-shared` enforces 2,000 MB/core (`mem_mb: 3800` for 2 CPUs). |
| **CMU ORCHARD** | `train_host: orchard` / `eval_host: orchard` | Offloads GPU `train` / `evaluate` to GCP via `software/orchard/remote_train.py` while keeping `analyze`, `yields`, and `evaluate_combine` on the driver host. Supports `orchard: {pack: N, ...}` MPS packing. See [ORCHARD guide](../software/orchard.md). |
| **NCSA Delta** | `--profile software/snakemake/profiles/delta` or `train_host: delta` / `eval_host: delta` | Profile submits directly to Slurm (`gpuA100x4`, `gpuA40x4`, etc.). Alternatively, `train_host: delta` / `eval_host: delta` uses `software/delta/remote.py` to stage requests on an EOS spool for the Delta pull agent (useful around Duo 2FA). See [Delta guide](../software/delta.md). |

> **Agents:** On PSC Bridges-2, never run `voms-proxy-init` directly (worker nodes cannot reach CERN VOMS). Generate `proxy/x509_proxy` on `cmslpc` and sync it.

## Task System & CLI

The classifier CLI is invoked via `python -m src.classifier.task.main` (typically inside `./run_container classifier` or a Snakefile rule).

### Task Protocols

Every run specifies **one main task** (`src/classifier/config/main/<name>.py`, defining `Main.run()`) and any number of **other tasks**:

- **`-dataset`** (`src/classifier/task/dataset.py`, `config/dataset/`): Load training or evaluation datasets.
- **`-model`** (`src/classifier/task/model.py`, `config/model/`): Initialize, train, or evaluate models.
- **`-setting`** (`src/classifier/task/state.py`, `config/setting/`): Configure global settings shared across processes.
- **`-analysis`** (`src/classifier/task/analysis.py`, `config/analysis/`): Run post-processing, ROC/loss plotting, or k-fold merging.
- **Special options:** `-from <file...>`, `-template <fmt> <file...>`, `-flag <flag...>` (e.g., `-flag debug`).

Available main tasks in `src/classifier/config/main/`: `train`, `evaluate`, `analyze`, `help`, `monitor`, `cache`, `expand`, `workflow`, `profiler`, `init`, plus special main tasks `from` and `template`.

### Command-Line & YAML Workflow Syntax

Direct CLI invocation:

```bash
python -m src.classifier.task.main \
    train --device cuda \
    -dataset HCR.SvB.Background --metadata coffea4bees/metadata/datasets/ --norm 3 \
    -dataset HCR.SvB.Signal --metadata coffea4bees/metadata/datasets/ \
    -model HCR.SvB.ggF.baseline.Train \
    -setting IO "output: ./output-{timestamp}/" \
    -flag debug
```

Equivalent YAML workflow file loaded via `template` (recommended):

```yaml
main:
  module: train
  option:
    - --device cuda
flag:
  - debug
dataset:
  - module: HCR.SvB.Background
    option:
      - --metadata coffea4bees/metadata/datasets/
      - --norm 3
  - module: HCR.SvB.Signal
    option:
      - --metadata coffea4bees/metadata/datasets/
model:
  - module: HCR.SvB.ggF.baseline.Train
setting:
  - module: IO
    option:
      - output: "{model}"
```

Run with `template` to substitute `{model}`:

```bash
CLASSIFIER_CONFIG_PATHS=coffea4bees python -m src.classifier.task.main \
    template "{model: ./output/my_model}" path/to/train.yml -from path/to/common.yml
```

Use `expand` and `workflow` main tasks to convert between CLI arguments and YAML workflow files, and `help` to inspect options:

```bash
CLASSIFIER_CONFIG_PATHS=coffea4bees python -m src.classifier.task.main help --all
CLASSIFIER_CONFIG_PATHS=coffea4bees python -m src.classifier.task.main help --all --filter "HCR\.SvB"
```

### `ArgParser` Inheritance & Module Performance

Each task defines an `argparser = ArgParser(...)` (`src/classifier/task/task.py`), which extends `argparse.ArgumentParser` with `remove_argument()`, `condition="<attr>"` for conditional flags, and `defaults` for removed arguments. Parsers stack along the class MRO and populate `self.opts` before `__init__()`.

> **Agents:** Do not import heavy modules (`torch`, `numpy`, `pandas`, `src.classifier.ml`) at top level in `classifier/config/` files; import them inside methods so `help` and tab completion stay fast.

Tab-completion scripts live at `src/classifier/install.sh` and `src/classifier/uninstall.sh`.

![Auto-completion example](images/autocompletion.gif)

`TODO(verify)`: `src/classifier/task/autocomplete/_install.sh` currently binds completion to a legacy entry-point script rather than `python -m src.classifier.task.main`.

### Performance Tuning Options

- **Training (`main: train`):** Increase `--max-trainers` to train k-folds/models concurrently (GPU/CPU/memory bounded) and `--max-loaders` / dataset `--max-workers` for parallel ROOT loading.
- **DataLoader (`-setting ml.DataLoader`):** Keep `optimize_sliceable_dataset: true` when datasets fit in memory (uses C++ parallel slicing); `gpu_resident: true` (default) stages `NamedTensorDataset` on CUDA with automatic OOM fallback; tune `batch_eval` (default `32768`) and `num_workers` (when `optimize_sliceable_dataset` is disabled).
- **Training loop (`-setting ml.Training`):** Set `disable_benchmark: true` to skip per-epoch benchmarks, `precision: bf16` (or `fp16` for narrower nets) to halve activation memory, and `cuda_graph_max_bs` (default `16384`, `0` disables).
- **Evaluation (`main: evaluate`):** Increase `--max-evaluators` and `-setting ml.DataLoader` `batch_eval` / `num_workers`.
- **K-fold merging (`-analysis kfold.Merge`):** Increase `--workers` and set a finite `--step` (e.g., `100000`) to chunk ROOT reads.

## Extending the Backend

To adapt the classifier to a new selection or architecture without editing `src/classifier/`:

1. **Datasets & labeling (`coffea4bees/classifier/config/dataset/`):** Select samples from metadata, assign labels via `add_label_index`, apply `--norm` to scale background weights, and attach input/FvT friend trees with `--friends <selection> <json>@@<key>` and JCM weights with `--JCM-weight <selection> <yml>@@<key>`.
2. **Input tensors (`src/classifier/config/setting/HCR.py`):** Configure branch names matching the `--friends` JSON produced by the analysis skimmer/processor.
3. **CoReNet event description & model wrapper (`coffea4bees/classifier/config/corenet/*.yml`, `src/classifier/ml/models/HCR.py`):** Define object collections, roles, decay hypotheses, and outputs in YAML; `resolve_corenet_spec()` fills `event`, `labels`, and any extra `InputBranch` jet features automatically.
4. **Model & analysis config (`coffea4bees/classifier/config/model/`, `src/classifier/config/analysis/HCR/`):** Define trainable labels, event selections, k-fold seeds, ROC curves, and evaluation outputs. Override `HCR.LossROC` in `coffea4bees/classifier/config/analysis/` if custom diagnostics are needed.

## Monitor System

By default, `Monitor.enable` is `false` (`src/classifier/config/setting/__init__.py`) and telemetry is file-based (`diagnostics/` under `IO.output`).

### Socket Monitor Server (Optional)

For distributed runs aggregating logs across multiple `src.classifier.task.main` processes:

```bash
# Start monitor server on a port (or UNIX socket string without ':')
python -m src.classifier.task.main monitor \
    -setting Monitor "enable: true" \
    -setting Monitor "address: :<port>"

# Connect worker jobs to the server
-setting Monitor "{enable: true, address: <ip>:<port>, connect: true}"
```

### Logging, Progress & Resource Usage

- **Logging:** Standard Python `logging` calls are forwarded to the monitor and support multiple arguments and `rich` renderables (convert `torch.Tensor` to strings/`rich` objects before logging).
- **Progress:** Use `Progress.new(total=..., msg=(...))` from `src/classifier/monitor/progress.py`; in multiprocessing jobs, call `progress.advance(1)` from `add_done_callback` (or with `distributed=True`).
- **Usage profiling:** Disabled by default (`monitor.Usage.enable: false`). Enable with `-setting monitor.Usage "enable: true"` and visualize with `-analysis monitor.Usage` (not recommended for production runs due to CPU/memory overhead).
- **Debugging tips:** Inside containers, prefer `localhost:<port>` or an `AF_UNIX` socket path if the printed IP is unreachable. Set `-setting monitor.Log "forward_exception: false"` (default) and use `print` without multiprocessing if fatal errors exit before reaching the monitor.
