# Classifier Package

PyTorch-based machine learning framework for training, evaluating, and diagnosing HCR classifiers (FvT, SvB, MvD) in the Barista ecosystem.

For full usage, GPU backend profiles, and performance tuning, see [the Classifier Guide](../../docs/guides/classifier.md) and [the Snakemake Workflow README](workflow/README.md).

## Directory Structure

- `task/` — Modular CLI entry point (`python -m src.classifier.task.main`), `ArgParser`, task protocols (`Dataset`, `Model`, `GlobalSetting`, `Analysis`), and shell autocompletion (`autocomplete/`).
- `config/` — Built-in task implementations:
  - `main/` — Main tasks (`train`, `evaluate`, `analyze`, `help`, `monitor`, `cache`, `expand`, `workflow`, `profiler`, `init`).
  - `setting/` — Global settings (`IO`, `Monitor`, `ml.DataLoader`, `ml.Training`, `HCR`, `cms`, `df`, `monitor.*`).
  - `analysis/` — Post-processing (`HCR.LossROC`, `kfold.Merge`, `monitor.Usage`, `notify`).
  - `scheduler/` — Training/finetuning learning-rate and batch-size schedules (`FixedStep`, `FinetuneStep`, etc.).
  - `dataset/`, `model/` — Base dataset and k-fold model abstractions.
- `ml/` — Training loop (`training.py`), friend-tree evaluation (`evaluation.py`), skimming (`skimmer.py`), model wrappers (`models/HCR.py`), and benchmarks (`benchmarks/`).
- `nn/` — PyTorch neural network blocks (`blocks/HCR.py`), sliceable/evaluation datasets (`dataset/`), and schedulers (`schedule.py`).
- `monitor/` — File-based and optional socket-based logging (`logging/`), progress bars (`progress.py`), and CPU/GPU resource tracking (`usage/`).
- `workflow/` — Unified Snakemake pipeline ([`Snakefile`](workflow/Snakefile), [`eval_splits.py`](workflow/eval_splits.py)).
- `root/`, `df/`, `data/`, `algorithm/`, `process/`, `compatibility/`, `patch/` — ROOT/DataFrame I/O, tensor metrics, multiprocessing helpers, JCM compatibility, and `awkward_pandas` concat patch.
- `test/`, `tests/` — Config validation (`test/check_configs.py`) and unit tests.

## Entry Point & Config Discovery

```bash
CLASSIFIER_CONFIG_PATHS=coffea4bees python -m src.classifier.task.main help --all
```

`CLASSIFIER_CONFIG_PATHS` merges analysis-specific modules (e.g. `coffea4bees/classifier/config/`) with `src/classifier/config/`.

## Standalone Diagnostic Scripts

- `plot_inputs.py` — Plot raw and `dataPrep()` input feature distributions (`--mode raw|dataprep`).
- `plot_weights.py` — Event weight distributions, $N_{\text{eff}}$ summary (`weight_stats.md`), and kinematic profiles.
- `yields_report.py` — HTML/JSON event yields and normalization ratios from `yields_loaded.json`.
- `training_summary.py`, `fit_quality_report.py`, `fit_quality_replay.py`, `fvt_benchmark.py`, `check_fvt_quality.py` — Post-training fit quality, loss/ROC, and FvT closure diagnostics.
