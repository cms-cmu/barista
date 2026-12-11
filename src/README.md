# `src/` — Barista Core Library

`src/` provides the analysis-independent Python framework for CMS physics analyses in Barista, used by [`runner.py`](../runner.py) and downstream analysis repositories (`coffea4bees/`, `bbreww/`).

## Directory Structure

| Directory | Role |
|---|---|
| `classifier/` | PyTorch ML training, evaluation, and monitoring (`task/`, `ml/`, `nn/`, `monitor/`) |
| `config/` | Config parsing, validation, and patching (`ConfigManager`) |
| `dask_tools/` | Dask delayed wrappers, distributed histograms, and awkward helpers |
| `data/` | Physics corrections, scale factors (`Btag/`, `JEC/`, `Muon/`, `PU/`, `puId/`), and `goldenJSON/` |
| `data_formats/` | ROOT (`TreeReader`, `TreeWriter`, `Friend`), Awkward, and NumPy utilities |
| `friendtrees/` | Friend tree schema (`FriendTreeSchema.py`), dumping, and metadata merging |
| `hist_tools/` | Histogram construction, merging, and template helpers |
| `math_tools/` | Numba JIT helpers, statistics, quantile regression, and partitioning |
| `physics/` | Physics objects, event selection, weights, `corrections.yml`, and `dihiggs/` kappa framework |
| `plotting/` | Matplotlib plotting, limit plots, galleries, and `yaml_to_hepdata.py` |
| `runner/` | Modular backend for `runner.py` (`cli.py`, `cluster.py`, `dataset.py`, `orchestrator.py`, `env.py`) |
| `scripts/` | Shell helpers (`common.sh`) and memory-monitoring wrappers (`memory/`) |
| `skimmer/` | `picoAOD` skimming (`picoaod.py`), cutflow tracking, and MC weight validation |
| `stat_analysis/` | CMS Combine Snakemake workflow (`combine.smk`), statistical models, and summaries |
| `storage/` | Local and EOS/XRootD filesystem abstractions (`EOS`, `EOSError`) |
| `system/` | Deprecated compatibility shim forwarding to `storage/` |
| `tests/` | Unit tests (`run_unit_tests.py`) |
| `tools/` | CLI utilities (`roast.py`, `config_layering.py`, dataset/hist merging, lumi, EOS replication) |
| `utils/` | Generic helpers (`addhash.py`, retries, JSON, regex, `fix_eos.py`) |
| `workflows/` | Core CI and REANA Snakemake definitions |

Top-level modules: `aktools.py` (Awkward helpers), `compat.py` (Coffea `0.7.x` / `2025.x` compatibility), and `typetools.py` (runtime type checking).

## Dependency Direction

Keep dependencies flowing upward and free of analysis-specific imports:

```text
utils -> (storage, data_formats, math_tools) -> (hist_tools, physics, dask_tools) -> (plotting, skimmer) -> scripts / tools
```

## Running Unit Tests

```bash
python src/tests/run_unit_tests.py
```

For full documentation of each module and operational CLI tools, see [docs/reference/src-modules.md](../docs/reference/src-modules.md).
