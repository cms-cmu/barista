---
title: Architecture
description: End-to-end data flow, runner/processor execution model, and repository separation between barista, coffea4bees, and bbreww.
---

# Architecture

Barista is the core Coffea-based physics analysis framework in `src/`, paired with analysis-specific repositories (`coffea4bees/`, `bbreww/`) that supply processors, metadata, and Snakemake workflows.

## Analysis Data Flow

Every analysis pipeline transforms CMS NanoAOD inputs into statistical limits and publication plots through six stages:

```mermaid
flowchart LR
    NanoAOD["NanoAOD (CMS Data / MC)"] --> PicoAOD["PicoAOD (Skims)"]
    PicoAOD --> FriendTrees["Friend Trees (Classifier / Weights)"]
    PicoAOD --> Histograms["Histograms (.coffea)"]
    FriendTrees --> Histograms
    Histograms --> Plots["Plots (PDF / PNG / YAML)"]
    Histograms --> Combine["Combine (Datacards & Limits)"]
```

1. **NanoAOD**: Central CMS input files indexed in per-analysis dataset metadata YAMLs (e.g. `coffea4bees/metadata/datasets/`).
2. **PicoAOD**: Skimmed ROOT files produced by skimming processors (`runner.py -s`) using [`src/skimmer/picoaod.py`](../../src/skimmer/picoaod.py) to apply preselections and drop unused branches.
3. **Friend Trees**: Event-aligned auxiliary ROOT trees containing classifier inputs, classifier scores (`FvT`, `SvB`, `MvD`), or trigger/JCM weights, attached via [`src/friendtrees/FriendTreeSchema.py`](../../src/friendtrees/FriendTreeSchema.py).
4. **Histograms**: Coffea accumulator outputs (`.coffea`) filled by analysis processors over picoAODs + friend trees.
5. **Plots**: Data/MC comparisons, closure checks, and paper figures rendered by [`src/plotting/`](../../src/plotting/) (with optional HEPData export via [`src/plotting/yaml_to_hepdata.py`](../../src/plotting/yaml_to_hepdata.py)).
6. **Combine**: Histograms converted to ROOT/JSON and passed to CMS Combine workflows in [`src/stat_analysis/combine.smk`](../../src/stat_analysis/combine.smk).

## Runner / Processor Model

[`runner.py`](../../runner.py) is the single entry point for both skimming and histogramming jobs, backed by [`src/runner/`](../../src/runner/):

- **CLI & config parsing** ([`src/runner/cli.py`](../../src/runner/cli.py)): Parses `-p/--processor`, `-c/--configs`, `-m/--metadata`, `-y/--years`, `-d/--datasets`, `-e/--eras`, and `--config-override`.
- **Environment & proxy** ([`src/runner/env.py`](../../src/runner/env.py)): Validates the X.509 grid proxy (skip with `--not-do-proxy`) and records git commit hashes/diffs for reproducibility.
- **Dataset & friend resolution** ([`src/runner/dataset.py`](../../src/runner/dataset.py)): Loads dataset YAMLs, applies `--storage-remap` prefix translations (e.g. FNAL EOS to CMU EOS), expands file lists, and attaches friend tree metadata.
- **Cluster execution** ([`src/runner/cluster.py`](../../src/runner/cluster.py), [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py)): Dispatches Coffea `ProcessorABC` instances across:
  - **Local**: Multi-core `FuturesExecutor` or local Dask (`--dask`).
  - **HTCondor**: FNAL LPC (`lpcjobqueue`) or CERN lxplus (`dask_lxplus`) via `--condor` (and `--condor-site {lpc,lxplus}`), packaging `src/` and analysis code into `code_barista.tar.gz` via `WorkerInitializer`.
  - **SLURM**: CMU Falcon via `--slurm`.
  - **Shared Dask**: Connects to an existing scheduler (`--shared-dask` / `--scheduler-address`).
- **Coffea compatibility** ([`src/compat.py`](../../src/compat.py)): Bridges Coffea `0.7.x` and `2025.x` via `COFFEA_2025` and `nano_from_root()`.

> **Agents:** Run `runner.py` and Snakemake workflows on `cmslpc` (CPU) or `falcon`/`bridges2` (GPU), not on a local workstation. Keep `--cores 4` or `5` when running Snakemake with Dask/Condor on `cmslpc`.

## Multi-Repository Structure

Code is split between the core framework and analysis-specific subprojects cloned inside the `barista/` root:

| Repository | Location | Responsibility |
|---|---|---|
| `barista` | `.` (`src/`, [`runner.py`](../../runner.py)) | Core I/O (`data_formats`, `storage`), physics corrections (`physics`, `data`), ML classifier engine (`classifier`), histogram/plotting/stat tools, and `bin/roast` |
| `coffea4bees` | `coffea4bees/` (untracked by `barista` git) | HH→4b and ttH→bb processors, skimmers, dataset/weight metadata, and Snakemake workflows |
| `bbreww` | `bbreww/` (untracked by `barista` git) | Analysis-specific processors, metadata, and workflows for the `bbreww` channel |

GitLab CI ([`src/tools/generate_subprojects_ci.py`](../../src/tools/generate_subprojects_ci.py)) synchronizes branches dynamically: if a branch in `coffea4bees` or `bbreww` shares a name with a branch in `barista`, CI tests them together; otherwise it falls back to `master`.

## Design Principles (`src/`)

Components inside [`src/`](../../src/) are organized by domain with an upward dependency direction:

```text
utils -> (storage, data_formats, math_tools) -> (hist_tools, physics, dask_tools) -> (plotting, skimmer) -> scripts / tools
```

Domain modules in `src/` must remain independent of analysis-specific code in `coffea4bees/` or `bbreww/`.
