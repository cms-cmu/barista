---
title: src/ Modules Reference
description: Directory-by-directory reference for the core barista framework under src/.
---

# `src/` Modules Reference

The `src/` package contains the analysis-independent core framework for Barista.

## Directory Overview

| Directory | Purpose | Key Entry Points |
|---|---|---|
| [`classifier/`](../../src/classifier/) | PyTorch ML training, evaluation, and monitoring engine | `task/`, `ml/`, `nn/`, `monitor/`, `training_summary.py`, `check_fvt_quality.py` |
| [`config/`](../../src/config/) | Configuration loading, parsing, validation, and patching | `ConfigManager` ([`_manager.py`](../../src/config/_manager.py)), [`parsers.py`](../../src/config/parsers.py) |
| [`dask_tools/`](../../src/dask_tools/) | Distributed Dask helpers for delayed computation and histograms | [`delayed.py`](../../src/dask_tools/delayed.py), [`hist.py`](../../src/dask_tools/hist.py), `awkward/` |
| [`data/`](../../src/data/) | Physics corrections, scale factors, and certified lumi JSONs | `Btag/`, `JEC/`, `Muon/`, `PU/`, `puId/`, `goldenJSON/` |
| [`data_formats/`](../../src/data_formats/) | ROOT, Awkward, and NumPy I/O and array conversion utilities | `root/` (`TreeReader`, `TreeWriter`, `Friend`), `awkward/`, `numpy/` |
| [`friendtrees/`](../../src/friendtrees/) | Friend tree schemas, dumping, and metadata merging | [`FriendTreeSchema.py`](../../src/friendtrees/FriendTreeSchema.py), [`dump_friend.py`](../../src/friendtrees/dump_friend.py), [`merge_friend_meta.py`](../../src/friendtrees/merge_friend_meta.py) |
| [`hist_tools/`](../../src/hist_tools/) | Histogram creation, merging, and template operations | [`hist.py`](../../src/hist_tools/hist.py), [`template.py`](../../src/hist_tools/template.py), `object/` |
| [`math_tools/`](../../src/math_tools/) | Numba JIT utilities, statistics, quantile regression, and partitioning | [`statistics.py`](../../src/math_tools/statistics.py), [`quantile_regression.py`](../../src/math_tools/quantile_regression.py), [`partition.py`](../../src/math_tools/partition.py) |
| [`physics/`](../../src/physics/) | Physics object definitions, event selection, weights, and HH kappa tools | [`corrections.yml`](../../src/physics/corrections.yml), [`event_selection.py`](../../src/physics/event_selection.py), `dihiggs/`, `objects/` |
| [`plotting/`](../../src/plotting/) | Plot rendering, limit plots, galleries, and HEPData export | [`plots.py`](../../src/plotting/plots.py), [`make_limit_plot.py`](../../src/plotting/make_limit_plot.py), [`yaml_to_hepdata.py`](../../src/plotting/yaml_to_hepdata.py) |
| [`runner/`](../../src/runner/) | Modular backend for `runner.py` (CLI, datasets, clusters, orchestration) | [`cli.py`](../../src/runner/cli.py), [`cluster.py`](../../src/runner/cluster.py), [`dataset.py`](../../src/runner/dataset.py), [`orchestrator.py`](../../src/runner/orchestrator.py) |
| [`scripts/`](../../src/scripts/) | Shell utilities and memory monitoring wrappers | [`common.sh`](../../src/scripts/common.sh), `memory/memory_limited_run.sh` |
| [`skimmer/`](../../src/skimmer/) | Event skimming (`picoAOD`), cutflow tracking, and MC weight checks | [`picoaod.py`](../../src/skimmer/picoaod.py), [`cutflow.py`](../../src/skimmer/cutflow.py), [`mc_weight_outliers.py`](../../src/skimmer/mc_weight_outliers.py) |
| [`stat_analysis/`](../../src/stat_analysis/) | CMS Combine Snakemake workflow, statistical models, and summaries | [`combine.smk`](../../src/stat_analysis/combine.smk), [`stat_summary.py`](../../src/stat_analysis/stat_summary.py), `models/` |
| [`storage/`](../../src/storage/) | Local and remote (EOS / XRootD) filesystem abstractions | `EOS`, `EOSError` ([`eos.py`](../../src/storage/eos.py)) |
| [`system/`](../../src/system/) | Deprecated compatibility shim forwarding to `src/storage/` | [`eos.py`](../../src/system/eos.py) |
| [`tests/`](../../src/tests/) | Unit test suite and unified test runner | [`run_unit_tests.py`](../../src/tests/run_unit_tests.py) |
| [`tools/`](../../src/tools/) | Operational CLI tools (`roast`, dataset/hist merging, lumi, EOS replication) | [`roast.py`](../../src/tools/roast.py), [`config_layering.py`](../../src/tools/config_layering.py), [`replicate_to_cmsdata.py`](../../src/tools/replicate_to_cmsdata.py) |
| [`utils/`](../../src/utils/) | Generic helpers (git hashing, retries, JSON, regex, string, EOS repair) | [`addhash.py`](../../src/utils/addhash.py), [`wrapper.py`](../../src/utils/wrapper.py), [`fix_eos.py`](../../src/utils/fix_eos.py) |
| [`workflows/`](../../src/workflows/) | Core CI Snakemake and GitLab CI definitions | [`Snakefile_testCI`](../../src/workflows/Snakefile_testCI) |

Top-level modules in `src/` include [`aktools.py`](../../src/aktools.py) (Awkward array helpers), [`compat.py`](../../src/compat.py) (Coffea `0.7.x` / `2025.x` compatibility), and [`typetools.py`](../../src/typetools.py) (runtime type checking).

## Selected Operational Tools

### Integrated Luminosity & Event/Lumi Checks

- **Compute luminosity** from skimmer `lumis_processed` YAML output:
  ```bash
  ./run_container brilcalc python src/tools/compute_lumi_processes.py -i <input.yml> [-o <output.txt>]
  ```
- **Check event counts** against DAS/DBS metadata:
  ```bash
  ./run_container python src/tools/check_event_counts.py -f output/skims/skimmer/picoaod_*.yml -m coffea4bees/metadata/datasets/ -o output/skims/checks/event_counts.yml
  ```
- **Check processed lumi sections** against a golden JSON:
  ```bash
  python src/tools/check_lumi_sections.py -j src/data/goldenJSON/<golden.json> -y <picoaod_datasets.yml>
  ```
- **Merge skim YAML registries** into dataset metadata:
  ```bash
  python src/tools/merge_yaml_datasets.py -m <datasets.yml> -o <merged.yml> -f <picoaod_datasets_*.yml>
  ```

### Replicating Files to CMU EOS (`cmsdata`)

[`src/tools/replicate_to_cmsdata.py`](../../src/tools/replicate_to_cmsdata.py) copies picoAOD and `FvT`/`SvB` companion files from FNAL EOS to `root://cmsdata.phys.cmu.edu//store/group/HH4b/<Era>/`:

```bash
python src/tools/replicate_to_cmsdata.py --era Run3 --dry-run
python src/tools/replicate_to_cmsdata.py --era Run3 --submit --proxy proxy/x509_proxy
```

Use `--storage-remap` with `runner.py` (e.g. `coffea4bees/metadata/storage_remaps_run3_cmu.yml`) to read replicated files without editing dataset YAMLs.

### HEPData Export

[`src/plotting/yaml_to_hepdata.py`](../../src/plotting/yaml_to_hepdata.py) converts barista plot YAMLs into HEPData submissions using the `hepdata` pixi environment:

```bash
pixi run -e hepdata python src/plotting/yaml_to_hepdata.py <plot_1.yaml> [<plot_2.yaml> ...]
pixi run -e hepdata hepdata-validate -d plotsForPaper/hepdata_submission/
```

## Module Notes

- **Dependency direction**: `utils` -> (`storage`, `data_formats`, `math_tools`) -> (`hist_tools`, `physics`, `dask_tools`) -> (`plotting`, `skimmer`) -> `scripts` / `tools`.
- **`storage/` vs `system/`**: Always import from `src.storage.eos`; `src/system/` emits a `DeprecationWarning` and forwards to `storage`.
- **Unit tests**: Run the core test suite with:
  ```bash
  python src/tests/run_unit_tests.py
  ```
