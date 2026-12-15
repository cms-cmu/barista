---
title: Testing
description: Run barista unit tests, plotting tests, coffea4bees integration scripts, and local CI workflows.
---

Barista separates fast unit tests in `src/` from physics integration tests in `coffea4bees/scripts/` and Snakemake CI emulation.

## Barista Unit Tests

Run the full unit test suite inside the analysis container using [`src/tests/run_unit_tests.py`](../../src/tests/run_unit_tests.py) (this is the same entry point used by GitLab CI):

```bash
./run_container python3 src/tests/run_unit_tests.py
```

This runs:
- **Core runner, config, and plotting `pytest` suite**: `src/tests/test_runner.py`, `test_dataset_resolution.py`, `test_cutflow_table.py`, `test_compare_coffea_hists.py`, `test_picoaod_splitting.py`, `test_validate_config.py`, `test_lxplus_condor_submit.py`, `test_eos.py`, `test_physics.py`, `src/plotting/tests/test_helpers_make_plot_dict.py`, and `src/plotting/tests/test_ratio_stack_key.py`.
- **Module suites**: `src/tests/hist_collection.py`, `kappa_framework.py`, `friendtree_merge.py`, `btag_calibration.py`, `btag_fixedwp.py`.
- **Classifier tests**: `src/classifier/test/check_configs.py` and `src/classifier/test/test_deterministic_seeds.py`.

### Targeted & Standalone Suites

Several suites can be run individually without launching the full runner:

```bash
# Roast CLI tests (stdlib Python + bash; no container, proxy, or cluster needed)
python3 src/tests/roast.py

# EOSError pickling test (pure Python; no container or EOS needed)
python3 src/tests/eos_error.py

# Plotting unit tests
./run_container python3 -m pytest -v src/plotting/tests/

# Statistical analysis test (requires Combine container)
./run_container combine python3 src/tests/stat_analysis.py
```

## `coffea4bees` Integration Tests

Integration scripts live in [`coffea4bees/scripts/`](../../coffea4bees/scripts/) and should be run from the `barista` root inside the container (typically on `cmslpc`):

```bash
./run_container bash coffea4bees/scripts/<script>.sh --output-base output/
```

Common test scripts:

| Script | What it tests |
|---|---|
| `analysis-test.sh` | Run 2 `processor_HH4b.py` on data + $t\bar{t}$ backgrounds |
| `analysis-signals-test.sh` | Run 2 signal samples |
| `analysis-test-Run3-2024.sh` | Run 3 (2024) analysis processor test |
| `analysis-test-Run3-2025.sh` | Run 3 (2025) analysis processor test |
| `analysis-test-mixed.sh` | Mixed-data analysis test |
| `skimmer-test.sh` | NanoAOD-to-PicoAOD skimmer test |
| `code-plot-test.sh` | Plot count dump and regression check (`plots_test.py`) |

## Local CI Emulation (`run-local-ci.sh`)

To run individual rules from [`coffea4bees/workflows/Snakefile_testCI.smk`](../../coffea4bees/workflows/Snakefile_testCI.smk) locally, use [`coffea4bees/scripts/run-local-ci.sh`](../../coffea4bees/scripts/run-local-ci.sh) from the `barista` root:

```bash
bash coffea4bees/scripts/run-local-ci.sh analysis_test
```

Outputs are written under `CI_output/`. Hyphens in job names are automatically converted to underscores to match Snakemake rule names, and Snakemake skips any rule whose output files already exist in `CI_output/`.
