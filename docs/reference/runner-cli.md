---
title: Runner CLI Reference
description: Complete command-line and YAML configuration reference for runner.py and src/runner/cli.py.
---

`runner.py` is the unified entry point for running Coffea analysis and skimming processors locally or across Dask/HTCondor/SLURM clusters. Argument parsing is implemented in [`src/runner/cli.py`](../../src/runner/cli.py), and runner defaults live in [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py).

Run `runner.py` from the repository root inside the container:

```bash
./run_container python runner.py --help
```

## Invocation Modes

`runner.py` supports two invocation styles:

1. **Flag-based:** Pass options directly on the CLI (`./run_container python runner.py -p ... -c ... -y UL18 -d HH4b`).
2. **Job YAML:** Pass a `.yml`/`.yaml` file as a positional argument (`./run_container python runner.py path/to/job.yml [extra flags]`).
   - Top-level keys in the YAML populate the `argparse` namespace; CLI flags passed alongside the YAML override those values.
   - If `analysis_config` is set (either a path to another YAML or an inline dict), it is loaded first and merged with top-level keys.
   - YAML aliases recognized by `parse_args()`: `friend_file` → `--friends`, `weights_file` → `--weights`, `dataset_location` → `--metadata`, and keys under `runner:` → matching runner options (`condor`, `run_performance`, `shared_dask`, `test`, `not_do_proxy`, etc.).

---

## Input/Output Configuration

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-p`, `--processor` | `coffea4bees/analysis/processors/processor_HH4b.py` | Path to the processor Python file. |
| `-c`, `--configs` | `coffea4bees/analysis/metadata/HH4b.yml` | Path to the main configuration YAML file. |
| `-m`, `--metadata` | `coffea4bees/metadata/datasets/` | One or more local directories, local YAML files, or remote (`root://`, `fsspec`) YAML files, merged in order. Defining the same dataset/year differently in two sources raises an error. |
| `--triggers` | `coffea4bees/metadata/triggers_HH4b.yml` | Path to the triggers metadata YAML file. |
| `-l`, `--luminosities` | `coffea4bees/metadata/luminosities_HH4b.yml` | Path to the luminosities metadata YAML file. |
| `-f`, `--friends` | `coffea4bees/metadata/friends/friends_HH4b.yml` | Path to the per-year friends metadata YAML file. Pass `None` to disable. |
| `--weights` | `coffea4bees/metadata/weights/weights_HH4b.yml` | Path to the per-year weights/models metadata YAML file. Pass `None` to disable. |
| `-o`, `--output` | `hists.coffea` | Output filename. In skimming mode (`-s`), `.coffea` extensions are replaced with `picoaod_datasets.yml`. |
| `-op`, `--output-path` | `output/` | Directory where output files (and Dask performance reports) are saved. |
| `--dashboard-address` | `None` (runner default `10200`) | Port for the Dask dashboard. Pass `0` to let the OS pick a free port (useful for parallel jobs). |
| `--storage-remap` | `None` | Path to a YAML file with a `remaps:` list of storage prefix remappings applied to dataset file paths at load time. |
| `--friend-base` | `None` | Base directory or URL for dumping and merging friend trees. |

---

## Data Selection

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-y`, `--years` | `['UL18']` | One or more data-taking years/eras. Choices (from `src/physics/corrections.yml`): `UL16_preVFP`, `UL16_postVFP`, `UL17`, `UL18`, `2022_preEE`, `2022_EE`, `2023_preBPix`, `2023_BPix`, `2024`, `2025`, `2026`, `2016`, `2017`, `2018`. |
| `-d`, `--datasets` | `['HH4b', 'ZZ4b', 'ZH4b']` | One or more dataset names to process. Supports `dataset:sample` syntax (e.g., `mixeddata_4b:0`) to select a specific subsample. |
| `-e`, `--eras` | `None` | Data eras to process (data only). Default `None` processes all eras listed in the datasets metadata (e.g., `--eras A B C`). |
| `--samples` | `None` | Sample index or list of indices for multi-sample datasets such as `mixeddata` or `synthetic_data` (e.g., `--samples 0 1 2` or `--samples v0 v1`). Default processes all samples. |

---

## Processing Mode

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-s`, `--skimming` | `False` | Run in skimming mode (writes picoAOD ROOT files, runs integrity check/resize, and writes `picoaod_datasets.yml`). |
| `-t`, `--test` | `False` | Run in test mode with limited files and chunks (`chunksize: 1000`, `maxchunks: 1`, `test_files: 5` by default). |
| `--systematics` | `None` | List of systematics to apply (e.g., `--systematics others jes` or `all`), sets `config.run_systematics`. |
| `--blind` | `False` | Sets `config.blind = True` to blind the signal region. |

---

## Execution Environment

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--dask` | `False` | Use Dask for distributed processing (starts a `LocalCluster` unless `--condor`, `--slurm`, `--shared-dask`, or `--scheduler-address` is set). |
| `--condor` | `False` | Submit Dask workers as HTCondor jobs (`lpcjobqueue` on FNAL LPC, `dask_lxplus` on CERN lxplus; site auto-detected). |
| `--condor-site` | `None` | Force HTCondor site: `lpc` or `lxplus`. Overrides `BARISTA_SITE` / hostname auto-detection and `runner.condor_site`. |
| `--slurm` | `False` | Submit Dask workers as SLURM jobs (for `falcon`). |
| `--worker-memory` | `None` (runner default `4GB`) | Override worker memory (e.g., `8GB`). Overrides `runner.worker_memory`. |
| `--slurm-qos` | `None` (runner default `cpu_light`) | Override SLURM QoS for worker jobs (e.g., `cpu_light`, `cpu_medium`, `cpu_heavy`). |
| `--tmpdir` | `None` | Parent directory for the HTCondor code-tarball temp dir (defaults to `/uscmst1b_scratch/lpc1/3DayLifetime/$USER` on LPC, `/tmp/$USER/barista_scratch` elsewhere). |
| `--shared-dask` | `False` | Connect to a shared Dask cluster daemon (managed via `/tmp/barista_<user>/dask_scheduler_<hash>.json`). |
| `--idle-timeout` | `600` | Seconds to wait before shutting down an idle shared cluster daemon. |
| `--scheduler-address` | `None` | Explicit Dask scheduler address to connect to (e.g., `tcp://IP:PORT`). |

---

## Debugging and Quality Control

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--debug` | `False` | Enable verbose `DEBUG` logging and use Coffea's `IterativeExecutor` (single-process). |
| `--check-input-files` | `False` | Check input files for corruption before processing. |
| `--not-do-proxy` | `False` | Skip grid proxy (`proxy/x509_proxy`) setup and `voms-proxy-info` validation. |
| `--run-performance` | `False` | Re-execute under `mprof` memory profiling and save a plot in `<output_path>/performance/mprofile_<output>.png`. |
| `--no-color` | `False` | Disable ANSI color formatting in logs (also honored via `NO_COLOR=1`). |
| `--config-override`, `--config-overrides` | `None` | Override `config:` entries as `key=value` pairs (values are auto-cast for `true`/`false`/`none`/`int`/`float`, e.g., `--config-override apply_JCM=True`). |

---

## Reproducibility

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--githash` | `""` | Override git hash recorded in `output['reproducible']`. |
| `--gitdiff` | `""` | Override git diff recorded in `output['reproducible']`. |

---

## Runner YAML Keys (`runner:` block)

The `runner:` section of the config YAML (`-c`) accepts all cluster and execution parameters defined in `setup_config_defaults()` ([`src/runner/orchestrator.py`](../../src/runner/orchestrator.py)):

| Key | Default | Description |
| :--- | :--- | :--- |
| `data_tier` | `picoAOD` | Input tier key in dataset metadata (`picoAOD`, `nanoAOD`, etc.). |
| `chunksize` | `100_000` (`1_000` with `-t`) | Events per chunk. |
| `maxchunks` | `None` (`1` with `-t`) | Maximum chunks per dataset (`None` = all). |
| `schema` | `NanoAODSchema` | Coffea schema (`NanoAODSchema` or `PFNanoAODSchema`). |
| `test_files` | `5` | Number of files per dataset when `-t` is enabled. |
| `class_name` | `analysis` | Processor class name imported from `--processor` (e.g., `Skimmer` for skimming). |
| `workers` | `2` | Worker processes for local `FuturesExecutor`. |
| `min_workers` / `max_workers` | `1` / `400` (`1000` with `--shared-dask`) | Adaptive scaling bounds for Dask clusters. |
| `condor_cores` | `1` | Cores per HTCondor worker. |
| `worker_memory` | `4GB` | Memory per worker. |
| `condor_transfer_input_files` | `['coffea4bees/', 'src/']` | Paths packed into `code_barista.tar.gz` for HTCondor workers. |
| `condor_site` | `None` | `'lpc'` or `'lxplus'` (default `None` auto-detects). |
| `allowlist_sites` / `blocklist_sites` / `rucio_regex_sites` | `['T3_US_FNALLPC']` / `['']` / `'T[23]'` | Rucio site selection for NanoAOD lookups. |
| `skipbadfiles` | `True` | Skip unreadable input files in Coffea executor. |
| `write_coffea_output` | `True` | Save the output `.coffea` file to `<output_path>/<output_file>`. |
| `uproot_xrootd_retry_delays` | `[5, 15, 30, 60, 120]` | Retry backoff delays (seconds) for XRootD reads on workers. |
| `dask_retries` / `allowed_failures` | `3` / `12` | Dask task retries and scheduler `allowed-failures`. |
| `friend_base` / `friend_merge_step` | `None` / `100_000` | Base path and merge step size for friend-tree output. |
| `slurm_cores` / `slurm_partition` / `slurm_qos` / `slurm_walltime` | `4` / `work` / `cpu_light` / `08:00:00` | SLURM worker defaults for `--slurm`. |
| `lxplus_job_flavour` / `lxplus_disk_per_worker` / `lxplus_scheduler_port` | `workday` / `10GB` / `8786` | CERN HTCondor worker defaults for `--condor-site lxplus`. |

In addition, `friends_include` (set under `config:` or at top level) restricts which friends from `--friends` and `config.friends` are injected into the processor, avoiding unnecessary EOS JSON downloads and worker pickling overhead.
