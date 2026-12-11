---
title: Running Analysis Processors
description: How to run Coffea analysis processors locally, in test mode (-t), and via Dask/HTCondor on cmslpc or lxplus.
---

Analysis processors (such as `coffea4bees/analysis/processors/processor_HH4b.py`) are executed from the repository root through [`runner.py`](../../runner.py) inside `./run_container`. See [Runner CLI Reference](../reference/runner-cli.md) for the full list of flags.

> **Agents:** All CPU-bound analysis runs, Snakemake workflows, and dry-runs must execute on `cmslpc` (never locally). When running Snakemake with Dask/Condor on `cmslpc`, use `--cores 4` or `--cores 5`.

## Prerequisites: Grid Proxy

Unless `--not-do-proxy` is passed, `runner.py` requires a valid VOMS proxy at `proxy/x509_proxy` relative to the repository root:

```bash
./run_container voms-proxy-init -voms cms -valid 192:00 -out ./proxy/x509_proxy
```

For local-only files where no XRootD/EOS access is needed, you can bypass the proxy check with `--not-do-proxy`.

---

## 1. Test Mode (`-t`) and Local Execution

Use `-t` (`--test`) for fast iteration. By default (`setup_config_defaults()` in [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py)), `-t` sets:

- `test_files: 5` (limits files per dataset)
- `chunksize: 1_000` (down from `100_000`)
- `maxchunks: 1` (processes one chunk per dataset)

Run locally with the default `FuturesExecutor` (process pool):

```bash
./run_container python runner.py -t \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -y UL18 \
  -d HH4b ZZ4b ZH4b \
  -op output/ -o test.coffea
```

For single-process debugging with verbose logs (`IterativeExecutor`), add `--debug`:

```bash
./run_container python runner.py -t --debug \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -y UL18 -d HH4b -op output/ -o debug.coffea
```

To profile memory usage with `mprof` (writes a PNG under `<output_path>/performance/`), add `--run-performance`.

### Local Dask (`--dask`)

To test Dask execution on the local machine using a `LocalCluster`:

```bash
./run_container python runner.py -t --dask \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -y UL18 -d HH4b -op output/ -o test_dask.coffea
```

Dask runs automatically write a performance report HTML file to `<output_path>/barista-dask-report-<timestamp>.html`.

---

## 2. Distributed Execution on HTCondor (`--condor`)

Passing `--condor` packs `condor_transfer_input_files` (default `['coffea4bees/', 'src/']`, excluding `.git`, `__pycache__`, `.pixi`, `.pytest_cache`) into `code_barista.tar.gz` and submits adaptive Dask workers via HTCondor.

`detect_condor_site()` in [`src/runner/cluster.py`](../../src/runner/cluster.py) selects the site in order:
1. `--condor-site` (`lpc` or `lxplus`) or `runner.condor_site` in YAML
2. `BARISTA_SITE` environment variable (exported by `run_container`)
3. Hostname check (`'lxplus' in socket.gethostname()`)
4. Fallback default: `lpc`

### FNAL LPC (`cmslpc`)

On `cmslpc`, `--condor` uses `lpcjobqueue.LPCCondorCluster` with adaptive scaling (`min_workers: 1`, `max_workers: 400` by default) and stages temporary tarballs/logs under `/uscmst1b_scratch/lpc1/3DayLifetime/<user>/`:

```bash
./run_container python runner.py --condor \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -y UL18 -d HH4b ZZ4b ZH4b \
  -op output/ -o hists_UL18.coffea
```

### CERN `lxplus`

On `lxplus`, `--condor` (or `--condor --condor-site lxplus`) uses `dask_lxplus.CernCluster` (`condor_submit -spool`):

- The code tarball is staged once on EOS (`lxplus_eos_scratch`, default `/eos/cms/store/group/phys_higgs/ttHbb/<user>/4b/barista_scratch`) and fetched by workers via XRootD.
- Workers run inside Singularity using `lxplus_worker_image` (default `/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest`) with `MY.SendCredential = True` and your `x509_proxy`.
- The Dask scheduler binds to a fixed port (`lxplus_scheduler_port`, default `8786`) because CERN firewalls block arbitrary inbound worker ports. If port `8786` is busy, `runner.py` waits up to 90s and then errors rather than picking a random port.

```bash
./run_container python runner.py --condor --condor-site lxplus \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -y UL18 -d HH4b \
  -op output/ -o hists_UL18.coffea
```

### Shared Dask Daemon (`--shared-dask`)

When running many sequential or parallel `runner.py` invocations (e.g., inside Snakemake), add `--shared-dask` to reuse one persistent Dask cluster per workspace instead of spawning a new HTCondor cluster per job. The scheduler address is tracked in `/tmp/barista_<user>/dask_scheduler_<workspace_hash>.json`, and the daemon shuts down automatically after `--idle-timeout` seconds of inactivity (default `600`). You can also point directly to an existing scheduler with `--scheduler-address tcp://IP:PORT`.

### SLURM (`--slurm`)

On SLURM clusters (e.g., `falcon`), pass `--slurm` (optionally with `--slurm-qos` and `--worker-memory`).

---

## 3. Config Overrides and Systematics

- Override any `config:` key from the CLI without editing YAML files:
  ```bash
  ./run_container python runner.py -t --config-override blind=True apply_FvT=False
  ```
- Enable blinding (`config.blind = True`) with `--blind`.
- Run systematic variations with `--systematics others jes` (sets `config.run_systematics`).
- Remap dataset storage prefixes (e.g., FNAL EOS to CERN EOS) with `--storage-remap <remap.yml>`.

---

## 4. `coffea4bees/analysis/` Layout & Interactive Debugging

Inside `coffea4bees/analysis/`:
- `processors/`: Coffea processor definitions (`processor_HH4b.py`, `processor_ttHbb.py`, etc.).
- `metadata/`: Analysis configuration YAMLs (`HH4b.yml`, etc.).
- `helpers/`: Shared selection, weight, and friend-tree loading helpers.
- `pytorchModels/` & `jcm_tools/`: Neural network models and Jet Combinatoric Model tools.

To inspect a NanoAOD or PicoAOD file interactively inside the container:

```python
from coffea.nanoevents import NanoEventsFactory, NanoAODSchema

fname = "root://cmseos.fnal.gov//store/user/<user>/..."
events = NanoEventsFactory.from_root({fname: "Events"}, schemaclass=NanoAODSchema).events()
```
