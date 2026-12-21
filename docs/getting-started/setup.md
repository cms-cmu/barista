---
title: Setup
description: Clone barista and analysis subrepositories, run Apptainer containers via run_container, initialize a VOMS grid proxy, and use Pixi for workflows.
---

Barista runs all analysis code inside Apptainer/Singularity containers dispatched by [`run_container`](../../run_container), and uses [Pixi](https://pixi.sh/) for host-side Snakemake workflow orchestration.

## Prerequisites

- **Apptainer / Singularity** on the host (available on CERN `lxplus`, FNAL `cmslpc`, CMU `falcon`, PSC `bridges2`, and NCSA `delta`).
- **CVMFS** (`/cvmfs/unpacked.cern.ch`) for fast unpacked container images; if `/cvmfs` is unavailable, `run_container` falls back to pulling `docker://gitlab-registry.cern.ch/cms-cmu/barista:latest`.
- **CERN Grid Certificate** (for generating a VOMS proxy to read remote EOS/XRootD files).

> **Note:** A legacy Conda environment file exists at [`software/conda/environment.yml`](../../software/conda/environment.yml) for systems without Apptainer, but it is incomplete and not recommended.

## 1. Clone the Repositories

Clone `barista` and the analysis subrepository you need inside it:

```bash
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git
cd barista

# HH->4b and ttH->bb analysis
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/coffea4bees.git

# HH->bbWW analysis (optional)
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/bbreww.git
```

`coffea4bees/` and `bbreww/` are gitignored inside `barista/` and tracked as independent Git repositories. Commit and push changes inside each subrepository separately.

### CoReNet (ML Classifier Architecture)

No manual installation is needed for **[CoReNet](https://github.com/cms-cmu/CoReNet)**: `./run_container` reads the pinned commit SHA from `software/corenet_ref.txt`, downloads and caches it under `.corenet/<ref>/src` (gitignored), and automatically prepends it to `PYTHONPATH` inside the container. `bin/roast` and GitLab CI use the same pinned ref.

If you are actively developing CoReNet locally, clone it inside the `barista` root—`./run_container` automatically prefers `./CoReNet/src` over the cached tarball:

```bash
git clone https://github.com/cms-cmu/CoReNet.git
```

## 2. Container Execution (`./run_container`)

[`run_container`](../../run_container) auto-detects the host cluster (`cmslpc`, `lxplus`, `falcon`, `bridges2`, `delta`, etc.), binds the grid proxy and storage paths, and launches the requested environment:

| Command | Environment | Purpose |
|---|---|---|
| `./run_container` | Coffea analysis container | Open an interactive shell |
| `./run_container <cmd...>` | Coffea analysis container | Run a command (e.g. `python runner.py ...`) and exit |
| `./run_container dev [cmd...]` | Legacy Coffea 0.7 container | Coffea 0.7.30 / Python 3.10 compatibility |
| `./run_container combine [cmd...]` | CMS Combine container | Statistical inference and limit setting |
| `./run_container classifier [cmd...]` | Classifier GPU container | ML training and evaluation (submits HTCondor GPU job on `lxplus`) |
| `./run_container brilcalc [cmd...]` | `brilws` container | Luminosity calculations |
| `./run_container snakemake [opts]` | Host Pixi environment | Run Snakemake workflows (auto-injects cluster `--profile`) |

> **Agents:** Always run Python analysis code inside `./run_container`. Never run analysis processors or `runner.py` directly on the host Python.

### CERN `lxplus` One-Time Setup

On `lxplus`, run the one-time setup helper before submitting HTCondor Dask jobs, and optionally verify that Dask workers can reach the scheduler port (`8786` by default):

```bash
./run_container lxplus-setup
./run_container lxplus-check
```

## 3. Initialize Your VOMS Grid Proxy

Remote datasets on EOS (`root://cmseos.fnal.gov`, `root://eosuser.cern.ch`) require a valid CMS VOMS proxy. Generate it into `proxy/x509_proxy` inside the `barista` root:

```bash
./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy
```

`run_container` automatically binds `proxy/x509_proxy` and sets `X509_USER_PROXY` inside containers on cluster hosts. Never commit `proxy/x509_proxy` to Git.

> **Agents:** Never run `voms-proxy-init` on PSC Bridges-2 (worker nodes cannot reach external CERN VOMS servers and login nodes lack `/cvmfs`). Generate the proxy on `cmslpc` (or via `bin/roast proxy`) and sync `proxy/x509_proxy` to GPU clusters.

## 4. Pixi Environment (Snakemake)

Host-side workflow tools are managed in [`pixi.toml`](../../pixi.toml) (Snakemake `>=9.22.0,<10`, SLURM/HTCondor executor plugins, `hepdata`, and `docs`).

You do not need to install Pixi manually: `./run_container snakemake ...` installs Pixi if missing, runs `pixi install`, and auto-injects the matching cluster profile from `software/snakemake/profiles/`:

```bash
# Dry-run a Snakemake workflow
./run_container snakemake --snakefile coffea4bees/workflows/Snakefile_testCI.smk -n

# Rebuild the local .pixi environment if needed
./run_container snakemake --reinstall --help
```

On `cmslpc` with Dask/Condor batching, pass `--cores 4` (or `5`) rather than `16` to avoid Dask scheduler congestion.
