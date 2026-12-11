---
title: Environments & Containers
description: Container images, Pixi environments, Apptainer execution via run_container, and X.509 grid proxy handling.
---

Barista runs analysis, ML training, statistical inference, and luminosity tools inside Apptainer containers via [`run_container`](../../run_container), while workflow orchestration (`snakemake`, `docs`) runs in host-side [Pixi](../../pixi.toml) environments.

## Quick start

```bash
# Interactive shell in the default Coffea analysis container
./run_container

# Run a command inside the analysis container
./run_container python runner.py --help

# Open or run a command in the CMS Combine container
./run_container combine
./run_container combine combine -M AsymptoticLimits datacard.txt

# Run a command in the GPU classifier container
./run_container classifier python3 -c "import torch; print(torch.cuda.is_available())"

# Run Snakemake using the host Pixi environment (auto-injects cluster profile)
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseA.smk -n
```

## Containers

[`run_container`](../../run_container) resolves images from `/cvmfs/unpacked.cern.ch/` when `/cvmfs` is present (or via `cvmfsexec` on Delta), from `/ocean/projects/phy260026p/shared/images/*.sif` on Bridges-2, or falls back to pulling `docker://` images with Apptainer.

| Subcommand | Image | Purpose | Definition |
|---|---|---|---|
| *(default)* | `gitlab-registry.cern.ch/cms-cmu/barista:latest` | Coffea, Awkward Array, XRootD, `dask_lxplus`, analysis tools | [`Dockerfile_analysis`](../../software/dockerfiles/Dockerfile_analysis) |
| `dev` | `gitlab-registry.cern.ch/cms-cmu/barista:coffea0_7_latest` | Legacy Coffea `0.7.30` / Python `3.10` | [`Dockerfile_analysis_dev`](../../software/dockerfiles/Dockerfile_analysis_dev) |
| `classifier` | `gitlab-registry.cern.ch/cms-cmu/barista:classifier_latest` | PyTorch / CUDA GPU training and friend-tree evaluation (`--nv`) | [`ml/Dockerfile.ml`](../../software/dockerfiles/ml/Dockerfile.ml) |
| `combine` | `gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0` | CMS Combine (`CMSSW_14_1_0_pre4`, `combine v10.6.0`, `CombineHarvester v3.1.0`) | [`software/combine/apptainer_env.sh`](../../software/combine/apptainer_env.sh) |
| `brilcalc` | `gitlab-registry.cern.ch/cms-cloud/brilws-docker:latest` | CMS luminosity calculation (`brilcalc`) | — |

Override the default analysis image with `COFFEA_IMAGE`:

```bash
COFFEA_IMAGE=docker://gitlab-registry.cern.ch/cms-cmu/barista:latest ./run_container
```

On Falcon, `./run_container classifier <cmd>` automatically submits `<cmd>` as a Slurm GPU job (`--gres=mps:20`) using [`software/slurm/slurm.conf`](../../software/slurm/slurm.conf). On lxplus, it submits an HTCondor GPU job via [`software/condor/submit_classifier_lxplus.sh`](../../software/condor/submit_classifier_lxplus.sh). Without `<cmd>`, it opens an interactive GPU session on Falcon, Bridges-2, or Delta.

> **Agents:** Always run `./run_container` commands on a cluster (`cmslpc`, `lxplus`, `falcon`, `bridges2`, or `delta`) rather than locally.

## Pixi environments

Host-side orchestration and lightweight tools are defined in [`pixi.toml`](../../pixi.toml). `./run_container snakemake` installs Pixi automatically if missing:

- `cmslpc`: `/uscms_data/d3/$USER/.pixi`
- `lxplus`: `/afs/cern.ch/work/<initial>/<user>/.pixi` (override with `BARISTA_PIXI_DIR`)
- `delta`: `/projects/<project>/$USER/.pixi`
- Other hosts: `~/.pixi`

| Environment | Purpose | Usage |
|---|---|---|
| `default` | Snakemake (`>=9.22.0,<10`), Slurm/HTCondor/cluster-generic plugins, `xrootd`, `fsspec-xrootd`, `snkmt`, `graphviz` | `./run_container snakemake ...` (or `pixi run snakemake ...`) |
| `nautilus` | `snakemake`, `pyyaml`, `kubernetes-client` for NRP Nautilus / GKE orchestrators | `pixi run -e nautilus ...` |
| `hepdata` | `hepdata-validator`, `hepdata-lib` | `pixi run -e hepdata validate ...` |
| `ci` | Lightweight workflow validation (`python`, `snakemake`) | `pixi run -e ci ...` |
| `docs` | Astro + Starlight documentation (`nodejs>=22`) | `pixi run -e docs docs-dev` / `docs-build` |

To wipe and reinstall the local `.pixi` environment:

```bash
./run_container snakemake --reinstall -s <snakefile> -n
```

> **Agents:** On `cmslpc`, pass `--cores 4` or `--cores 5` to Snakemake (avoid `--cores 16`) so Dask/Condor worker scheduling does not congest the event loop.

## Grid proxy handling

XRootD reads and writes to EOS require a valid VOMS proxy at `proxy/x509_proxy` (git-ignored). [`run_container`](../../run_container) binds `proxy/x509_proxy` and exports `X509_USER_PROXY` on `cmslpc`, `lxplus`, `falcon`, `rogue`, `bridges2`, and `delta`.

Create or renew the proxy on `cmslpc` or `lxplus`:

```bash
./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy
```

To distribute the proxy across configured remote hosts (`~/.roast/x509_proxy` and checkout `proxy/x509_proxy`):

```bash
bin/roast proxy
```

> **Agents:** Never run `voms-proxy-init` on Bridges-2, ORCHARD, or Delta — their login/worker nodes lack CERN VOMS reachability or `/cvmfs` VOMS client setups. Generate the proxy on `cmslpc` or `lxplus` and push it via Mutagen or `bin/roast proxy`.

## Legacy Conda environment (not recommended)

[`software/conda/environment.yml`](../../software/conda/environment.yml) is maintained only as a legacy fallback for systems where Apptainer/Singularity is unavailable. Some container-only tools (such as CMS Combine and `dask_lxplus`) are not covered.
