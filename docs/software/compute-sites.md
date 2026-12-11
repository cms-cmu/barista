---
title: Compute Sites & Profiles
description: Where each analysis stage runs across cmslpc, lxplus, Falcon, Bridges-2, Nautilus, GCP (GKE), ORCHARD, and Delta, plus Dask and Snakemake cluster profiles.
---

Barista splits workloads across CPU/HTCondor sites, GPU/Slurm clusters, and Kubernetes/cloud backends. [`run_container`](../../run_container) detects the host via `detect_cluster_profile()` and configures Apptainer binds, Dask backends, and Snakemake profiles automatically.

## What runs where

| Site | Scheduler / Backend | Primary Role | Notes |
|---|---|---|---|
| `cmslpc` (FNAL) | HTCondor (`lpcjobqueue`, `cluster-generic`) | CPU skimming, friend trees, `C4` closure, Combine (`F`), `runner.py --condor` | Interactive node runs Snakemake driver; Dask workers and Combine jobs go to HTCondor |
| `lxplus` (CERN) | HTCondor (`dask_lxplus`, `lxplus_condor_submit.py`) | CPU analysis (`--condor`), GPU training/eval (`lxplus_gpu`) | Uses `MY.SingularityImage` + `MY.SendCredential`; worker logs stage to EOS |
| `falcon` (CMU) | Slurm (`executor: slurm`, `SLURMCluster`) | GPU classifier training/eval (`C`, `D`, `BKG_C`), local Slurm Dask (`--slurm`) | No HTCondor; login-node watchdog kills processes >60% CPU or 4 GB RAM |
| `bridges2` (PSC) | Slurm (`executor: slurm`, `SLURMCluster`) | GPU training (`GPU-shared`) and CPU (`RM-shared`) fallback | Uses shared `.sif` images in `/ocean/projects/phy260026p/shared/images/` |
| `nautilus` (NRP) | Kubernetes (`nautilus_submit.py`) | GPU classifier training/eval (`train`, `evaluate`, `evaluate_split`) | Uses shared CephFS PVC; non-GPU rules run locally on submit pod/machine |
| `gcp` (Google Cloud GKE) | Kubernetes (`nautilus_submit.py`) | GPU classifier training/eval (`--gcp`) | Uses `cms-cmu-storage` NFS PVC on GKE; see [gcp.md](gcp.md) |
| `orchard` (CMU ORCHARD) | Slurm on Google Cloud via `gcloud` IAP (`remote_train.py`) | Single-GPU H100 classifier training/eval (`--train-on orchard`, `--eval-on orchard`) | Driven from `cmslpc` or `falcon`; see [orchard.md](orchard.md) |
| `delta` (NCSA) | Slurm via EOS spool + pull agent (`remote.py`) or whole-step Slurm | GPU classifier training (`--train-on delta`) or full phases (`--delta`) | Requires Duo on login; see [delta.md](delta.md) |

> **Agents:** Keep all CPU analysis, skimming, friend-tree production, `C4` closure, and Snakemake dry-runs (`-n`) on `cmslpc` (with `--cores 4` or `5`). Never run `voms-proxy-init` on Bridges-2, ORCHARD, or Delta.

## Snakemake profiles

Profiles live under [`software/snakemake/profiles/`](../../software/snakemake/profiles/). When running `./run_container snakemake ...` without `--profile`, [`run_container`](../../run_container) selects `<cluster>` automatically, and upgrades it to:
- `<cluster>_combine` for Combine/stat-analysis workflows (`*combine.smk*`, `*stat_analysis*`, `*Snakefile_combine*`)
- `<cluster>_gpu` for classifier training/evaluation workflows (`src/classifier/workflow/Snakefile`, `*PhaseC_2*`, `*PhaseC_3*`, `*PhaseD_2*`, `*PhaseD_3*`, `*PhaseE_4*`, `*_training.smk`, `*_train.smk`, `*Snakefile_PhaseC.smk`, `*Snakefile_PhaseD.smk`)

| Profile | Executor | Target / Purpose |
|---|---|---|
| [`lpc`](../../software/snakemake/profiles/lpc/config.yaml) | local + Apptainer | Runs rules on LPC interactive node; `runner.py` submits HTCondor Dask workers |
| [`lpc_combine`](../../software/snakemake/profiles/lpc_combine/config.yaml) | `cluster-generic` ([`submit_wrapper.py`](../../software/snakemake/scripts/submit_wrapper.py)) | Submits Combine rules to LPC HTCondor (`condor_rm` cancel, up to 30 jobs) |
| [`lpc_gpu`](../../software/snakemake/profiles/lpc_gpu/config.yaml) | local + Apptainer (`--nv`) | LPC GPU nodes (`cmslpcgpu1`) |
| [`lxplus`](../../software/snakemake/profiles/lxplus/config.yaml) | local + Apptainer | Runs rules on lxplus node; `runner.py --condor` uses `dask_lxplus` |
| [`lxplus_gpu`](../../software/snakemake/profiles/lxplus_gpu/config.yaml) | `cluster-generic` ([`lxplus_condor_submit.py`](../../software/snakemake/scripts/lxplus_condor_submit.py)) | Submits GPU rules to CERN HTCondor; remaining rules run locally |
| [`falcon`](../../software/snakemake/profiles/falcon/config.yaml) | `slurm` + Apptainer (`--nv`) | Submits rules to Falcon Slurm (`work` partition, default `8h`, `16000` MB) |
| [`bridges2`](../../software/snakemake/profiles/bridges2/config.yaml) | `slurm` + Apptainer (`--nv`) | CPU rules on `RM-shared`, GPU rules on `GPU-shared` (`phy260026p` account) |
| [`delta`](../../software/snakemake/profiles/delta/config.yaml) | `slurm` + Apptainer (`--nv`) | GPU rules on `gpuA100x4`/`gpuA40x4` (`-delta-gpu`), CPU rules on `cpu` (`-delta-cpu`) |
| [`nautilus`](../../software/snakemake/profiles/nautilus/config.yaml) | `cluster-generic` ([`nautilus_submit.py`](../../software/kubernetes/nautilus_submit.py)) | Submits GPU rules as Kubernetes Jobs on NRP Nautilus |
| [`gcp`](../../software/snakemake/profiles/gcp/config.yaml) | `cluster-generic` (`nautilus_submit.py`) | Submits GPU rules as Kubernetes Jobs on GKE (`cms-cmu-storage` NFS) |
| [`rogue`](../../software/snakemake/profiles/rogue/config.yaml) | local + Apptainer | CMU Rogue cluster binds |
| [`ci`](../../software/snakemake/profiles/ci/config.yaml) | local | GitLab CI runners |
| [`default`](../../software/snakemake/profiles/default/config.yaml) | local | Fallback for unknown hosts |

## Site-specific Dask & batch details

### FNAL LPC (`cmslpc`)

- **Storage & Pixi:** Binds `/uscmst1b_scratch` and `/uscms_data`; Pixi is stored in `/uscms_data/d3/$USER/.pixi`.
- **Dask over HTCondor:** `runner.py --condor` (see [`src/runner/cluster.py`](../../src/runner/cluster.py)) uses `lpcjobqueue.LPCCondorCluster`. `run_container` bootstraps `.bashrc` and `.cmslpc-local-conf` automatically.
- **Shared Dask daemon:** Passing `--shared-dask` (or `shared_dask: true` in the runner YAML) spawns a single persistent Dask scheduler per workspace hash (`/tmp/barista_<user>/dask_scheduler_<hash>.json`) reused across Snakemake rules.

### CERN `lxplus`

- **One-time setup:** Run `./run_container lxplus-setup` (creates EOS scratch dirs under `/eos/cms/store/group/phys_higgs/ttHbb/<user>/4b/barista_scratch`, stores batch Kerberos credentials via `condor_store_cred`, and installs `dask_lxplus` into `.lxplus_site` if absent from the image) and create a grid proxy:
  ```bash
  ./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy
  ```
- **Dask over HTCondor (`dask_lxplus`):** `runner.py --condor` auto-detects `lxplus` (`--condor-site lxplus` forces it) and uses `CernCluster`. Code tarballs are staged once on EOS and fetched by workers via XRootD; worker logs are written to `<lxplus_eos_scratch>/condor_logs/`.
- **Firewall & port `8786`:** CERN opens TCP port `8786` for inbound worker connections on most `lxplus` nodes, though some nodes block it. Verify from a batch job with:
  ```bash
  ./run_container lxplus-check
  ```
  Keep `lxplus_scheduler_port: 8786` and prefer `--shared-dask` so one scheduler uses it.
- **Kerberos & long sessions:** `run_container` copies your Kerberos cache to `/tmp/$USER/krb5cc_barista` (~24 h lifetime; renew with `kinit -R` or `kinit` and run any `./run_container` command to refresh). Because `lxplus` kills user processes at logout (`KillUserProcesses=yes`), run long productions inside `systemd-run`:
  ```bash
  systemd-run --user --scope -- tmux new-session -d -s <name> "<command>"
  ```
- **GPU jobs:** `./run_container classifier <cmd>` calls [`submit_classifier_lxplus.sh`](../../software/condor/submit_classifier_lxplus.sh). Keep `CONDOR_LOG_DIR` on AFS (CERN schedds reject `/eos` paths for executables/logs) and keep `CONDOR_REQUEST_MEMORY <= 48GB` for 1-GPU A100 jobs (schedds scale `RequestCpus` to `RequestMemory / 3 GB`).

### CMU `falcon`

- **Slurm Dask (`--slurm`):** On the login node, `./run_container python runner.py ... --slurm` submits the Dask scheduler as an `sbatch` job and spawns workers via `SLURMCluster` using [`software/slurm/dask-worker-python`](../../software/slurm/dask-worker-python). Optional dashboard tunnel: `DASK_DASHBOARD_PORT=10200 ./run_container python runner.py ... --slurm`.
- **MPS & QoS:** The `falcon` Snakemake profile defaults to `work` partition and `light` QoS. Jobs requesting `>25` MPS must set `qos="medium"` or higher (admin policy reaps `>25` MPS jobs left on `light`).
- **Login-node watchdog:** Never run heavy Snakemake rules or `remote_train.py --bootstrap` on the Falcon login node (processes exceeding 60% CPU or 4 GB RAM are killed).

### PSC `bridges2`

- **Interactive wrapper:** Running `./run_container` or `./run_container snakemake ...` from a login node automatically wraps execution in `srun --pty --partition=RM-shared` (or `GPU-shared` for `classifier`).
- **Slurm Dask (`--slurm`):** Uses `SLURMCluster` on `RM-shared` with `SLURM_ACCOUNT` (default `phy260026p` in the Snakemake profile).
- **Proxy:** Generate the grid proxy on `cmslpc` or `lxplus` and sync/push it to `proxy/x509_proxy`.

### NRP `nautilus`

- GPU rules (`train`, `evaluate`, `evaluate_split`) are submitted as Kubernetes Jobs via [`software/kubernetes/nautilus_submit.py`](../../software/kubernetes/nautilus_submit.py) (status/cancel via `nautilus_status.py` / `nautilus_cancel.py`) mounting the shared CephFS PVC. Use `pixi run -e nautilus ...` for the orchestrator environment.
