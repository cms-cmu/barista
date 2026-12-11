---
title: Google Cloud Platform (GCP / GKE)
description: Running GPU classifier phases on Google Kubernetes Engine (GKE) via bin/roast --gcp.
---

Barista supports running GPU classifier training and evaluation (`C`, `D`, `BKG_C`) on Google Kubernetes Engine (GKE) using `bin/roast --gcp`.

This is separate from [CMU ORCHARD](orchard.md), which runs single-GPU Slurm jobs on Google Cloud via `gcloud` IAP (`--train-on orchard`, `--eval-on orchard`).

## Usage with `bin/roast`

Pass `--gcp` when creating a roast to map GPU phases (`C`, `D`, `BKG_C`) to the GKE cluster instead of `falcon`:

```bash
bin/roast new --config coffea4bees/workflows/config/<config>.yml --phases B,C,C4,D,F --label <label> --gcp
bin/roast checkout <id> --host gcp
bin/roast submit <id> --step C -n
bin/roast submit <id> --step C
```

CPU phases (`A`, `B`, `C4`, `F`) still run on `cmslpc`.

## Architecture & Profile

- **Snakemake profile:** [`software/snakemake/profiles/gcp/config.yaml`](../../software/snakemake/profiles/gcp/config.yaml) uses `executor: cluster-generic` with [`software/kubernetes/nautilus_submit.py`](../../software/kubernetes/nautilus_submit.py), [`nautilus_status.py`](../../software/kubernetes/nautilus_status.py), and [`nautilus_cancel.py`](../../software/kubernetes/nautilus_cancel.py).
- **Resource mapping:** `train` requests `1` GPU and `10` CPUs; `evaluate` requests `1` GPU and `4` CPUs; non-GPU rules run locally on the submit machine.
- **Image:** Uses the Artifact Registry image configured under `hosts.gcp.image` in `roast` (default `us-central1-docker.pkg.dev/access-phy260193-607959/barista/barista:classifier_latest`, with `enable_cvmfs: False`).

## Authentication & One-Time Cluster Setup

- **Google Cloud auth:** `gcloud` login on `falcon` or `cmslpc` requires a browser + Duo 2FA. Ask the user to authenticate; never attempt interactive OAuth as an agent.
- **Cluster manifests:** [`software/kubernetes/gcp_setup.yaml`](../../software/kubernetes/gcp_setup.yaml) provisions:
  1. Namespace `cms-cmu` and ServiceAccount `roast-runner`.
  2. An in-cluster RWX NFSv4 server backed by a `100Gi` `standard-rwo` persistent disk.
  3. ReadWriteMany PV/PVC `cms-cmu-storage` (mounted at `/workspace`) and an optional `cvmfs` placeholder PVC.

## Storage & Grid Proxy Handling

- **Workspace & checkouts:** `roast checkout <id> --host gcp` syncs code into `/workspace/users/<user>/prod/<id>` on `cms-cmu-storage`.
- **VOMS proxy:** On Kubernetes hosts (`nautilus`, `gcp`), `bin/roast proxy` updates `<reference>/proxy/x509_proxy` inside the shared PVC rather than `~/.roast/x509_proxy`.

## Monitoring

Track GKE jobs with `roast`:

```bash
bin/roast status <id>
bin/roast monitor
```

> **Agents:** Keep `--gcp` GPU phases separated from CPU phases on `cmslpc`. Never attempt interactive `gcloud` login yourself.
