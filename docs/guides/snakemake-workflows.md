---
title: Snakemake Workflows Guide
description: Running barista and coffea4bees Snakemake workflows via bin/roast, cluster profiles, and GitLab CI definitions.
---

Barista orchestrates all multi-step analysis pipelines with Snakemake. Production runs use [`bin/roast`](../../src/tools/README.md#roastpy) (which pins git SHAs, creates isolated host checkouts, and runs Snakemake inside detached `tmux` sessions), while development runs invoke `snakemake` directly on `cmslpc` or GPU clusters.

## Cluster Profiles (`software/snakemake/profiles/`)

| Profile | Host / Backend | Use Case |
|---|---|---|
| `lpc` | `cmslpc` (local driver + Condor via `runner.py`) | CPU processor passes, JCM, FvT closure, friend trees |
| `lpc_combine` | `cmslpc` (HTCondor via `submit_wrapper.py`) | Combine fits, likelihood scans, GoF, impacts |
| `lpc_gpu` | `cmslpc` GPU | GPU tasks on LPC |
| `falcon` | CMU Falcon (SLURM + Apptainer `--nv`) | Phase C (FvT) and Phase D (SvB) GPU training/eval |
| `bridges2` | PSC Bridges-2 (SLURM `RM-shared` / `GPU-shared`) | GPU training/eval on Bridges-2 |
| `delta` | NCSA Delta (SLURM) | GPU/CPU runs on Delta |
| `nautilus` | Nautilus (Kubernetes) | GPU training/eval on Nautilus |
| `lxplus` / `lxplus_gpu` | CERN LXPLUS | CPU/GPU runs on LXPLUS |
| `ci` | GitLab CI | CI workflow validation |

> **Agents:** Always run CPU workflows and Snakemake dry-runs (`-n`) on `cmslpc`, never locally. On `cmslpc` with Dask/Condor batching, always pass `--cores 4` (or `5`) to avoid Dask scheduler event-loop congestion.

---

## Production Runs with `bin/roast`

```bash
# 1. Create a roast from a workflow config
bin/roast new --config coffea4bees/workflows/config/HH4b_Run2.yml --phases B,C,C4,D,F --label my_run

# 2. Check out pinned SHAs on target hosts
bin/roast checkout <id>

# 3. Always dry-run first, then submit
bin/roast submit <id> --step B -n
bin/roast submit <id> --step B

# 4. Monitor status and batch jobs
bin/roast status <id>
bin/roast monitor <id>
```

> **Agents:** Phase C has two mandatory steps: `C` (GPU training & evaluation on `falcon`/`bridges2`) and `C4` (CPU data closure on `cmslpc` via `Snakefile_PhaseC_4_FvT_closure.smk`). Always run both `C` and `C4`. Never train FvT in the Signal Region (SR); FvT is trained strictly in the Sideband (SB).

---

## Direct Snakemake Execution (Development)

Run from the repository root on the target cluster:

```bash
# Dry-run
snakemake -s coffea4bees/workflows/Snakefile_PhaseB.smk \
    --configfile coffea4bees/workflows/config/HH4b_Run2.yml \
    --profile software/snakemake/profiles/lpc \
    -n

# Execute on cmslpc (4 cores)
snakemake -s coffea4bees/workflows/Snakefile_PhaseB.smk \
    --configfile coffea4bees/workflows/config/HH4b_Run2.yml \
    --profile software/snakemake/profiles/lpc \
    --cores 4
```

For GPU training on `falcon` or `bridges2`:

```bash
snakemake -s coffea4bees/workflows/Snakefile_PhaseC.smk \
    --configfile coffea4bees/workflows/config/HH4b_Run2.yml \
    --profile software/snakemake/profiles/falcon \
    --jobs 4
```

---

## `coffea4bees` Analysis Phases

| Phase | Snakefile(s) | Host | Summary |
|---|---|---|---|
| **A** | `Snakefile_PhaseA.smk` (`_1_skimmer`, `_2_trigWeights`, `_3_trigValidation`) | `cmslpc` | NanoAOD $\to$ PicoAOD skimming and trigger scale factors |
| **B** | `Snakefile_PhaseB.smk` (`_1_computeJCM`, `_2_make_classifier_friendtree`, `_3_validation`, `_4_dilepttbar`) | `cmslpc` | JCM calibration in SB and classifier-input friend trees |
| **C** | `Snakefile_PhaseC.smk` (`_1_inputs`, `_2_train`, `_3_evaluate`) | `falcon` / `bridges2` | FvT 3-fold training and EOS friend-tree evaluation |
| **C4** | `Snakefile_PhaseC_4_FvT_closure.smk` | `cmslpc` | FvT data closure in SB, plots, and cutflow verification |
| **D** | `Snakefile_PhaseD.smk` (`_1_inputs`, `_2_train`, `_3_evaluate`) | `falcon` / `bridges2` | SvB training and EOS friend-tree evaluation |
| **F** | `Snakefile_PhaseF.smk` (`_1_analysis`, `_2_stats`) | `cmslpc` | Full processor pass, cutflow checks, plots, and Combine stats |

Background and full-systematics pipelines are in `coffea4bees/workflows/Snakefile_bkg_syst_*.smk` and `Snakefile_MakeMixedData*.smk` (see [`coffea4bees/workflows/README.md`](../../coffea4bees/workflows/README.md)).

---

## GitLab CI Workflows (`src/workflows/`)

- [`src/workflows/Snakefile_testCI`](../../src/workflows/Snakefile_testCI): CI smoke-test Snakefile running `code-hist-collection.sh`, `code-kappa-framework.sh`, `skimmer-basic-test.sh`, and `classifier-friendtree.sh`.
- [`src/workflows/gitlab-CI/`](../../src/workflows/gitlab-CI/stages_code.yml): shared GitLab CI stage templates (`stages_code.yml`, `stages_proxy.yml`).
