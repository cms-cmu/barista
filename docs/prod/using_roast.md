---
title: Using Roast
description: Reproducible production runs of barista Snakemake workflows across LPC, Falcon, ORCHARD, Delta, Bridges-2, Nautilus, GCP, and lxplus.
---

`roast` (`bin/roast`) runs analysis workflows as **production batches** whose results trace back to the exact commits and configuration that produced them, and publishes those results to FNAL EOS and CERNBox.

A *roast* pins three things: a `barista` commit, a `coffea4bees` commit, and a merged workflow configuration. It creates an **isolated git checkout on each machine** outside your Mutagen-synced development trees, runs the Snakemake phases there, and publishes the products.

Every roast has an ID of the form `<label>_<YYYYMMDD>_<barista7>-<coffea4bees7>`, for example `nominal_run3_20260919_a180b1a-a16559c`. Any unique prefix of an ID works as a CLI argument.

Finished roasts are listed in the [Roast Dashboard](index.md). For the complete flag-by-flag CLI reference, see [Roast CLI Reference](../reference/roast-cli.md).

> **Agents:** Production analyses must always be executed via `bin/roast` and native Snakemake workflows—never via ad-hoc Python orchestrators or manual submission loops.

---

## One-time setup

Initialize `~/.config/roast/config.json`:

```bash
bin/roast init --cmslpc-user <user> --falcon-user <user> \
               --cern-user <user> --owner "Your Name"
```

Key fields in `~/.config/roast/config.json`:

* `hosts.cmslpc.ssh` defaults to `<user>@cmslpc-el9.fnal.gov` (the round-robin gateway). Each roast remembers the interactive node its checkout landed on for its driver process and `tmux` window; the filesystem and HTCondor schedds are shared across LPC interactive nodes. If a roast's node goes down, `submit` or `resume` moves it to a live node. Pass `--cmslpc-node <node>` to `init` only if you want to pin every roast to one node.
* `hosts.<host>.reference` points to your existing `barista` clone on each machine. New roast checkouts clone from it locally, which is much faster than cloning from GitLab.
* `eos` (`url` and `path`) and `cernbox` (`eos_path` and `url`) define where `{eos_prod}` and `{web_prod}` resolve.

### Grid proxy

Renew your VOMS grid proxy about once a week:

```bash
bin/roast proxy            # run voms-proxy-init on cmslpc and copy to other hosts
bin/roast proxy --check    # check remaining lifetime on all configured hosts
bin/roast proxy --push     # copy existing proxy without creating a new one (--to falcon,delta)
```

On `cmslpc`, `voms-proxy-init` writes to node-local `/tmp`, so `roast proxy` also stores a copy at `~/.roast/x509_proxy` on shared home and copies it to every configured host (`~/.roast/x509_proxy` and `<reference>/proxy/x509_proxy`, which `run_container` binds). On Kubernetes hosts (`nautilus`, `gcp`), only `<reference>/proxy/x509_proxy` is updated.

---

## Production lifecycle

```
[0. validate] ──▶ [1. new] ──▶ [2. checkout] ──▶ [3. submit -n] ──▶ [4. submit]
                                                                         │
[9. clean / rm] ◀── [8. commit] ◀── [7. publish] ◀── [6. archive] ◀── [5. status / monitor]
```

| Step | Command | Purpose |
|---|---|---|
| **0. Validate** | `bin/roast validate <config.yml>` | Audits YAML for `base:` layering, duplicate/divergent keys, dataset sync, era alignment, and missing files. |
| **1. Create manifest** | `bin/roast new --config <config.yml> --phases ...` | Pins `barista` and `coffea4bees` `HEAD` SHAs, merges `base:` configs, and writes `roasts/<id>/roast.json`. |
| **2. Host checkouts** | `bin/roast checkout <id> [--host <host>]` | Clones isolated checkouts at the pinned SHAs on each host. |
| **3. Dry-run** | `bin/roast submit <id> --step <step> -n` | Builds the Snakemake DAG and prints job counts without running jobs. |
| **4. Submit** | `bin/roast submit <id> --step <step>` | Launches detached `tmux` driver; saves `logs/<step>_rulegraph.svg` and `logs/<step>_summary.txt`. |
| **5. Monitor** | `bin/roast status <id>` / `bin/roast monitor` | Tracks driver state, Condor workers, Slurm jobs, or Kubernetes pods. |
| **6. Archive** | `bin/roast archive <id>` | Copies merged heavy products (`.coffea`, `.root`, `.yml`, `.json`, `.pkl`) to FNAL EOS. |
| **7. Publish** | `bin/roast publish <id>` | Copies plots/logs to CERNBox and writes the cupping note under `docs/prod/`. |
| **8. Commit** | `bin/roast commit <id> [--push]` | Selectively stages and commits `roasts/<id>/`. |
| **9. Housekeeping** | `bin/roast clean <id> --yes` | Removes host checkouts after verifying `exit=0`, archive, and publish; keeps manifest and results. |

> **Agents:** **Step C lifecycle rule:** Phase `C` (FvT GPU training and friend-tree evaluation) is incomplete without `C4` (`Snakefile_PhaseC_4_FvT_closure.smk` on `cmslpc`). Always run both `C` and `C4` (and `BKG_C` + `BKG_C4`). **Blinding rule:** FvT models (nominal and `bkg_syst`) are trained **strictly in the Sideband (SB)**—never inspect data or `mixeddata` 4b in the Signal Region (SR) for FvT.

---

## 0. Preflight configuration validation

Before creating a roast, validate the workflow YAML (`src/tools/validate_config.py`):

```bash
bin/roast validate coffea4bees/workflows/config/nominal_run3.yml
bin/roast validate coffea4bees/workflows/config/nominal_run3.yml --strict
bin/roast validate --all
```

The validator checks:

* **Single-master `base:` layering:** Non-base configs under `coffea4bees/workflows/config/` must inherit only from `*_base.yml` or `workflows/config/base/`.
* **Schema & typos:** Unknown top-level keys and analysis channel sanity.
* **Dataset consistency:** Signal samples in `analysis_config` are covered in `classifier_inputs.datasets`, and `ttbar` datasets in `fvt_closure` align with `classifier_inputs.datasets`.
* **Era consistency:** Top-level `year_eras` matches nested `eras` in classifier settings.
* **Reference & path integrity:** Selection configs, friend trees, and weight files exist.

`bin/roast new` runs validation automatically and blocks creation on fatal errors (use `--no-validate` only if strictly necessary, or `--strict` to treat warnings as errors).

---

## 1. Creating and running a roast

Commit and push your changes first—`roast new` records `HEAD`, not uncommitted working-tree edits:

```bash
bin/roast new --config coffea4bees/workflows/config/HH4b_Run2.yml \
              --phases B,C,C4,D,F --label nominal_run2
bin/roast checkout <id> --host cmslpc
bin/roast submit   <id> --step B -n        # dry run: build DAG, run nothing
bin/roast submit   <id> --step B -t        # small test slice, writes to output/<label>_test/
bin/roast submit   <id> --step B           # full production run
```

* Use `--workflow <name>` (e.g. `nominal`, `full`, `bkg_syst`, `bkg_syst_full`, `full_syst` from `coffea4bees/workflows/workflows.yml`) instead of listing `--phases` manually. Note that `C` expands to `["C", "C4"]` and `BKG_C` expands to `["BKG_C", "BKG_C4"]`.
* For workflows outside the phase registry, pass `--step host:Snakefile[:targets]`, e.g.:
  ```bash
  bin/roast new --config coffea4bees/workflows/config/nominal_run3.yml --label svb_train \
    --step falcon:coffea4bees/workflows/Snakefile_Run3_SvB_training.smk
  ```
* To reproduce an existing roast with different commits, pass `--barista <sha>` and `--coffea4bees <sha>`.

### Visual DAG rulegraphs and summaries

On every `submit`, `roast` captures `snakemake --rulegraph | dot -Tsvg` into `logs/<step>_rulegraph.svg`, and on `exit=0` captures `snakemake --summary` into `logs/<step>_summary.txt`. `roast publish` embeds these SVGs into the CERNBox summary page.

### Placeholders and `base:` layering

* **User-scoped placeholders:** Configs in git use `{eos_prod}` and `{web_prod}`. `roast submit` resolves them at submit time from `~/.config/roast/config.json` and records the resolved values in `roasts/<id>/roast.json`.
* **Run-scoped `{roast_id}`:** `roast submit` passes `--config roast_id=<id>` so friend trees and handoffs write to run-specific EOS paths instead of overwriting earlier runs.
* **Variant configs (`base:`):** A config with a top-level `base:` (such as [nominal_run3_quadjet_run2.yml](../../coffea4bees/workflows/config/nominal_run3_quadjet_run2.yml)) is recursively merged over its base by `roast new` and saved as a self-contained `roasts/<id>/config.yml` (with base SHAs recorded in `roast.json`).

---

A roast can run entirely on lxplus, with no account at LPC or CMU: the processor phases use
CERN HTCondor through `dask_lxplus`, and the classifier rules of phases C and D are submitted as
HTCondor jobs: the trainings on GPU nodes, the evaluations on ordinary CPU slots (they take
minutes there, and CPU slots do not have the hours-long GPU queue). `run_container` picks the `lxplus` or `lxplus_gpu` Snakemake
profile per Snakefile, so nothing in the workflow config changes.

```bash
# once (from the barista tree on lxplus: it becomes the reference tree)
bin/roast init --lxplus-user <cern-user> --cern-user <cern-user> --owner "Your Name" \
               --eos-path "/eos/cms/store/group/<your area>/{analysis}_prod"
./run_container lxplus-setup            # once per reference tree: EOS scratch, interim dask_lxplus

bin/roast new --config coffea4bees/workflows/config/<config>.yml --phases B,C,D,F --lxplus
bin/roast checkout <id>                 # lands on one lxplusNNN, which the roast remembers
bin/roast submit <id> --step B          # as on any other host
```

`--lxplus` moves every phase that the workflow registry puts on cmslpc or falcon to lxplus. For a
workflow without phases, name the host in `--step lxplus:<snakefile>`. Everything else (`status`,
`log`, `attach`, `resume`, `publish`, `archive`, `clean`, `rm`) works as on the other hosts; with
only lxplus set up, `roast proxy` creates the grid proxy there.

What `roast init --lxplus-user` writes, and what to check in `~/.config/roast/config.json`:

* `hosts.lxplus.ssh` is the `lxplus.cern.ch` alias. As with the LPC gateway, each roast is pinned
  to the node its checkout lands on. `--lxplus-node lxplus954` pins every roast to one node.
* `hosts.lxplus.prod_root` (default `/afs/cern.ch/work/<x>/<user>/{analysis}/prod`, change the
  base with `--lxplus-work`) must be visible from every lxplus node: AFS or EOS, never `/tmp`.
  A checkout is about 1 GB; the AFS work quota is what limits how many roasts you can keep, so
  `roast clean` finished ones.
* `hosts.lxplus.reference` is the barista clone that checkouts are cloned from (default: the tree
  `init` is run from).
* `hosts.lxplus.env` is exported by every step: the Snakemake and pixi caches go to `/tmp` (the
  AFS home quota is small), and `BARISTA_LXPLUS_SITE` points at the interim `dask_lxplus` that
  `lxplus-setup` installs (`--lxplus-site` if yours is elsewhere).
* `eos.url` / `eos.path` are where `{eos_prod}` and `roast archive` write: with `--lxplus-user`
  alone the server is `root://eoscms.cern.ch`, and the path is yours to give (`--eos-path`).

What roast does differently there, and why:

* **Kerberos instead of ssh keys.** Every connection delegates your ticket (`kinit` first when you
  run roast from a laptop), because the roast lives on AFS and a login without a ticket cannot
  read it.
* **Its own tmux server.** lxplus kills every process of a login session when the session ends.
  The roast sessions therefore live in a separate tmux server (`tmux -L roast`), started in a
  systemd user scope with its own AFS token, which survives a logout. Use `roast attach`, or
  `tmux -L roast attach` on the node; a plain `tmux ls` does not show them.
* **Credentials have to be refreshed.** A Kerberos ticket lasts about a day. `roast status` (and
  `submit`, `resume`) pass your current ticket to the node and renew the AFS token of the running
  roast, so look at a long step at least once a day from a session with a fresh ticket. `submit`
  warns when the ticket on the node has less than 12 hours left.
* **The dask scheduler port is checked at checkout.** Workers reach the scheduler on port 8786 of
  the node the roast is pinned to. Some nodes block that port for the batch system, and on a
  shared node it can be taken by someone else's scheduler. `checkout` tests the node with a probe
  job (1-3 minutes) and moves the roast to another node of the pool if needed;
  `--no-port-check` skips the test.
* **`status` shows only this roast's jobs**: the dask workers of its scheduler and the jobs of its
  classifier rules ("rule jobs").
  Other jobs you have in the CERN queue are not listed.
* **pixi environments.** With pixi's `detached-environments` (useful on AFS) each checkout gets its
  own Snakemake environment, over a GB, outside the roast directory. `clean` and `rm` remove it
  together with the checkout.

### GPU training and evaluation on CMU ORCHARD

The classifier trainings and evaluations of a roast can run on the CMU ORCHARD H100s while the rest
of every step stays on its usual host. A nominal Run-3 2025 FvT trains in 2 h 08 min there, against
3 h 10 min on a falcon MPS share. How it works, and the cluster itself:
[Classifier training on the CMU ORCHARD cluster](../software/orchard.md).

```bash
# trainings (and evaluations) on ORCHARD, the rest of C/D on falcon
## Compute targets

Default phase-to-host mapping from [workflows.yml](../../coffea4bees/workflows/workflows.yml):

| Phase | Default host | Alternate GPU / full-host flags |
|---|---|---|
| `A`, `B`, `B4`, `C4`, `F`, `BKG_AB`, `BKG_C4`, `BKG_F`, `FULL_SYST` | `cmslpc` | `--lxplus` |
| `C`, `D`, `BKG_C` | `falcon` | `--cmslpc`, `--train-on`/`--eval-on {orchard,delta}`, `--bridges2`, `--delta`, `--nautilus`, `--gcp`, `--lxplus` |

> **Agents:** Falcon's login node runs `/usr/local/bin/falcon-watchdog.sh`, which kills any process exceeding 60% CPU or 4 GB RAM. Drive large DAGs (such as `C`, `D`, or `BKG_C`) from `cmslpc` using `--cmslpc` (which delegates trainings/evaluations to ORCHARD or Delta) rather than running the Snakemake driver on Falcon's login node.

### CMU ORCHARD (`--train-on orchard`, `--eval-on orchard`, `--cmslpc`)

Classifier trainings and evaluations can run on CMU ORCHARD H100s while the rest of the step stays on `cmslpc` or `falcon` (see [ORCHARD documentation](../software/orchard.md)):

```bash
# Driver on falcon, trainings and evaluations on ORCHARD
bin/roast new --config coffea4bees/workflows/config/<config>.yml --phases B,C,C4,D,F \
    --train-on orchard --eval-on orchard

# Driver on cmslpc (recommended for large DAGs like BKG_C), trainings & evals on ORCHARD
bin/roast new --config coffea4bees/workflows/config/<config>.yml --phases B,C,C4,D,F --cmslpc

# Switch an existing roast (saved in roast.json; pass `host` to revert)
bin/roast submit <id> --step C --train-on orchard --eval-on orchard
```

Pre-flight checks before submitting to ORCHARD:

1. **gcloud auth on the driver host:** `ssh <host> '~/google-cloud-sdk/bin/gcloud compute ssh orchard-login-001 --zone us-central1-c --project cmu-gpu-cloud --tunnel-through-iap --command hostname'` must print `orchard-login-001`. If not, the user must run `gcloud auth login <andrew-id>@andrew.cmu.edu --no-launch-browser` interactively (browser + Duo 2FA).
2. **Grid proxy on ORCHARD:** `bin/roast proxy --check` (refresh with `bin/roast proxy` or `bin/roast proxy --push --to orchard`).
3. **Classifier image on ORCHARD:** `/project/community` is wiped every two weeks; if missing, run `software/orchard/setup_image.sh` on ORCHARD.

`software/orchard/remote_train.py` ships missing commits, submits Slurm jobs (`general` queue: 1 running job per user, 4 h default wall time with automatic epoch-checkpointed requeue up to 12 h; set `orchard: {eval_time: "8:00:00"}` in config for long evaluations), and copies `train.log` and `yields_loaded.json` back. If the driver stops, `bin/roast resume` reattaches via `output/<model>/orchard.json` instead of submitting a duplicate job. ORCHARD maintenance is Wednesdays 10:00–14:00.

### NCSA Delta (`--delta`, `--train-on delta`, `--eval-on delta`)

Delta (A100s) can run either only trainings/evaluations (`--train-on delta --eval-on delta` via the EOS spool + pull agent) or the entire GPU step (`roast new --delta`). See [NCSA Delta documentation](../software/delta.md) for `delta.env`, `cvmfsexec`, and SSH master-socket setup.

### PSC Bridges-2, NRP Nautilus, and GCP GKE (`--bridges2`, `--nautilus`, `--gcp`)

* `--bridges2`: Maps GPU phases (`C`, `D`, `BKG_C`) to PSC Bridges-2 (`bridges2.psc.edu`). Generate the grid proxy on `cmslpc` (`bin/roast proxy`) and let `roast` push it; never run `voms-proxy-init` on Bridges-2.
* `--nautilus`: Maps GPU phases to Kubernetes Jobs on NRP Nautilus (`cms-cmu` namespace).
* `--gcp`: Maps GPU phases to Google Cloud GKE (`software/snakemake/profiles/gcp`).

### CERN lxplus (`--lxplus`)

Runs every phase on CERN lxplus (HTCondor via `dask_lxplus` for CPU phases, HTCondor GPU jobs for `C`/`D`):

```bash
bin/roast init --lxplus-user <user> --cern-user <user> --owner "Your Name" \
               --eos-path "/eos/cms/store/group/<area>/{analysis}_prod"
./run_container lxplus-setup            # once per reference tree

bin/roast new --config coffea4bees/workflows/config/<config>.yml --phases B,C,D,F --lxplus
bin/roast checkout <id>
bin/roast submit <id> --step B
```

Notes for `lxplus`:

* **Kerberos & AFS:** Connections delegate your Kerberos ticket (`kinit` first on a laptop) because checkouts live on AFS (`prod_root`, ~1 GB per checkout). `status`, `submit`, and `resume` refresh the node's ticket and AFS token (`submit` warns if <12 h remain).
* **Separate `tmux` server:** `roast` uses `tmux -L roast` inside a systemd user scope so sessions survive logout. Use `bin/roast attach` (or `tmux -L roast attach`).
* **Dask port check:** `checkout` runs a 1–3 minute probe job to verify HTCondor workers can reach port `8786` on the pinned node (`--no-port-check` skips this).
* **Pixi detached environments:** Each checkout gets its own Snakemake environment (>1 GB); `clean` and `rm` remove it with the checkout.

---

## Watching a run

```bash
bin/roast status                 # one line per roast
bin/roast status <id>            # per-step state and batch jobs (Condor / Slurm / K8s)
bin/roast status --active        # hide cleaned roasts
bin/roast log <id> --step B      # last 50 lines of most recent run (-n to change)
bin/roast log <id> --step B -f   # follow live log
bin/roast log <id> --step B --stats   # last "Job stats:" block (essential for -n dry runs)
bin/roast log <id> --step B --errors  # failure lines (ignores benign dask shutdown tracebacks)
bin/roast attach <id> --step B   # attach to tmux window on the host
bin/roast monitor                # live HTML dashboard at http://127.0.0.1:8765/
```

Step states in `status`: `not started`, `running` (driver alive), `error` (driver died after job failure), `stalled` (driver died without error in log, e.g. node reboot), `exit=N`.

`monitor` polls live hosts in a background thread every `--interval` seconds (default `60`) and serves `http://127.0.0.1:8765/` (`--no-open`, `--port`, `--workers`). Renew your proxy and SSH/Kerberos sessions first so polling does not stall.

---

## When something breaks

```bash
bin/roast resume <id> --step B
```

`resume` unlocks the Snakemake directory and reruns with `--rerun-incomplete` using the last submit's arguments. Use it after a node reboot, transient OOM/preemption, or a **config** fix.

Because checkouts are pinned to git SHAs, a **code** fix requires a new roast (`roast new`). Checkouts clone locally and Snakemake skips existing EOS outputs.

To debug or rerun a single rule inside the failed `tmux` window (`bin/roast attach <id> --step B`), check `logs/<step>.log` for the resolved command and run:

```bash
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseB.smk \
    --configfile roasts/<id>/config.yml -n -p --forcerun make_new_JCM
```

---

## Archiving, publishing, and committing

```bash
bin/roast archive <id>             # heavy products to FNAL EOS (eos.path/<id>/)
bin/roast publish <id>             # plots/logs to CERNBox + cupping note in docs/prod/
bin/roast commit <id> [--push]     # stage only roasts/<id>/ and commit
```

Run `archive` before `publish` so the cupping note includes the EOS archive path. Both support `-n` (`--dry-run`) and skip files already at the destination with matching size.

* `archive` copies merged `.coffea`, `.root`, `.yml`, `.yaml`, `.json`, and `.pkl` files (excluding `*_test`, `singlefiles/`, `dask-report*`, `performance/`, per-job `logs/`, and intermediate Combine fit files).
* `publish` copies browsable artifacts under 50 MB (`.png`, `.html`, `.yml`, `.json`, `.txt`, `.log`, `.md`, `.csv`, `.tex`; `.pdf`/`.svg` are excluded by default unless `--with-pdfs` is passed) to CERNBox and generates `docs/prod/<id>.md` plus family pages.
* Once `roasts/<id>/` is committed and merged to `master`, the `pages` CI job updates the documentation site.

---

## Local pourover

Inspect a step's histograms interactively with the exact `makePlots` command and plot config that step used:

```bash
bin/roast pourover <id> --step F
bin/roast pourover <id> --step B --list       # list makePlots commands in the step log
bin/roast pourover <id> --step F --port 5001
bin/roast pourover <id> --step F --no-pull    # use already-pulled files in output/roasts/<id>/
```

One-time virtual environment setup for `pourover`:

```bash
python -m venv ~/python-environments/pourover
source ~/python-environments/pourover/bin/activate
pip install -r coffea4bees/plots/requirements-pourover.txt
pip install -e .
```

To pull outputs without launching `pourOver`, use `bin/roast pull <id> --only '*.coffea'`.

---

## Housekeeping

```bash
bin/roast ls                 # list all roasts
bin/roast show <id>          # print full manifest
bin/roast clean <id>         # dry run: show checkouts that would be removed
bin/roast clean <id> --yes   # remove host checkouts (keeps manifest, EOS, CERNBox, cupping note)
bin/roast clean --all        # dry run for all qualifying roasts
bin/roast rm <id>            # dry run: show everything that would be deleted
bin/roast rm <id> --yes      # delete local manifest, host checkouts, EOS archive, CERNBox
```

`clean` refuses unless every step finished with `exit=0` on the hosts, the roast was archived and published without failure, and the EOS trees are non-empty. `rm` refuses while a step is running and accepts `--keep-hosts`, `--keep-eos`, and `--keep-cernbox`.

---

## Common pitfalls

* **Commit before `roast new`:** Uncommitted edits are not included in the pinned checkout.
* **Never run production in your Mutagen-synced tree:** Isolated checkouts prevent `git checkout` from overwriting your local or cluster development files.
* **Test slices write to `<output_path>_test/`:** `submit -t` never pollutes production outputs.
* **Friend trees must write to EOS:** Condor workers cannot see node-local `output/`; use `{roast_id}` EOS paths in configs.
* **Check proxy lifetime before long runs:** `archive` and `publish` also require a valid VOMS proxy.

---

## Under the hood

`roast` is implemented in [src/tools/roast.py](../../src/tools/roast.py) (stdlib Python) with the [bin/roast](../../bin/roast) wrapper, and is tested by [src/tests/roast.py](../../src/tests/roast.py) (`python3 -m unittest src.tests.roast` / `code_roast_barista` CI job).
