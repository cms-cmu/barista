---
title: Roast CLI Reference
description: Complete subcommand and flag reference for bin/roast (src/tools/roast.py).
---

CLI reference for `bin/roast` ([src/tools/roast.py](../../src/tools/roast.py)).

* **Configuration file:** `~/.config/roast/config.json` (override with `ROAST_CONFIG`).
* **ID matching:** Most commands accept `<id>` as a full roast ID (`<label>_<YYYYMMDD>_<barista7>-<coffea4bees7>`) or any unique prefix.
* **Guide:** See [Using Roast](../prod/using_roast.md) for the production lifecycle and cluster setup.

---

## `roast init`

Write `~/.config/roast/config.json`.

| Flag | Description |
|---|---|
| `--cmslpc-user <user>` | LPC username; sets SSH target and default EOS archive path. |
| `--cmslpc-node <node>` | Pin every roast to one LPC node (default: gateway `cmslpc-el9` assigns one per roast). |
| `--falcon-user <user>` | CMU Falcon username. |
| `--bridges2-user <user>` | PSC Bridges-2 username. |
| `--delta-user <user>` | NCSA Delta username. |
| `--delta-project <proj>` | NCSA Delta ACCESS project (default: `bjsv`); sets `/projects/<proj>` paths and `DELTA_PROJECT` for `run_container`. |
| `--lxplus-user <user>` | CERN username for lxplus; sets SSH target, `prod_root`, and `reference`. |
| `--lxplus-node <node>` | Pin every roast to one lxplus node (e.g. `lxplus954`; default: `lxplus.cern.ch` assigns one per roast). |
| `--lxplus-work <dir>` | Base directory of the roast area on lxplus (default: `/afs/cern.ch/work/<x>/<user>`). Must be visible from every lxplus node. |
| `--lxplus-reference <dir>` | Existing `barista` clone on lxplus that checkouts clone from. |
| `--lxplus-site <dir>` | Directory of interim `dask_lxplus` install from `run_container lxplus-setup` (default: `<reference>/.lxplus_site`); exported as `BARISTA_LXPLUS_SITE`. |
| `--eos-url <url>` | XRootD server for `{eos_prod}` / archive (default: `root://cmseos.fnal.gov`, or `root://eoscms.cern.ch` with `--lxplus-user` alone). |
| `--eos-path <path>` | Archive / `{eos_prod}` path on `--eos-url` (may contain `{analysis}`). |
| `--cern-user <user>` | CERN username; sets CERNBox `{web_prod}` area. |
| `--owner <name>` | Owner name shown in cupping notes. |
| `--force` | Overwrite existing `~/.config/roast/config.json`. |

---

## `roast new`

Create a roast manifest (`roasts/<id>/roast.json`) and capture the merged config (`roasts/<id>/config.yml`).

| Flag | Description |
|---|---|
| `--config <path>` | *(Required)* Workflow `--configfile` YAML to capture. |
| `--workflow <name>` | Named workflow sequence (e.g. `nominal`, `full`, `bkg_syst`, `bkg_syst_full`, `full_syst`) from workflow registry. |
| `--workflow-file <path>` | YAML file defining phases and workflows (default: `coffea4bees/workflows/workflows.yml`). |
| `--phases <list>` | Comma-separated list of phases to run (host chosen per phase). |
| `--step <spec>` | `host:snakefile[:targets]` for non-phase workflows (repeatable). |
| `--barista <sha>` | `barista` git SHA (default: `HEAD`). |
| `--coffea4bees <sha>` | `coffea4bees` git SHA (default: `HEAD`). |
| `--label <label>` | Short label (default: config file stem). |
| `--id <id>` | Override generated roast ID. |
| `--notes <text>` | Free text for the cupping notes. |
| `--category <name>` | Catalogue family (default: label up to `_run2`/`_run3`). |
| `--bridges2` | Run GPU phases (`C`, `D`, `BKG_C`) on PSC Bridges-2 instead of Falcon. |
| `--delta` | Run GPU phases (`C`, `D`, `BKG_C`) on NCSA Delta instead of Falcon. |
| `--nautilus` | Run GPU phases (`C`, `D`, `BKG_C`) on NRP Nautilus instead of Falcon. |
| `--gcp` | Run GPU phases (`C`, `D`, `BKG_C`) on Google Cloud GKE instead of Falcon. |
| `--train-on {orchard,delta}` | Run only classifier trainings on `orchard` or `delta`; rest of step stays on its host. |
| `--eval-on {orchard,delta}` | Run classifier evaluations (friend trees) on `orchard` or `delta`. |
| `--cmslpc` | Run GPU phases (`C`, `D`, `BKG_C`) on `cmslpc` instead of Falcon (implies `--train-on orchard --eval-on orchard` unless `delta` is specified). |
| `--lxplus` | Run every phase on CERN lxplus (processors on HTCondor `dask_lxplus`, GPU rules as HTCondor GPU jobs). |
| `--analysis <name>` | Analysis channel for CERNBox web prod (e.g. `HH4b`, `ttHbb`, `HH4b_lowpt`; default: auto-detected, fallback `HH4b`). |
| `--no-validate` | Skip automatic preflight configuration validation. |
| `--strict` | Treat configuration validation warnings as fatal errors. |

---

## `roast checkout`

Create isolated checkouts at the pinned SHAs on each host.

```bash
bin/roast checkout <id> [--host <host>] [--no-port-check] [--render-only]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--host <host>` | Checkout only on this host. |
| `--no-port-check` | On `lxplus`, skip the probe job checking that HTCondor workers can reach the dask scheduler port. |
| `--render-only` | On `nautilus`/`gcp`, record `hosts.<host>` in `roast.json` and print the checkout path and `storage-helper` commands without invoking local `kubectl` (for sandboxed environments using the `kubernetes` MCP server). |

---

## `roast submit` and `roast resume`

* `submit`: Launch one step in a detached `tmux` window on its host.
* `resume`: Relaunch a step with `--unlock` and `--rerun-incomplete`, reusing the last real run's targets.

```bash
bin/roast submit <id> --step <step> [options]
bin/roast resume <id> --step <step> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--step <step>` | *(Required)* Step name (e.g. `B`, `C`, `C4`, `D`, `F`). |
| `--cores <int>` | Override Snakemake `--cores` for this run. |
| `--extra "<args>"` | Extra Snakemake arguments, quoted (e.g. `--extra="--resources gres=mps:25"`). |
| `--targets "<targets>"` | Snakemake targets (rules or files), quoted if several (e.g. `--targets all_M1`). |
| `-n`, `--dry-run` | Run `snakemake -n` (show plan, run nothing). |
| `-t`, `--test` | Pass `--config test=true` (small local test slice). |
| `--render-only` | On `nautilus`/`gcp`, render `roasts/<id>/job_<STEP>.yaml` and update `roast.json` without invoking local `kubectl` (for applying via the `kubernetes` MCP server). |
| `--train-on {orchard,delta,host}` | Override where classifier trainings run (`host` reverts to the step's own host); saved in `roast.json`. |
| `--eval-on {orchard,delta,host}` | Override where classifier evaluations run; saved in `roast.json`. |

---

## `roast proxy`

Create a VOMS grid proxy (`voms-proxy-init`, interactive) on a host and copy it to other configured hosts, or check remaining lifetimes.

| Flag | Description |
|---|---|
| `--host <host>` | Host where proxy is created (default: `cmslpc`, or `lxplus` when only lxplus is configured). |
| `--valid <HH:MM>` | Proxy validity duration (default: `168:00`). |
| `--check` | Show remaining proxy lifetime on every host without changing anything. |
| `--push` | Copy existing proxy to other hosts without creating a new one. |
| `--no-push` | Create proxy on `--host` only. |
| `--to HOST[,HOST]` | Copy only to the specified comma-separated hosts. |

---

## `roast log`

Show, follow, or summarize a step's log (`logs/<step>.log`) without attaching to `tmux`. Scoped to the most recent run of that step.

```bash
bin/roast log <id> --step <step> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--step <step>` | *(Required)* Step name. |
| `-n`, `--lines <int>` | Number of lines to display (default: `50`). |
| `-f`, `--follow` | Follow live log (`tail -F`). |
| `--stats` | Print the last `Job stats:` block (the only place dry-run job counts appear). |
| `--errors` | Print only failure lines from the last run. |

---

## `roast attach`

Attach to the host's `roast` `tmux` session on the step's window.

```bash
bin/roast attach [<id>] [--step <step>] [--host <host>]
```

---

## `roast status`

Report per-step state and batch jobs on each host.

```bash
bin/roast status [<id>] [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Optional roast ID or unique prefix. |
| `--all` | Also list finished jobs that belong to no step. |
| `-d`, `--detail` | Show per-step lines and batch jobs (default when `id` is given). |
| `-s`, `--summary` | One line per roast, even when `id` is given. |
| `--active` | Hide cleaned roasts whose checkouts have been removed. |

---

## `roast monitor`

Serve an auto-refreshing HTML dashboard of roast progress on `localhost`.

```bash
bin/roast monitor [<id> ...] [options]
```

| Argument / Flag | Description |
|---|---|
| `ids` | Optional roast IDs (default: all roasts with live checkouts). |
| `--port <int>` | Local HTTP port (default: `8765`). |
| `--interval <int>` | Polling interval per host in seconds (default: `60`). |
| `--workers <int>` | Roasts polled in parallel (default: `4`). |
| `--no-open` | Do not open a browser automatically. |

---

## `roast publish`

Copy browsable artifacts to CERNBox and generate cupping notes under `docs/prod/`.

```bash
bin/roast publish <id> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--host <host>` | Publish from a specific host only. |
| `--docs-only` | Regenerate cupping notes only without copying files to CERNBox. |
| `--jobs <int>` | Parallel `xrdcp` streams (default: `32`). |
| `--with-pdfs` | Include heavy `.pdf` and `.svg` files (excluded by default). |
| `--include-test` | Also publish `output/*_test/` directories. |
| `-n`, `--dry-run` | List files that would be published without copying. |
| `--analysis <name>` | Override analysis destination (e.g. `HH4b`, `ttHbb`, `HH4b_lowpt`). |
| `--category <name>` | Override or set the catalogue family for this roast. |
| `--synthesis <path>` | Path to a custom Synthesis slide spec JSON (default: `coffea4bees/workflows/config/synthesis_<analysis>.json`). |

### Synthesis Slides

When a slide specification (`synthesis_<analysis>.json`, or `--synthesis <path>`) is found for the roast's analysis, `bin/roast publish` automatically builds and publishes a **Synthesis** slide deck alongside `index.html`:

- **Inline Synthesis card on `index.html`**: interactive slide carousel with Prev/Next navigation, slide pills, click-to-zoom lightbox, and links back to each slide's full gallery or summary page.
- **Standalone deck (`synthesis.html`)**: full-screen presentation view supporting keyboard shortcuts (`←`/`→`/`Space` to navigate, `G` for all-slides overview), **Print / Save PDF** (landscape, one slide per page via `@media print`), and **Compare ⇄** mode.
- **Workflow comparison (`synthesis.json`)**: click **Compare ⇄** in `synthesis.html` (or open `synthesis.html?compare=<other_roast_id>`) and enter any sibling roast ID published under the same analysis directory. Matching slides are aligned by slide `id` and shown side-by-side.

#### Adding or changing plots in Synthesis

Edit the per-analysis JSON manifest (e.g. `coffea4bees/workflows/config/synthesis_ttHbb.json`, or create `synthesis_HH4b.json`):

```json
{
  "analysis": "ttHbb",
  "slides": [
    {
      "id": "stats_inclusive",
      "phase": "Phase F2",
      "title": "Combine Fit & Impacts — Inclusive",
      "subtitle": "Pre-fit, S+B post-fit, likelihood scan, and top nuisance impacts",
      "plots": [
        {
          "label": "Post-fit S+B (Inclusive)",
          "glob": "**/PhaseF_2_stats/inclusive/postfit/plots/postfitplots__ttHbb__fit_s.png"
        }
      ],
      "summary_link": "**/PhaseF_2_stats/summary.html"
    }
  ]
}
```

- **`id`**: stable identifier used to align slides when comparing two roasts side-by-side. Keep `id` consistent across edits.
- **`plots`**: 1–4 `{label, glob}` entries matched against published `.png`/`.svg` paths under `output/`. Single `*` matches within one directory segment; `**` matches across directories. Slides with zero matched plots (e.g., phases not run in a partial roast) are skipped automatically.
- **`summary_link`** *(optional)*: glob matched against published `.html` pages to add a direct link to the source gallery or summary dashboard.
- **Refresh an already-published roast** without re-copying plots:

```bash
bin/roast publish <id> --docs-only
```

---

## `roast archive`

Copy heavy merged products (`.coffea`, `.root`, `.yml`, `.yaml`, `.json`, `.pkl`) to FNAL EOS under `eos.path/<id>/`.

```bash
bin/roast archive <id> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--host <host>` | Archive from a specific host only. |
| `--jobs <int>` | Parallel `xrdcp` streams (default: `16`). |
| `--include-test` | Also archive `output/*_test/` directories. |
| `-n`, `--dry-run` | List files that would be archived without copying. |

---

## `roast pourover`

Pull a step's merged histograms and plot config to `output/roasts/<id>/` and serve `pourOver` locally.

```bash
bin/roast pourover <id> --step <step> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--step <step>` | *(Required)* Step name. |
| `--host <host>` | Host to pull from. |
| `--list` | Show the `makePlots` commands this step ran and exit. |
| `--which <int>` | Pick the Nth command from `--list` (default: the last). |
| `--match <substr>` | Pick the command containing `<substr>`. |
| `--coffea <path>` | Override histogram file (checkout-relative path). |
| `--config <path>` | Override plot config (checkout-relative or local path). |
| `--port <int>` | Local `pourOver` port (default: `5000`). |
| `--no-pull` | Serve from files already in `output/roasts/<id>/`. |
| `--extra "<args>"` | Extra `pourOver.py` arguments, quoted (e.g. `--extra="--pregallery -j 8"`). |

---

## `roast pull`

`rsync` a roast's `output/` (or a sub-path) from its host to `output/roasts/<id>/` locally.

```bash
bin/roast pull <id> [options]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--host <host>` | Host to pull from. |
| `--path <path>` | Path inside checkout (default: `output`). |
| `--only "<glob>"` | Include only files matching glob, e.g. `--only '*.coffea'` (repeatable). |
| `--exclude "<glob>"` | Extra `rsync` exclude glob (repeatable). |
| `--include-test` | Also pull `*_test` directories. |
| `-n`, `--dry-run` | Preview `rsync` without copying. |

---

## `roast clean`

Remove host checkouts of a finished (`exit=0`), archived, and published roast. Dry run unless `--yes` is passed.

```bash
bin/roast clean [<id>] [--all] [--yes]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `--all` | Target all qualifying roasts. |
| `--yes` | Actually delete the host checkouts. |

---

## `roast rm`

Delete a roast everywhere: local manifest, host checkouts, EOS archive, and CERNBox. Dry run unless `--yes` is passed. Refuses while a step is running.

```bash
bin/roast rm <id> [--yes] [--keep-hosts] [--keep-eos] [--keep-cernbox]
```

---

## `roast validate`

Validate workflow configuration files ([src/tools/validate_config.py](../../src/tools/validate_config.py)) for `base:` layering, duplicate definitions, parameter divergence, era alignment, and reference integrity.

```bash
bin/roast validate [<config>] [--all] [--strict] [-q] [--no-color]
```

| Argument / Flag | Description |
|---|---|
| `config` | Path to workflow YAML config file (or directory with `--all`). |
| `--all` | Scan all workflow configs in `coffea4bees/workflows/config/`. |
| `--strict` | Treat warnings as fatal errors (exit non-zero). |
| `-q`, `--quiet` | Print summaries only for configs with errors or warnings. |
| `--no-color` | Disable ANSI terminal colors. |

---

## `roast commit`

Selectively stage and commit `roasts/<id>/` with a structured status summary, and optionally push.

```bash
bin/roast commit <id> [-m "<msg>"] [--push] [--remote <remote>] [-n]
```

| Argument / Flag | Description |
|---|---|
| `id` | Roast ID or unique prefix. |
| `-m`, `--message <msg>` | Custom commit message (default: generated from roast status). |
| `--push` | Push the commit to the current remote branch. |
| `--remote <name>` | Git remote for `--push` (default: `origin`). |
| `-n`, `--dry-run` | Show what would be committed without committing. |

---

## `roast ls`, `roast show`, `roast index`

| Command | Description |
|---|---|
| `bin/roast ls` | List all roasts, their hosts, steps, and publish state. |
| `bin/roast show <id>` | Print the full `roasts/<id>/roast.json` manifest. |
| `bin/roast index` | Regenerate `docs/prod/` pages from all manifests. |
