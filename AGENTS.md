# AGENTS.md

Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

## Mandatory Reading List

Before doing anything, read:
- `docs/agents/repo-map.md` (barista and bbreww structure)
- `docs/agents/coffea4bees-map.md` (coffea4bees structure, Snakefiles, physics locations)
- `docs/agents/tools.md` (existing tools catalogue: "need X -> use tool Y")

Do not explore the repositories to rediscover what is documented there; open code only for the files your task touches.

## Use What Exists; Do Not Write It Again

### Plotting

Do not write plotting code: no new matplotlib/mplhep/ROOT plotting scripts, no ad-hoc plot functions in scratch files or notebooks. Make plots with the existing tools listed in `docs/agents/tools.md` (Plotting section):
- `coffea4bees/plots/makePlots.py` (batch plots, built on `src/plotting/plots.py`)
- `coffea4bees/plots/iPlot.py` (interactive REPL plotting)
- `src/plotting/plot_from_yaml.py` (replot saved YAML)
- `src/plotting/make_gallery.py` (static HTML gallery)
- `src/plotting/make_limit_plot.py` / `coffea4bees/plots/make_limit_plot.py` (limit plots)
- Plotting steps inside the Snakemake workflows

If no existing tool can make the plot, stop and tell the user which tool you would extend and how; extend it only after they agree.

### General

Before writing any new script, check `docs/agents/tools.md`. If a tool does the job, use it; if it almost does, propose extending it. Never add one-off scripts that duplicate an existing tool (histogram inspection, cutflows, merging/converting coffea files, Combine, dataset YAMLs, monitoring, config validation).

## Repository Trio & Scope Boundaries

- **Barista** (`gitlab.cern.ch/cms-cmu/barista`) is the analysis-agnostic base class library (`src/`), workflow runner (`runner.py`), container dispatcher (`run_container`), and production orchestrator (`bin/roast`).
- **coffea4bees** (`coffea4bees/`, `gitlab.cern.ch/cms-cmu/coffea4bees`, HH->4b and ttH->bb) and **bbreww** (`bbreww/`, `gitlab.cern.ch/cms-cmu/bbreww`, bbWW) are **separate git repositories** cloned into the workspace. Changes inside them do not appear in `barista` `git diff`; commit and push from within each subrepo independently.
- **Before working under `coffea4bees/`**, read `coffea4bees/AGENTS.md`.
- **Where to edit:** Fix framework/base issues in `src/`. Never add analysis-specific logic to `src/`.

## Execution & Environment Rules

- **Always use `./run_container`:** All Python analysis code runs inside Apptainer/Singularity containers via `./run_container`. Never run analysis code directly on the host.
  - `./run_container python runner.py -p <processor.py> -c <config.yml> -m <datasets.yml> -y UL18 -t`
  - `./run_container combine` (CMS Combine)
  - `./run_container classifier` (ML training/inference)
  - `./run_container snakemake --snakefile <workflow.smk> --cores 4` (uses Pixi; on `cmslpc` with Dask/Condor always use `--cores 4` or `5`, never `16`)
- **Production runs only via `bin/roast` and native Snakemake:** Never write custom Python orchestrators, manual Slurm/Condor submission loops, or ad-hoc file-copying scripts to run pipeline stages. Use `bin/roast` (`validate` -> `new` -> `checkout` -> `submit -n` -> `submit` -> `status`/`monitor` -> `copy` -> `publish` -> `archive`/`clean`).
- **Grid proxy:** Generate with `./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy`. Never run `voms-proxy-init` on PSC Bridges-2.
- **Google Cloud / ORCHARD auth:** Google Cloud login on `falcon` or `cmslpc` requires the user's browser and Duo 2FA. Ask the user to authenticate; never attempt interactive OAuth yourself.

## Critical Physics Invariants (Summary)

Full details live in `coffea4bees/AGENTS.md`:
1. **Blinding & FvT training region:** Never inspect data or `mixeddata` 4b in the Signal Region (SR). FvT classifiers (nominal and `bkg_syst`) are trained **strictly in the Sideband (SB)**, never in the SR.
2. **Step C lifecycle:** Step `C` (GPU training + friend-tree eval) is incomplete without `C4` (CPU FvT data closure on `cmslpc`). Always run both.
3. **Jet multiplicity selection:** Both HH4b and ttHbb require **>= 4 selected jets** (`nJet_selected >= 4`). ttHbb does not require > 6 jets (that cut is only an optional sub-categorization).

## Git, Security & Workspace Hygiene

- **`master` is protected:** Work on feature branches and open merge requests.
- **Selective git staging only:** Never use `git commit -a`, `git commit -am`, `git add .`, or `git add -A`. Stage only the specific files you modified (`git add <file1> <file2>`).
- **Never commit credentials:** Never commit tokens, passwords, private keys, or `proxy/x509_proxy`.
- **Scratch files & `docs/` isolation:** Write temporary scripts, scratch notes, and test outputs only inside `agent/scratch/` (gitignored). Never put plans, scratch notes, or agent-generated task breakdowns inside `docs/`.
- **Docs-maintenance rule:** Any change to CLI flags, config keys, Snakemake workflows, or module behaviour must update the corresponding `docs/` page or `README.md` in the same MR. When you add or change a tool, workflow, or directory, update `docs/agents/tools.md` or the relevant map in the same MR, but only if the user asked for that change.

## Testing

```bash
# Unit tests (inside container)
./run_container python -m src.tests.hist_collection
./run_container python -m src.tests.kappa_framework
./run_container python -m pytest src/plotting/tests/

# Stdlib-only roast CLI tests (can run directly with python3)
python3 -m unittest src.tests.roast
```

Human-oriented guides and CLI references live under `docs/` (rendered at `https://barista.docs.cern.ch/`).

## Tool-Specific Notes

- **Skills:** Shared skills live in `.claude/skills/` (symlinked at `.agents/skills/`): `test-barista`, `test-coffea4bees`, `session-summary`, `mr-summary`. Use the test skills to validate changes. Do not call `/done` or `/start`.
- **Automated issue bot (headless):** Do not run `git` commands (branching/committing/pushing is handled externally). No interactive input is available: use your best judgement and list judgement calls made. Validate with local CI before finishing.
- **Claude Code users:** `CLAUDE.md` is a tracked 1-line `@AGENTS.md` shim so Claude Code loads this file automatically. Do not edit `CLAUDE.md`; edit `AGENTS.md` instead.

## Adding Rules for Every Agent

- **Shared repo-wide rule** (propagates to all users and all AI tools): edit `AGENTS.md` (or `coffea4bees/AGENTS.md` for analysis-specific rules) and `docs/agents/` (maps and tools catalogue), then commit via MR. See [docs/agents/index.md](docs/agents/index.md) for the full guide.
- **Personal local rule** (only for your machine/session): put it in gitignored `GEMINI.md`, `~/.gemini/GEMINI.md`, or `~/.claude/CLAUDE.md`.
