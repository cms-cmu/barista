---
title: How to change agent and human instructions
description: Where repository rules, maps, tools, and human documentation live, and how to update them.
---

Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

This page explains how to add or update instructions for both AI agents and human collaborators.

## Where things live

| Location | Who reads it | Purpose |
|---|---|---|
| `AGENTS.md` | All agents + humans | Canonical framework rules: mandatory reading list, existing-tool/no-new-plotting-code rules, containers, `bin/roast`, git discipline |
| `CLAUDE.md` | Claude Code | Tracked 1-line `@AGENTS.md` shim (do not edit; edit `AGENTS.md`) |
| `coffea4bees/AGENTS.md` | All agents + humans | HH4b/ttHbb physics invariants, workflow families, test scripts, and topic notes |
| `docs/agents/repo-map.md`, `coffea4bees-map.md`, `tools.md` | All agents + humans | Repository maps and "need X -> use tool Y" catalogue |
| `docs/**` | Humans (on the website) | Getting started, concepts, guides, compute sites, CLI references |
| Module `README.md`s | Humans + agents | Per-directory docs next to code in `src/`, `software/`, `coffea4bees/`, `bbreww/` |
| Topic `.md` files next to code | Humans + agents | Deep-dive notes (for example `coffea4bees/analysis/processors/ttbar-estimation.md`) |
| `docs/prod/` | Generated | Cupping notes built from `roasts/*/roast.json` (`docs/prod/using_roast.md` is the only hand-edited file here) |

## Add a rule for every agent

Edit `AGENTS.md` (or `coffea4bees/AGENTS.md` for analysis-specific rules).

Worked example (the plotting rule in `AGENTS.md`):
- **Say what to do and what not to do:** "Do not write plotting code: no new matplotlib/mplhep/ROOT plotting scripts..."
- **Name the existing tool or path:** list `coffea4bees/plots/makePlots.py`, `iPlot.py`, `src/plotting/plot_from_yaml.py`, `make_gallery.py`, `make_limit_plot.py`.
- **Say what to do when stuck:** "If no existing tool can make the plot, stop and tell the user which tool you would extend and how; extend it only after they agree."
- **Keep it short:** concise imperative bullets, no filler.

## Add or update a tool or map entry

Edit `docs/agents/tools.md`, `docs/agents/repo-map.md`, or `docs/agents/coffea4bees-map.md`.

For `tools.md`, use the pattern **need -> tool -> command** (with key flags). After editing, verify all backticked paths exist:

```bash
python3 src/tools/check_agent_docs.py
```

## Add or change a human docs page

1. Add or edit a `.md` file under `docs/<section>/` with `title` and `description` frontmatter. The sidebar autogenerates by directory.
2. Module `README.md` files and non-README topic `.md` files in `src/` and `coffea4bees/` are synced onto the site automatically.
3. Preview locally before opening an MR:
   ```bash
   pixi run -e docs docs-build && pixi run -e docs docs-preview
   ```
4. Merge to `master` to publish via the GitLab CI `pages` job.

## Personal rules

Put machine-specific SSH aliases, local preferences, or personal credentials in `~/.gemini/GEMINI.md`, `~/.claude/CLAUDE.md`, or a gitignored local `GEMINI.md` in your workspace. Never commit usernames, tokens, or personal paths into tracked files.

## Claude Code users

Claude Code does not load `AGENTS.md` automatically, so `CLAUDE.md` (in both `barista` and `coffea4bees`) is kept as a tracked 1-line `@AGENTS.md` shim. Do not put rules in `CLAUDE.md`—edit `AGENTS.md` instead.

## Review

All shared rule, map, and documentation changes go through a merge request. Agents must not edit `AGENTS.md` or `docs/agents/*` unless a user explicitly asks for that change.
