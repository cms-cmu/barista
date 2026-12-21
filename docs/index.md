---
title: Barista
description: CMS physics analysis framework at CMU built on Coffea, with containerized execution, distributed runners, ML classifiers, and reproducible production workflows.
---

**Barista** is the CMS physics analysis framework developed at Carnegie Mellon University (CMU), built on [Coffea](https://coffeateam.github.io/coffea/). It provides the core analysis-agnostic library, containerized execution (`run_container`), distributed job runner (`runner.py`), and production workflow orchestrator (`bin/roast`).

## Three-Repository Architecture

Analysis code is split across three Git repositories so framework infrastructure stays decoupled from physics-channel logic:

| Repository | Location | Role |
|---|---|---|
| [`barista`](https://gitlab.cern.ch/cms-cmu/barista) | `.` (root) | Analysis-agnostic core library (`src/`), `runner.py`, `run_container`, `bin/roast`, CI & docs |
| [`coffea4bees`](https://gitlab.cern.ch/cms-cmu/coffea4bees) | `coffea4bees/` | $HH \to 4b$ and $t\bar{t}H \to b\bar{b}$ processors, configs, workflows, and tests |
| [`bbreww`](https://gitlab.cern.ch/cms-cmu/bbreww) | `bbreww/` | $HH \to b\bar{b}WW$ analysis processors, configs, and workflows |

`coffea4bees/` and `bbreww/` are independent Git repositories cloned inside `barista/`. Changes inside them do not appear in `barista`'s `git status` and must be committed and pushed from within each subrepository.

> **Agents:** Fix framework or base-class bugs in `src/`, never by adding analysis-specific logic to `src/`. Before editing `coffea4bees/`, read `coffea4bees/AGENTS.md`.

## I Want To...

| Goal | Where to go |
|---|---|
| Set up `barista`, containers, VOMS proxy, and Pixi | [Setup](/getting-started/setup/) |
| Run a minimal test analysis with `runner.py` | [First analysis](/getting-started/first-analysis/) |
| Run unit tests, `coffea4bees` test scripts, or local CI | [Testing](/getting-started/testing/) |
| Understand the codebase layout and `base:` config layering | [Architecture](/concepts/architecture/) · [Configuration](/concepts/configuration/) |
| Run full analyses, skims, friend trees, or Combine | [Running an analysis](/guides/running-analysis/) |
| Train or evaluate CoReNet / FeynNet classifiers | [Classifiers](/guides/classifier/) |
| Run or inspect reproducible production batches (`bin/roast`) | [Cupping notes](/prod/) · [Using roast](/prod/using_roast/) |
| Check cluster environments (LPC, lxplus, Falcon, GCP, ORCHARD, Delta) | [Software & compute](/software/) |
| Read or update AI agent rules and maps | [Agent rules](/agents/rules/) · [Repo map](/agents/repo-map/) |
| Change agent or human instructions | [How to change instructions](/agents/) |

## Quick Start

```bash
# 1. Clone barista and analysis subrepositories
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git
cd barista
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/coffea4bees.git

# 2. Generate a grid proxy for remote XRootD / EOS access
./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy

# 3. Verify the runner CLI
./run_container python runner.py --help
```
