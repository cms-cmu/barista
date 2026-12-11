# Barista

[![pipeline status](https://gitlab.cern.ch/cms-cmu/barista/badges/master/pipeline.svg)](https://gitlab.cern.ch/cms-cmu/barista/-/commits/master)

**Barista** is the CMS physics analysis framework at Carnegie Mellon University (CMU), built on [Coffea](https://coffeateam.github.io/coffea/). It provides the core analysis-agnostic library (`src/`), container dispatcher (`run_container`), distributed job runner (`runner.py`), and production orchestrator (`bin/roast`). Analysis-specific code lives in separate subrepositories (`coffea4bees/`, `bbreww/`) cloned inside `barista/`.

- **Documentation:** [barista.docs.cern.ch](https://barista.docs.cern.ch/)
- **AI Agent Instructions:** [`AGENTS.md`](AGENTS.md)

## Quick Start

```bash
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git
cd barista
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/coffea4bees.git

./run_container voms-proxy-init -voms cms -rfc --valid 168:00 -out proxy/x509_proxy
./run_container python runner.py --help
```

## Contributing

The `master` branch is protected. Develop on a feature branch and open a merge request on GitLab. GitLab CI automatically synchronizes matching branch names across `barista`, `coffea4bees`, and `bbreww` (falling back to `master` if a branch does not exist in a dependency).
