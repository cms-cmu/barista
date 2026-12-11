# `src/workflows` — CI Workflow Definitions

Shared GitLab CI templates and smoke-test Snakemake definitions for `barista`. Analysis-specific production Snakemake workflows live in `coffea4bees/workflows/` and are orchestrated via `bin/roast`.

## Contents

- [`Snakefile_testCI`](Snakefile_testCI): CI smoke-test workflow running unit and integration checks.
- [`gitlab-CI/`](gitlab-CI/stages_code.yml): shared GitLab CI stage templates (`stages_code.yml`, `stages_proxy.yml`).
