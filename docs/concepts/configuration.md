---
title: Configuration
description: YAML configuration schemas for runner.py and Snakemake workflows, including recursive base layering and CLI overrides.
---

# Configuration

Barista uses two complementary YAML configuration layers: **processor/runner configs** consumed by [`runner.py`](../../runner.py) and **workflow configs** consumed by Snakemake and [`bin/roast`](../../bin/roast).

## Processor / Runner Configs (`-c / --configs`)

Processor configs (e.g. [`coffea4bees/analysis/metadata/HH4b.yml`](../../coffea4bees/analysis/metadata/HH4b.yml)) define execution settings and physics options passed to the Coffea processor:

```yaml
runner:
  workers: 4
  worker_memory: 4GB
  condor_transfer_input_files:
    - coffea4bees/analysis/
    - coffea4bees/metadata/
    - coffea4bees/classifier/
    - src/

config:
  SvB: true
  SvB_MA: true
  blind: false
  apply_FvT: true
  apply_trigWeight: true
  apply_btagSF: true
  top_reconstruction: fast
```

- `runner:` sets defaults for cluster execution (`workers`, `worker_memory`, `chunksize`, `condor`, `shared_dask`, `condor_transfer_input_files`). CLI flags override values in this block.
- `config:` is passed directly into the processor's `config` dictionary.
- Optional top-level keys (`processor`, `metadata`, `friends` / `friend_file`, `weights` / `weights_file`) are also read by [`runner.py`](../../runner.py) when not overridden on the CLI.

### CLI Overrides

Override any key inside `config:` at runtime without editing YAML files:

```bash
python runner.py -c coffea4bees/analysis/metadata/HH4b.yml --config-override blind=true apply_FvT=false
```

## Workflow Configs & `base:` Layering

Production workflow configs (e.g. [`coffea4bees/workflows/config/HH4b_Run2.yml`](../../coffea4bees/workflows/config/HH4b_Run2.yml)) compose shared defaults using the `base:` key, resolved by [`src/tools/config_layering.py`](../../src/tools/config_layering.py):

```yaml
base:
  - coffea4bees/workflows/config/HH4b_base.yml
  - coffea4bees/workflows/config/base/run2.yml
  - coffea4bees/classifier/config/workflows/HH4b_2024_v2/classifier_setting_base.yml

label: "TEST"
output_path: "output/TEST/"
```

Shared base fragments live in `coffea4bees/workflows/config/base/`:

| File | Purpose |
|---|---|
| [`common.yml`](../../coffea4bees/workflows/config/base/common.yml) | Shared Combine defaults (`combine_outdir`, `combine_flags`, likelihood scan bounds) |
| [`condor_runner.yml`](../../coffea4bees/workflows/config/base/condor_runner.yml) | HTCondor/Dask defaults (`condor: true`, `shared_dask: true`, `chunksize: 100000`, `min_workers: 50`, `max_workers: 250`) |
| [`run2.yml`](../../coffea4bees/workflows/config/base/run2.yml) | Run 2 `years`, `year_eras`, and unsplit GPU evaluation settings |
| [`run3.yml`](../../coffea4bees/workflows/config/base/run3.yml) | Run 3 `years` and `year_eras` (`2022_preEE` through `2024`) |

### Resolution & Merge Rules

[`resolve_layered_config()`](../../src/tools/config_layering.py) resolves `base:` recursively at both the document root and inside nested mappings (such as `analysis_config: base: ...`):

1. **Path search order** (`resolve_base_path`):
   1. `<repo_root>/<base>`
   2. `<current_file_dir>/<base>`
   3. `<repo_root>/coffea4bees/workflows/config/<base>`
   4. `<repo_root>/workflows/config/<base>`
2. **Base order**: When `base:` is a list, entries are merged left-to-right; later entries override earlier ones, and keys in the current file override all bases.
3. **Deep merge semantics** (`merge_config`):
   - **Dicts** merge recursively.
   - **Module lists** (non-empty lists of `{module: <str>, ...}` dicts with unique `module` names) merge by `module` name, preserving base order.
   - **All other lists and scalars** are replaced wholesale by the overriding value.
4. **Cycle detection & provenance**: Circular `base:` references raise `ValueError`. Each resolved base records its `sha256` hash and per-key `blame` source.

> **Agents:** In Run 3 configs (e.g. [`base/run3.yml`](../../coffea4bees/workflows/config/base/run3.yml)), `'2024'` must remain quoted in YAML so it parses as a string key rather than an integer.

## Validating Configs

Validate layered workflow configs before running `bin/roast` or Snakemake:

```bash
python coffea4bees/workflows/scripts/validate_config.py coffea4bees/workflows/config/nominal_run3.yml
```

Or via `roast` (which also runs validation automatically during `roast new`):

```bash
bin/roast validate coffea4bees/workflows/config/nominal_run3.yml
```
