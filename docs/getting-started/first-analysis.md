---
title: First Analysis
description: Run a minimal test analysis with runner.py inside the Coffea container and inspect its CLI options and outputs.
---

The main entry point for Coffea analysis and skimming is [`runner.py`](../../runner.py), executed inside the analysis container via `./run_container`.

> **Agents:** Run analysis jobs and Snakemake dry-runs on `cmslpc` (or the target cluster), never locally on a developer workstation unless explicitly requested.

## Run a Minimal Test Job

Pass `-t` (`--test`) to process a small subset of files from a single dataset and year:

```bash
./run_container python runner.py \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -c coffea4bees/analysis/metadata/HH4b.yml \
  -m coffea4bees/metadata/datasets/ \
  -y UL18 \
  -d HH4b \
  -t \
  -o test_hh4b.coffea \
  -op output/first_analysis/
```

This writes `output/first_analysis/test_hh4b.coffea` containing the accumulated Coffea histograms and cutflow metadata.

## Key `runner.py` Options

Run `./run_container python runner.py --help` to see all options defined in [`src/runner/cli.py`](../../src/runner/cli.py):

| Flag | Default | Description |
|---|---|---|
| `-p, --processor` | `coffea4bees/analysis/processors/processor_HH4b.py` | Processor Python file |
| `-c, --configs` | `coffea4bees/analysis/metadata/HH4b.yml` | Main configuration YAML |
| `-m, --metadata` | `coffea4bees/metadata/datasets/` | Datasets metadata directory or YAML file(s) |
| `-o, --output` | `hists.coffea` | Output filename |
| `-op, --output-path` | `output/` | Output directory |
| `-y, --years` | `['UL18']` | Analysis year(s) from [`src/physics/corrections.yml`](../../src/physics/corrections.yml) |
| `-d, --datasets` | `['HH4b', 'ZZ4b', 'ZH4b']` | Dataset name(s) to process |
| `-e, --eras` | All eras in metadata | Data era(s) to process (e.g. `--eras A B C`) |
| `-s, --skimming` | `False` | Run in skimming mode (NanoAOD to PicoAOD) |
| `-t, --test` | `False` | Test mode with limited number of files |
| `--systematics` | `None` | Systematics list (e.g. `--systematics jes all`) |
| `--blind` | `False` | Blind the signal region |
| `--dask` | `False` | Use Dask for local distributed processing |
| `--condor` | `False` | Submit Dask workers to HTCondor (`lpc` or `lxplus`, auto-detected) |
| `--slurm` | `False` | Submit Dask workers to SLURM (`falcon`) |
| `--debug` | `False` | Enable verbose debug logging |
| `--not-do-proxy` | `False` | Skip grid proxy validation |
| `--config-override` | `None` | Override `config:` keys via `key=value` pairs |

For convenience wrappers around common `runner.py` invocations, see [`coffea4bees/scripts/run-analysis-processor.sh`](../../coffea4bees/scripts/run-analysis-processor.sh).

## Next Steps

- Scale up to HTCondor or SLURM workers and multi-step pipelines: [Running an analysis](/guides/running-analysis/)
- Run reproducible, provenance-tracked production batches: [Using roast](/prod/using_roast/)
