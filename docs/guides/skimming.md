---
title: Skimming (NanoAOD to PicoAOD)
description: How NanoAOD to PicoAOD skimming, integrity checks, chunk resizing, and dataset metadata generation work in barista.
---

Skimming reduces full NanoAOD datasets into compact **PicoAOD** ROOT files with preselected events and pruned branches. The core skimming framework lives in [`src/skimmer/`](../../src/skimmer/), with analysis-specific skimmers under [`coffea4bees/skimmer/`](../../coffea4bees/skimmer/).

## Running the Skimmer

### Test Run via `runner.py -s`

Run a quick skimming test from the repository root with `-s` (`--skimming`) and `-t` (`--test`):

```bash
./run_container python runner.py -s -t \
  -p coffea4bees/skimmer/processor/skimmer_4b.py \
  -c coffea4bees/skimmer/metadata/HH4b.yml \
  -y UL18 -d TTTo2L2Nu \
  -op output/skimmer_test/
```

When `-s` is set, `runner.py` invokes `process_skimming_output()` and `process_metadata_output()` in [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py).

### Production Skimming via Snakemake

Production skimming is orchestrated by [`coffea4bees/workflows/Snakefile_PhaseA_1_skimmer.smk`](../../coffea4bees/workflows/Snakefile_PhaseA_1_skimmer.smk) (and `bin/roast` for full Phase A runs).

```bash
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseA_1_skimmer.smk \
  --configfile <config.yml> --cores 4 -n
```

> **Agents:** Run Snakemake dry-runs and skimming jobs on `cmslpc` (with `--cores 4` or `5`), never locally.

---

## How `PicoAOD` Skimming Works

Skimmer processors subclass `PicoAOD` in [`src/skimmer/picoaod.py`](../../src/skimmer/picoaod.py):

1. **Event selection:** Subclasses implement `preselect(events)` (optional) and `select(events)`, returning a boolean mask (or `(mask, added_branches[, extra_result])`, or a `dict` of `{stream_name: ...}` for multi-stream skims).
2. **Branch pruning:** `skip_collections` (drops `<col>_*` and `n<col>`) and `skip_branches` (regex-matched, e.g., keeping only analysis HLT triggers in [`coffea4bees/skimmer/metadata/HH4b.yml`](../../coffea4bees/skimmer/metadata/HH4b.yml)) filter branches copied from the input tree.
3. **Chunk caching / campaign reuse:** Each chunk is written to `<base_path>/<dataset>/<pico_base_name>_<uuid>_<entry_start>_<entry_stop>.root` with per-chunk metadata stored under `campaign`. If `campaign` metadata already exists in the target file, `PicoAOD.process()` reuses the cached chunk (including stored cutflow/lumis via `_EXTRAS_KEY`) instead of re-reading the NanoAOD.
4. **Output naming (`setup_pico_base_name`):** Depending on the processor/config, `runner.py` names output files `picoAOD` (default), `picoAOD_fourTag` (`skim4b: True`), `picoAOD_PSData` (`SubSampler`), `picoAOD_mixed_all` (`HemiMixer`), `picoAOD_mixed_v<N>` (`MixedDataSplitter`), `picoAOD_[lib_]seed<N>` (declustering), or `picoAOD_SvB` / `picoAOD_FeynNet`.

---

## Integrity Checks, Resizing, and Metadata

After the Coffea job finishes, [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py) runs three post-processing steps:

1. **Integrity check (`integrity_check()` in [`src/skimmer/picoaod.py`](../../src/skimmer/picoaod.py)):**
   - Verifies that every dataset in `fileset` is present in `output` and every input file has contiguous `[start, stop)` chunk coverage.
   - Input files with zero events (`_has_no_events()`) are logged and allowed to be absent.
   - In non-test runs (`maxchunks is None` and not `-t`), any missing dataset, missing non-empty file, or chunk gap raises `RuntimeError` and **skips merging** so partial skims never silently overwrite complete outputs.
2. **Resizing (`resize()` in [`src/skimmer/picoaod.py`](../../src/skimmer/picoaod.py)):**
   - Merges per-chunk files into target `picosize` chunks (default `chunksize`, e.g., `100_000` events) using `basketsize` (`config.step`) and removes the unmerged source chunks only after all merged chunks succeed.
3. **Metadata generation (`fetch_metadata()` + `process_metadata_output()`):**
   - Reads `Runs` (`genEventCount`, `genEventSumw`, `genEventSumw2`) for MC or `Events.num_entries` for data across all input files.
   - Writes `<output_path>/picoaod_datasets.yml` (or `<output_path>/<output_file>` if `--output` does not end in `.coffea`) containing `files`, `total_events`, `saved_events`, `sumw`, cutflows, `lumis_processed`, and reproducibility info.

---

## Validation & Dataset Metadata Tools

Additional validation and metadata utilities live in [`src/skimmer/`](../../src/skimmer/) and [`src/tools/`](../../src/tools/):

- **MC weight outlier filtering:** [`src/skimmer/mc_weight_outliers.py`](../../src/skimmer/mc_weight_outliers.py) provides `OutlierByMedian(threshold=200)`, flagging events where `|genWeight| >= threshold * median(|genWeight|)`.
- **MC dataset validation:** [`src/skimmer/mc_dataset_validation.py`](../../src/skimmer/mc_dataset_validation.py) queries DBS and Rucio to validate file counts, event counts, `genEventSumw`, and weight outliers across NanoAOD replicas.
- **DAS info lookup:**
  ```bash
  ./run_container python src/tools/get_das_info.py -d coffea4bees/metadata/datasets/ -o coffea4bees/skimmer/metadata/
  ```
- **Event count check:**
  ```bash
  ./run_container python src/tools/check_event_counts.py -f <picoaod_datasets.yml> -m coffea4bees/metadata/datasets/
  ```
- **Golden JSON lumi-section check:**
  ```bash
  ./run_container python src/tools/check_lumi_sections.py -j <golden_json> -y <picoaod_datasets_data.yml>
  ```
  `TODO(verify)`: The default `-j` path in `src/tools/check_lumi_sections.py` points to a legacy path that no longer exists; pass `-j` explicitly until updated.
- **Merge skim metadata into dataset YAMLs:**
  ```bash
  ./run_container python src/tools/merge_yaml_datasets.py \
    -m coffea4bees/metadata/datasets/<datasets.yml> \
    -o coffea4bees/metadata/datasets/<datasets_merged.yml> \
    -f <picoaod_datasets_*.yml>
  ```
