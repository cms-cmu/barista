# `src/tools` — Barista CLI & Utility Scripts

Standalone utility scripts for production orchestration (`roast.py`), dataset management, histogram conversion, cutflow/hist comparisons, file replication, and cluster monitoring. Run inside `./run_container` unless noted.

## Production Orchestration (`roast.py` / `bin/roast`)

Reproducible Snakemake production runs ("roasts") keyed on git commits. A roast pins `barista` and `coffea4bees` SHAs and a captured `--configfile`, checks them out into isolated host directories (outside Mutagen-synced dev trees), runs each step in a detached `tmux` window, and publishes results to CERNBox and `docs/prod/`.

### Commands

```bash
bin/roast init --cmslpc-user <user> --falcon-user <user> --cern-user <user>   # once, writes ~/.config/roast/config.json
bin/roast proxy [--host cmslpc|falcon] [--check]   # voms-proxy-init on target host (default: cmslpc)
bin/roast new --config coffea4bees/workflows/config/HH4b_Run2.yml --phases B,C,C4,D,F
bin/roast checkout <id> [--host falcon]            # clone + checkout pinned SHAs on roast hosts
bin/roast submit <id> --step B -n                  # dry-run (always run first)
bin/roast submit <id> --step B -t                  # test slice (--config test=true)
bin/roast submit <id> --step B                     # submit in tmux session "roast"
bin/roast status [<id>]                            # step states + active Condor/SLURM jobs
bin/roast monitor [<id> ...]                       # HTML dashboard on http://127.0.0.1:8765/
bin/roast attach <id> [--step B]                   # ssh -t into the roast tmux window
bin/roast resume <id> --step B                     # --unlock + --rerun-incomplete
bin/roast publish <id> [-n] [--docs-only]          # copy small artifacts to CERNBox + update docs/prod/
bin/roast archive <id>                             # xrdcp heavy products to FNAL EOS
bin/roast pull <id> [--only '*.coffea']            # rsync output/ to output/roasts/<id>/
bin/roast pourover <id> --step F                   # pull merged hists + plot config and serve pourOver
bin/roast rm <id> [--yes]                          # remove roast (dry-run unless --yes)
bin/roast ls | show <id> | index
```

Step keys (`PHASES` in `roast.py`): `A`, `B`, `E`, `F`, `C4` on `cmslpc`; `C`, `D` on `falcon`. Non-phase workflows use `--step host:Snakefile[:targets]`.

> **Agents:** Never run `bin/roast submit <id> --step <S> -n` while step `<S>` is actively running — it regenerates the step script while bash is reading it. Use `bin/roast status <id>` instead.

### Nominal Run 2 Sequence

| Step | Host | What Runs | Handoff |
|---|---|---|---|
| `B` | `cmslpc` | B.1: JCM fit + NoFvT/wJCM plots + cutflow checks; B.2: classifier-input friend trees | Copy `jetCombinatoricModel_SB_<tag>.yml` and `classifier_inputs_friends.json` to `coffea4bees/metadata/` and bless JCM cutflows |
| `C` | `falcon` | FvT 3-fold GPU training, analysis, evaluation to EOS | None (referenced via `{roast_id}`) |
| `C4` | `cmslpc` | FvT data closure, `plotsAll` + gallery, cutflow check | Bless `known_fullCounts_FvT_closure.yml`; check SR/SB data/Bkg closure before SvB |
| `D` | `falcon` | SvB GPU training, analysis, evaluation to EOS | None (Phase F reads `friends.SvB_MA`) |
| `F` | `cmslpc` | F.1: full processor pass, cutflow check, plots; F.2: Combine inputs, workspaces, fits, limits, scans | Bless cutflow dump; `publish`; `archive` |

### Updating Code in a Live Roast

To ship newer commits into an existing roast checkout without creating a new roast:

```bash
ID=<roast_id>
CK=~/nobackup/HH4b/prod/$ID/barista
git -C coffea4bees push <user>@cmslpc-el9.fnal.gov:$CK/coffea4bees "${SHA}:refs/roasts/$ID-fix"
ssh cmslpc-el9.fnal.gov "cd $CK/coffea4bees && git checkout -q --detach $SHA"
```

Repeat for `barista` and for `falcon` if needed, and kill any running `--shared-dask` daemon on `cmslpc` (`ps -u $USER -o pid=,args= | grep start-cluster-daemon`) before resuming.

Unit tests for `roast.py` live in `src/tests/roast.py` (stdlib only).

---

## Dataset, Luminosity & Skim Checks

### `make_dataset_yml.py`

Converts a `picoaod_datasets` YAML from `runner.py -o` into a datasets YAML for `runner.py -m`:

```bash
python src/tools/make_dataset_yml.py \
    -i output/mixeddata_make_dataset_Run3_all/picoaod_datasets_mixeddata_Run3_noTT_pz.yml \
    -o coffea4bees/metadata/datasets_HH4b_Run3/mixeddata_all.yml \
    -n mixeddata_all_noTT
```

### `merge_yaml_datasets.py`

Merges picoAOD file lists from skimmer registries into main dataset metadata:

```bash
python src/tools/merge_yaml_datasets.py \
    -m coffea4bees/metadata/datasets/ \
    -f output/skims/skimmer/picoaod_*.yml \
    -o output/skims/modified_datasets/modified_datasets.yml \
    -n output/skims/modified_datasets/new_datasets.yml
```

### `check_event_counts.py`

Compares skim registry `total_events` and lumi-section counts against DBS over REST (requires grid proxy):

```bash
./run_container python src/tools/check_event_counts.py \
    -f output/skims/skimmer/picoaod_*.yml \
    -m coffea4bees/metadata/datasets/ \
    -o output/skims/checks/event_counts.yml
```

### `check_lumi_sections.py`

Compares processed lumi sections in a skimmer YAML against a golden JSON:

```bash
./run_container python src/tools/check_lumi_sections.py \
    -j src/data/goldenJSON/Cert_Collisions2023_366442_370790_Golden.json \
    -y coffea4bees/skimmer/metadata/picoaod_datasets_data_2023_BPix.yml
```

### `compute_lumi_processes.py`

Converts a `lumis_processed` YAML to JSON and runs `brilcalc` inside the `brilcalc` container:

```bash
./run_container brilcalc python src/tools/compute_lumi_processes.py -i <input.yml> [-o <output.txt>]
```

### `get_das_info.py`

Queries `dasgoclient` for dataset summary information and writes JSON.

---

## Histogram & Cutflow Utilities

### `convert_coffea_to_json.py`

Converts `.coffea` histograms to nested JSON for `make_combine_inputs.py` or inspection:

```bash
./run_container python src/tools/convert_coffea_to_json.py \
    -i coffea4bees/output/histAll.coffea \
    -o coffea4bees/stats_analysis/histos/histAll.json \
    --histos SvB_MA.ps_hh_fine \
    --select passPreSel=True
```

Options: `--select AXIS=VALUE`, `--sum AXIS` (mutually exclusive per axis), `--mapping-config` (for `IntCategory` axes), `-v/--verbose`.

### `convert_json_to_root.py`

Converts JSON histograms to ROOT `TH1F` objects (`json_to_TH1()` is also imported by `make_combine_inputs.py`):

```bash
./run_container python src/tools/convert_json_to_root.py \
    -f histos/histAll.json -o output/histAll.root --rebin 5
```

Supports `--rebin-edges`, `--dirs`, and `--histos`.

### `merge_coffea_files.py`

```bash
./run_container python src/tools/merge_coffea_files.py -i file1.coffea file2.coffea -o merged.coffea
```

### `compare_coffea_hists.py`

Compares two `.coffea` histogram files (e.g., Phase F vs Phase C.4) and writes HTML/TXT reports:

```bash
./run_container python src/tools/compare_coffea_hists.py phase_f.coffea phase_c4.coffea \
    -o hist_crosscheck.html --txt hist_crosscheck.txt --strict
```

### Cutflow & B-Tag Calibration Tools

- `cutflow_closure.py`: generates HTML/TXT closure tables from cutflow YML or `.coffea` files (`-o closure.html`).
- `cutflow_compare.py`: compares two cutflow dumps within `--tolerance` (`-o compare.html --strict`).
- `cutflow_systematics.py`: inspects systematic variation yields in a merged `.coffea` file.
- `cutflow_table.py`, `cutflow_ttbar_compare.py`: cutflow formatting and $t\bar{t}$ comparison tables.
- `compute_btag_efficiency.py`: computes b-tagging efficiency maps from `.coffea` outputs.
- `compute_btagSF_calibration.py`: computes (`-c`) and validates (`-v`) b-tag SF calibrations.

---

## Replication & Cluster Monitoring

### `replicate_to_cmsdata.py`

Copies HH4b picoAOD and `FvT*.root` / `SvB*.root` companion files from FNAL EOS to CMU EOS (`root://cmsdata.phys.cmu.edu//store/group/HH4b/`) via SLURM array jobs:

```bash
python src/tools/replicate_to_cmsdata.py --era Run2 --dry-run
python src/tools/replicate_to_cmsdata.py --era Run2 --submit --proxy proxy/x509_proxy
```

Use `--storage-remap coffea4bees/metadata/storage_remaps_run2_cmu.yml` (or `run3`) with `runner.py` to read from CMU EOS without editing dataset YAMLs.

### `condor_monitor.py`, `slurm_monitor.py`, `runner_monitor.py`, `barista_console.py`

- `condor_monitor.py [filter]`: polls `condor_q` / `condor_tail` every 10 s (runs directly on `cmslpc` host).
- `slurm_monitor.py`: monitors SLURM queue jobs.
- `runner_monitor.py`: monitors `runner.py` progress (see [`runner_monitor.md`](runner_monitor.md)).
- `barista_console.py`: interactive TUI console for monitoring runs.

### `repo_activity.py`

Read-only script (runs on host with `git`, `matplotlib`, `pandas`) that plots commit and MR activity on `origin/master` of `barista` and `coffea4bees`:

```bash
python src/tools/repo_activity.py --since 2025-09-01 --outdir repo_activity_output
```
