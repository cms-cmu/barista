---
title: Friend Trees
description: Producing, merging, and consuming friend trees in barista using src/friendtrees/ and runner.py.
---

Friend trees store derived per-event branches (such as trigger weights, JCM weights, classifier inputs, and FvT/MvD/SvB scores) in separate ROOT files indexed by input file UUID and entry range. Core utilities live in [`src/friendtrees/`](../../src/friendtrees/) and [`src/data_formats/root/friend.py`](../../src/data_formats/root/friend.py).

## 1. Producing Friend Trees

Processors write friend trees using `dump_friend()` in [`src/friendtrees/dump_friend.py`](../../src/friendtrees/dump_friend.py) (or analysis-specific wrappers in [`coffea4bees/analysis/helpers/dump_friendtrees.py`](../../coffea4bees/analysis/helpers/dump_friendtrees.py)):

```python
from src.friendtrees.dump_friend import dump_friend

friend_dict = dump_friend(
    events=events,
    output=base_path,
    name="SvB",
    data=ak.Array({...}),
)
```

`dump_friend()` wraps the `Chunk` from `events`, creates a `Friend(name)`, writes the chunk ROOT file under `<output>/{path1}/{name}_{uuid}_{start}_{stop}_{path0}`, and returns `{name: friend}`. Processors return these under `output["friends"]` for `runner.py` to merge.

---

## 2. Merging Friend Trees

### Automatic Merging in `runner.py`

When a processor returns `output["friends"]` and a base path is configured via `--friend-base` (or `config.make_classifier_input` / `config.make_friend_SvB`), `process_friend_trees()` in [`src/runner/orchestrator.py`](../../src/runner/orchestrator.py) automatically:

1. Merges per-chunk friend files in steps of `runner.friend_merge_step` (default `100_000` events) using `Friend.merge(..., transform=NanoAOD(regular=False, jagged=True))`.
2. Cleans up the unmerged chunk files.
3. Writes the friend index JSON to `<output_path>/<output_file>.json` (replacing the `.coffea` suffix with `.json`).

Example (Phase B.2 classifier input friend trees via Snakemake):

```bash
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseB_2_make_classifier_friendtree.smk \
  --configfile <config.yml> --cores 4 -n
```

### Merging Multiple Friend Metadata JSONs

To combine friend metadata JSON files produced across separate runs (for example, different eras or datasets) into a single index, use [`src/friendtrees/merge_friend_meta.py`](../../src/friendtrees/merge_friend_meta.py):

```bash
./run_container python -m src.friendtrees.merge_friend_meta \
  -i file1.json file2.json \
  -o merged_friends.json \
  --cleanup
```

- `-i` / `--input`: One or more input friend metadata JSON files.
- `-o` / `--output`: Output merged JSON path (supports EOS paths).
- `--cleanup`: Remove the input JSON files after merging.

---

## 3. Consuming Friend Trees

### Configuring `-f` / `--friends`

Pass a per-year friends YAML to `runner.py` with `-f` / `--friends` (default [`coffea4bees/metadata/friends/friends_HH4b.yml`](../../coffea4bees/metadata/friends/friends_HH4b.yml)):

```yaml
friends:
  UL18:
    trigWeight: "coffea4bees/metadata/friends/trigweights_Run2_v2.json@@trigWeight"
    FvT: "root://cmseos.fnal.gov//store/user/<user>/.../result.json@@analysis.0.merged"
```

The `path@@key` syntax locates the `Friend` object inside the JSON file.

- `runner.py` merges the per-year entries with `config.friends` (where `config.friends` takes precedence, allowing a roast to override `FvT`/`SvB_MA` with its own outputs).
- Set `friends_include` (list or comma-separated string under `config:` or top level) to inject only the friends a job actually reads. Every injected friend JSON is fetched and pickled to every worker, so filtering unused friends avoids unnecessary I/O and memory overhead.
- Pass `-f None` to disable friend-tree loading completely.

### Reading Inside Processors

In `coffea4bees`, [`coffea4bees/analysis/helpers/load_friend.py`](../../coffea4bees/analysis/helpers/load_friend.py) provides:

- `parse_friends(args)` to instantiate `dict[str, Friend]` from the injected metadata.
- `rename_FvT_friend()`, `read_MvD_friend()`, and `rename_SvB_friend()` to read branches for the current `Chunk` with backward-compatible branch renaming.

For direct `uproot` / `coffea.nanoevents` reading of friend ROOT files outside `Friend.arrays()`, use `FriendTreeSchema` from [`src/friendtrees/FriendTreeSchema.py`](../../src/friendtrees/FriendTreeSchema.py), which groups `<name>_*` branches into a `NanoCollection` record:

```python
from coffea.nanoevents import NanoEventsFactory
from src.friendtrees.FriendTreeSchema import FriendTreeSchema

events = NanoEventsFactory.from_root(
    {friend_file: "Events"},
    schemaclass=FriendTreeSchema,
).events()
```
