#!/usr/bin/env python
"""Plot HCR classifier input features split by physics label.

Plot set 1 (--mode raw):      raw branches from friend tree ROOT files
Plot set 2 (--mode dataprep):  features after model.inputEmbed.dataPrep()

Usage:
  ./run_container classifier_cpu python src/classifier/plot_inputs.py \
      --mode raw \
      --checkpoint root://cmseos.fnal.gov//store/user/algomez/XX4b/2024_v2/classifier/SvB_lowpt/ \
      --metadata coffea4bees/metadata/datasets_HH4b_Run2/2024_v2/classifier_inputs_lowpt_wlowptJCM.json@@HCR_input_lowpt \
      --output-dir output/classifier_input_plots
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

# Add repo root to sys.path so `from src.xxx import ...` works
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import fsspec
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import mplhep as hep
    plt.style.use([hep.style.CMS, {"font.size": 16}])
except ImportError:
    print("Warning: mplhep not found. Using default matplotlib style.")



# --------------------------------------------------------------------------- #
# Sample directory name → physics label mapping
# --------------------------------------------------------------------------- #
# Built-in defaults for known analyses. Each entry maps a regex pattern
# (matched against sample directory names in the metadata paths) to a
# physics label. Extend this dict for new analyses, or pass --label-map
# to override at runtime with a JSON file.
BUILTIN_LABEL_MAPS = {
    "HH4b": [
        (r"^data_",              "multijet"),
        (r"^TTTo",               "ttbar"),
        (r"^ZZ4b",               "ZZ"),
        (r"^(ZH4b|ggZH4b)",     "ZH"),
        (r"^GluGluToHHTo4B",     "ggF"),
        (r"^ttH",                "ttHbb"),
    ],
    "FvT": [
        (r"^data_",              ["d4", "d3"]),
        (r"^TTTo",               ["t4", "t3"]),
    ],
}


def _load_label_patterns(label_map_path, checkpoint_labels):
    """Build [(compiled_regex, [labels])] from a JSON file or built-in defaults.

    JSON format: {"regex_pattern": "label" | ["label1", "label2"], ...}
    e.g. {"^data_": ["d4", "d3"], "^TTTo": ["t4", "t3"]}

    If no --label-map is given, tries each built-in map and picks the one
    whose labels best overlap with the checkpoint's labels.
    """
    if label_map_path:
        with open(label_map_path) as f:
            mapping = json.load(f)
        return [
            (re.compile(pat), lbl if isinstance(lbl, list) else [lbl])
            for pat, lbl in mapping.items()
        ]

    # Auto-select best built-in map
    label_set = set(checkpoint_labels)
    best_name, best_overlap = None, -1
    for name, patterns in BUILTIN_LABEL_MAPS.items():
        map_labels = set()
        for _, lbl in patterns:
            if isinstance(lbl, list):
                map_labels.update(lbl)
            else:
                map_labels.add(lbl)
        overlap = len(label_set & map_labels)
        if overlap > best_overlap:
            best_name, best_overlap = name, overlap

    if best_name and best_overlap > 0:
        print(f"Using built-in label map: {best_name}")
        return [
            (re.compile(pat), lbl if isinstance(lbl, list) else [lbl])
            for pat, lbl in BUILTIN_LABEL_MAPS[best_name]
        ]

    print("Warning: no matching built-in label map found. Use --label-map to provide one.")
    return []


def sample_to_labels(sample_name, patterns):
    matched = []
    for pattern, labels in patterns:
        if pattern.search(sample_name):
            matched.extend(labels)
    return matched


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mode", choices=["raw", "dataprep"], required=True,
        help="'raw' = plot input branches; 'dataprep' = plot after dataPrep transform",
    )
    p.add_argument(
        "--checkpoint", required=True,
        help="path to model directory (contains *.pkl) or direct .pkl file",
    )
    p.add_argument(
        "--metadata", required=True,
        help="path@@key to the metadata JSON (e.g. path/to/file.json@@HCR_input_lowpt)",
    )
    p.add_argument(
        "--compare-metadata", default=None,
        help="optional second path@@key to compare with the first metadata",
    )
    p.add_argument(
        "--output-dir", default="output/classifier_input_plots",
        help="directory to save plots (local path or root:// EOS path)",
    )
    p.add_argument(
        "--max-files", type=int, default=2,
        help="max friend tree files to read per label (default: 2)",
    )
    p.add_argument("--nbins", type=int, default=50, help="histogram bins")
    p.add_argument(
        "--label-map", default=None,
        help='JSON file mapping regex patterns to labels, e.g. {"^data_": "multijet", "^TTTo": "ttbar"}. '
             "If not given, auto-selects from built-in maps based on checkpoint labels.",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #
def load_checkpoint(path):
    """Load a checkpoint .pkl from a file or directory (picks latest).

    Returns the saved dict with keys: label, input, arch, model.
    """
    import torch

    if path.endswith(".pkl"):
        ckpt_path = path
    else:
        # Directory — list model_*.pkl files (exclude states.pkl etc.)
        if path.startswith("root://"):
            from src.storage.eos import EOS
            entries = EOS(path).ls()
            pkls = sorted(
                str(f) for f in entries
                if str(f).endswith(".pkl") and "/model_" in str(f)
            )
        else:
            pkls = sorted(str(p) for p in Path(path).glob("model_*.pkl"))
        if not pkls:
            sys.exit(f"No model_*.pkl checkpoints found in {path}")
        ckpt_path = pkls[0]

    print(f"Loading checkpoint: {ckpt_path}")
    with fsspec.open(ckpt_path, "rb") as f:
        saved = torch.load(f, map_location="cpu", weights_only=False)
    return saved


# --------------------------------------------------------------------------- #
# Metadata → {label: [friend_tree_paths]}
# --------------------------------------------------------------------------- #
def parse_metadata_arg(arg):
    """Split 'path/to/file.json@@key' into (path, key)."""
    parts = arg.split("@@", 1)
    if len(parts) != 2:
        sys.exit(f"--metadata must be path@@key, got: {arg}")
    return parts[0], parts[1]


def load_friend_files_by_label(metadata_path, meta_key, labels, max_files, label_patterns):
    """Read metadata JSON and group friend tree paths by physics label.

    Only returns labels present in the `labels` list (from checkpoint).

    fsspec, not open(): the classifier-input manifest is not necessarily a local file. A roast
    publishes it to its EOS handoff area so nothing has to be copied into the falcon checkout,
    and the workflow passes that root:// URL straight through as --metadata (the same METADATA
    value reaches plot_inputs_raw, plot_inputs_dataprep and plot_weights).
    """
    with fsspec.open(metadata_path, "rt") as f:
        meta = json.load(f)[meta_key]

    label_set = set(labels)
    files = {label: [] for label in labels}
    for entry in meta["data"]:
        pico_path = entry[0]["path"]
        # extract sample dir name from path: .../something/<sample>/file.root
        parts = pico_path.rsplit("/", 2)
        if len(parts) < 3:
            continue
        sample_name = parts[-2]
        matched_labels = sample_to_labels(sample_name, label_patterns)
        for label in matched_labels:
            if label in label_set:
                for chunk_info in entry[1]:
                    files[label].append(chunk_info["chunk"]["path"])

    import random
    rng = random.Random(42)
    for label in files:
        rng.shuffle(files[label])

    if max_files:
        for label in files:
            files[label] = files[label][:max_files]
    return files


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def plot_comparison_raw(args, saved, files_by_label, files_by_label_compare):
    """Plot comparison of raw input branches between two datasets, split by label."""
    labels = saved["label"]
    input_cfg = saved["input"]
    groups = _branch_groups(input_cfg)
    all_branches = [b for bs in groups.values() for b in bs]
    n_canjet = 4
    n_notcanjet = input_cfg.get("n_NotCanJet", 8)

    data_nom = {}
    data_comp = {}

    for label in labels:
        paths_nom = files_by_label.get(label, [])
        paths_comp = files_by_label_compare.get(label, [])

        if not paths_nom and not paths_comp:
            continue

        if paths_nom:
            print(f"Reading {len(paths_nom)} nominal files for {label}...")
            data_nom[label] = read_branches(
                paths_nom, all_branches, label=label, n_canjet=n_canjet, n_notcanjet=n_notcanjet
            )
        if paths_comp:
            print(f"Reading {len(paths_comp)} comparison files for {label}...")
            data_comp[label] = read_branches(
                paths_comp, all_branches, label=label, n_canjet=n_canjet, n_notcanjet=n_notcanjet
            )

    raw_dir = os.path.join(args.output_dir, "raw")
    if not raw_dir.startswith("root://"):
        os.makedirs(raw_dir, exist_ok=True)

    for label in labels:
        if label not in data_nom and label not in data_comp:
            continue
        
        # Ensure label directory exists
        label_dir = os.path.join(raw_dir, label)
        if not label_dir.startswith("root://"):
            os.makedirs(label_dir, exist_ok=True)

        for group_name, branches in groups.items():
            for branch in branches:
                if group_name == "CanJet":
                    n_jets = n_canjet
                elif group_name == "NotCanJet":
                    n_jets = n_notcanjet
                else:
                    n_jets = 0

                if n_jets > 0:
                    for jet_idx in range(n_jets):
                        vals_nom = np.array([])
                        vals_comp = np.array([])

                        if label in data_nom:
                            arr = data_nom[label].get(branch, np.array([]))
                            if arr.size > 0 and arr.ndim >= 2:
                                vals_nom = arr[:, jet_idx]
                                vals_nom = vals_nom[np.isfinite(vals_nom)]
                                if group_name == "NotCanJet":
                                    vals_nom = vals_nom[vals_nom != -1]

                        if label in data_comp:
                            arr = data_comp[label].get(branch, np.array([]))
                            if arr.size > 0 and arr.ndim >= 2:
                                vals_comp = arr[:, jet_idx]
                                vals_comp = vals_comp[np.isfinite(vals_comp)]
                                if group_name == "NotCanJet":
                                    vals_comp = vals_comp[vals_comp != -1]

                        if vals_nom.size == 0 and vals_comp.size == 0:
                            continue

                        # Compute shared bins
                        bins = _shared_bins([vals_nom, vals_comp], args.nbins)

                        # Clip values to bin boundaries to display underflow and overflow
                        v_nom_plot = np.clip(vals_nom, bins[0], bins[-1]) if vals_nom.size > 0 else vals_nom
                        v_comp_plot = np.clip(vals_comp, bins[0], bins[-1]) if vals_comp.size > 0 else vals_comp

                        fig, ax = plt.subplots(figsize=(8, 6))
                        if v_nom_plot.size > 0:
                            ax.hist(
                                v_nom_plot, bins=bins, histtype="step", density=True,
                                label="Nominal", color="C0", linestyle="-", linewidth=2.0
                            )
                        if v_comp_plot.size > 0:
                            ax.hist(
                                v_comp_plot, bins=bins, histtype="step", density=True,
                                label="Low-pt (Compare)", color="C1", linestyle="--", linewidth=2.0
                            )
                        ax.set_xlabel(f"{branch}[{jet_idx}]")
                        ax.set_ylabel("Density")
                        ax.set_title(f"{label} Raw: {branch} — jet {jet_idx}")
                        ax.legend(loc="best")
                        fig.tight_layout()
                        _save_fig(fig, label_dir, f"{branch}_jet{jet_idx}.png")
                        plt.close(fig)
                        print(f"  Saved {label}/{branch}_jet{jet_idx}.png")
                else:
                    # Scalar branch
                    vals_nom = np.array([])
                    vals_comp = np.array([])

                    if label in data_nom:
                        arr = data_nom[label].get(branch, np.array([]))
                        if arr.size > 0:
                            vals_nom = arr[np.isfinite(arr)]

                    if label in data_comp:
                        arr = data_comp[label].get(branch, np.array([]))
                        if arr.size > 0:
                            vals_comp = arr[np.isfinite(arr)]

                    if vals_nom.size == 0 and vals_comp.size == 0:
                        continue

                    bins = _shared_bins([vals_nom, vals_comp], args.nbins)

                    v_nom_plot = np.clip(vals_nom, bins[0], bins[-1]) if vals_nom.size > 0 else vals_nom
                    v_comp_plot = np.clip(vals_comp, bins[0], bins[-1]) if vals_comp.size > 0 else vals_comp

                    fig, ax = plt.subplots(figsize=(8, 6))
                    if v_nom_plot.size > 0:
                        ax.hist(
                            v_nom_plot, bins=bins, histtype="step", density=True,
                            label="Nominal", color="C0", linestyle="-", linewidth=2.0
                        )
                    if v_comp_plot.size > 0:
                        ax.hist(
                            v_comp_plot, bins=bins, histtype="step", density=True,
                            label="Low-pt (Compare)", color="C1", linestyle="--", linewidth=2.0
                        )
                    ax.set_xlabel(branch)
                    ax.set_ylabel("Density")
                    ax.set_title(f"{label} Raw: {branch}")
                    ax.legend(loc="best")
                    fig.tight_layout()
                    _save_fig(fig, label_dir, f"{branch}.png")
                    plt.close(fig)
                    print(f"  Saved {label}/{branch}.png")


def plot_comparison_dataprep(args, saved, files_by_label, files_by_label_compare):
    """Run dataPrep on raw inputs and plot the comparison of transformed features."""
    model = _build_model(saved)
    labels = saved["label"]
    input_cfg = saved["input"]
    tensor_info = _dataprep_tensor_info(input_cfg)

    # Run dataPrep for both
    res_nom = {}
    res_comp = {}

    for label in labels:
        paths_nom = files_by_label.get(label, [])
        paths_comp = files_by_label_compare.get(label, [])

        if not paths_nom and not paths_comp:
            continue

        if paths_nom:
            print(f"Building nominal tensors for {label} ({len(paths_nom)} files)...")
            j_n, o_n, a_n = _build_tensors(paths_nom, input_cfg, label=label)
            if j_n is not None:
                print(f"  Running dataPrep nominal ({j_n.shape[0]} events)...")
                res_nom[label] = _run_dataprep(model, j_n, o_n, a_n)

        if paths_comp:
            print(f"Building comparison tensors for {label} ({len(paths_comp)} files)...")
            j_c, o_c, a_c = _build_tensors(paths_comp, input_cfg, label=label)
            if j_c is not None:
                print(f"  Running dataPrep comparison ({j_c.shape[0]} events)...")
                res_comp[label] = _run_dataprep(model, j_c, o_c, a_c)

    dp_dir = os.path.join(args.output_dir, "dataprep")
    if not dp_dir.startswith("root://"):
        os.makedirs(dp_dir, exist_ok=True)

    for label in labels:
        if label not in res_nom and label not in res_comp:
            continue

        label_dir = os.path.join(dp_dir, label)
        if not label_dir.startswith("root://"):
            os.makedirs(label_dir, exist_ok=True)

        for tensor_name, feat_names in tensor_info.items():
            for feat_idx, feat_name in enumerate(feat_names):
                # Determine number of objects in the tensor
                n_objs = 0
                if label in res_nom and res_nom[label][tensor_name] is not None:
                    n_objs = res_nom[label][tensor_name].shape[2]
                elif label in res_comp and res_comp[label][tensor_name] is not None:
                    n_objs = res_comp[label][tensor_name].shape[2]

                for obj_idx in range(n_objs):
                    vals_nom = np.array([])
                    vals_comp = np.array([])

                    if label in res_nom:
                        tensor = res_nom[label][tensor_name]
                        if tensor is not None and obj_idx < tensor.shape[2]:
                            vals_nom = tensor[:, feat_idx, obj_idx]
                            vals_nom = vals_nom[np.isfinite(vals_nom)]

                    if label in res_comp:
                        tensor = res_comp[label][tensor_name]
                        if tensor is not None and obj_idx < tensor.shape[2]:
                            vals_comp = tensor[:, feat_idx, obj_idx]
                            vals_comp = vals_comp[np.isfinite(vals_comp)]

                    if vals_nom.size == 0 and vals_comp.size == 0:
                        continue

                    bins = _shared_bins([vals_nom, vals_comp], args.nbins)

                    v_nom_plot = np.clip(vals_nom, bins[0], bins[-1]) if vals_nom.size > 0 else vals_nom
                    v_comp_plot = np.clip(vals_comp, bins[0], bins[-1]) if vals_comp.size > 0 else vals_comp

                    fig, ax = plt.subplots(figsize=(8, 6))
                    if v_nom_plot.size > 0:
                        ax.hist(
                            v_nom_plot, bins=bins, histtype="step", density=True,
                            label="Nominal", color="C0", linestyle="-", linewidth=2.0
                        )
                    if v_comp_plot.size > 0:
                        ax.hist(
                            v_comp_plot, bins=bins, histtype="step", density=True,
                            label="Low-pt (Compare)", color="C1", linestyle="--", linewidth=2.0
                        )
                    
                    obj_label = f" (obj {obj_idx})" if n_objs > 1 else ""
                    ax.set_xlabel(f"{tensor_name}[{feat_idx}]{obj_label}: {feat_name}")
                    ax.set_ylabel("Density")
                    ax.set_title(f"{label} dataPrep: {tensor_name} — {feat_name}{obj_label}")
                    ax.legend(loc="best")
                    fig.tight_layout()
                    
                    safe_name = feat_name.replace("(", "").replace(")", "").replace("+", "p").replace("/", "_").replace(" ", "_")
                    if n_objs > 1:
                        filename = f"{tensor_name}_{feat_idx}_{safe_name}_obj{obj_idx}.png"
                    else:
                        filename = f"{tensor_name}_{feat_idx}_{safe_name}.png"
                        
                    _save_fig(fig, label_dir, filename)
                    plt.close(fig)
                    print(f"  Saved {label}/{filename}")


def main():
    args = parse_args()
    saved = load_checkpoint(args.checkpoint)

    labels = saved["label"]
    input_cfg = saved["input"]
    print(f"Labels: {labels}")
    print(f"Ancillary features: {input_cfg['feature_ancillary']}")

    label_patterns = _load_label_patterns(args.label_map, labels)

    meta_path, meta_key = parse_metadata_arg(args.metadata)
    files_by_label = load_friend_files_by_label(
        meta_path, meta_key, labels, args.max_files, label_patterns
    )
    for label, paths in files_by_label.items():
        print(f"  {label}: {len(paths)} files")

    if args.compare_metadata:
        compare_path, compare_key = parse_metadata_arg(args.compare_metadata)
        files_by_label_compare = load_friend_files_by_label(
            compare_path, compare_key, labels, args.max_files, label_patterns
        )
        print("Comparison dataset files loaded:")
        for label, paths in files_by_label_compare.items():
            print(f"  {label}: {len(paths)} files")

        if args.mode == "raw":
            plot_comparison_raw(args, saved, files_by_label, files_by_label_compare)
        else:
            plot_comparison_dataprep(args, saved, files_by_label, files_by_label_compare)
    else:
        if args.mode == "raw":
            plot_raw(args, saved, files_by_label)
        else:
            plot_dataprep(args, saved, files_by_label)


LABEL_COLORS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def _branch_groups(input_cfg):
    """Build {group_name: [branch_names]} from checkpoint input config.

    The checkpoint stores branch names already prefixed (e.g. "CanJet_pt",
    not "pt"), because InputBranch.get__feature_CanJet applies the prefix
    before saving.
    """
    return {
        "CanJet": list(input_cfg["feature_CanJet"]),
        "NotCanJet": list(input_cfg["feature_NotCanJet"]),
        "Ancillary": list(input_cfg["feature_ancillary"]),
    }


def read_branches(file_paths, branches, label=None, n_canjet=4, n_notcanjet=8):
    """Read branches from friend tree ROOT files, return {branch: np.array}.

    Multi-jet branches are padded and returned as 2D arrays (nevents, n_jets)
    so that per-jet distributions can be plotted.
    Scalar branches are returned as 1D arrays.
    Events with fewer than n_canjet CanJets are filtered out (they didn't
    pass event selection and have empty jet arrays in the friend tree).
    """
    import uproot
    import awkward as ak

    arrays = {b: [] for b in branches}
    for path in file_paths:
        try:
            with uproot.open(path + ":Events") as tree:
                # Filter: only events with enough CanJets (others failed selection)
                ncanjet = tree["nCanJet"].array(library="np")
                mask = ncanjet >= n_canjet

                # Event-level selection for FvT / SvB sub-classes
                if label in ("t4", "d4"):
                    if "fourTag" in tree:
                        mask = mask & (tree["fourTag"].array(library="np") != 0)
                    if label == "d4" and "SB" in tree:
                        mask = mask & (tree["SB"].array(library="np") != 0)
                elif label in ("t3", "d3", "multijet"):
                    if "threeTag" in tree:
                        mask = mask & (tree["threeTag"].array(library="np") != 0)
                elif label in ("ttbar", "ttHbb", "ggF", "ZH", "ZZ"):
                    if "fourTag" in tree:
                        mask = mask & (tree["fourTag"].array(library="np") != 0)

                for branch in branches:
                    if branch == "year":
                        match = re.search(r"UL(\d{2})", path)
                        if not match:
                            match = re.search(r"20(\d{2})", path)
                        if match:
                            y_val = float(match.group(1))
                        else:
                            raise ValueError(f"Could not parse year from path: {path}")
                        n_events = np.sum(mask)
                        arr = np.full(n_events, y_val, dtype=np.float32)
                        arrays[branch].append(arr)
                    elif branch.startswith("year_"):
                        era_tag = branch[len("year_"):]
                        n_events = int(np.sum(mask))
                        val = 1.0 if re.search(rf"(?<![A-Za-z0-9]){re.escape(era_tag)}(?![A-Za-z0-9])", path) else 0.0
                        arr = np.full(n_events, val, dtype=np.float32)
                        arrays[branch].append(arr)
                    else:
                        arr = tree[branch].array(library="ak")[mask]
                        if "CanJet" in branch and "NotCanJet" not in branch:
                            padded = ak.fill_none(ak.pad_none(arr, n_canjet, clip=True), np.nan)
                            arrays[branch].append(ak.to_numpy(padded))
                        elif "NotCanJet" in branch:
                            padded = ak.fill_none(ak.pad_none(arr, n_notcanjet, clip=True), np.nan)
                            arrays[branch].append(ak.to_numpy(padded))
                        else:
                            arrays[branch].append(ak.to_numpy(arr))
        except Exception as e:
            print(f"  Warning: skipping {path}: {e}")
    result = {}
    for b, vs in arrays.items():
        if vs:
            result[b] = np.concatenate(vs)
        else:
            result[b] = np.array([])
    return result


def _shared_bins(arrays, nbins):
    """Compute shared bin edges across multiple arrays."""
    all_vals = [v for v in arrays if len(v) > 0]
    if not all_vals:
        return np.linspace(0, 1, nbins + 1)
    combined = np.concatenate(all_vals)
    lo, hi = np.nanpercentile(combined, [0.1, 99.9])
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    return np.linspace(lo, hi, nbins + 1)


def _save_fig(fig, output_dir, filename):
    """Save figure to local or EOS path via fsspec."""
    full = os.path.join(output_dir, filename)
    if full.startswith("root://"):
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        buf.seek(0)
        with fsspec.open(full, "wb") as f:
            f.write(buf.read())
    else:
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        fig.savefig(full, dpi=120)


def _plot_single_correlation_matrix(feature_names, matrix, title, output_dir, filename):
    """Render and save a single annotated Pearson correlation matrix heatmap."""
    # Mask columns/rows that are constant (zero variance) so the plot has no NaN strips
    valid_cols = np.all(np.isfinite(matrix), axis=0) & (np.nanstd(matrix, axis=0) > 0)
    if np.sum(valid_cols) < 2:
        print(f"  Skipping {filename}: fewer than 2 varying finite features")
        return

    names = [n for n, v in zip(feature_names, valid_cols) if v]
    data = matrix[:, valid_cols]
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    n = len(names)
    fig_size = max(8.0, 0.52 * n + 2.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation", fontsize=12)

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    tick_fs = max(7, min(11, int(180 / max(n, 1))))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(names, fontsize=tick_fs)

    # Annotate cells when the matrix is reasonably readable
    if n <= 30:
        ann_fs = max(5, min(9, int(130 / max(n, 1))))
        for i in range(n):
            for j in range(n):
                val = corr[i, j]
                color = "white" if abs(val) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=ann_fs)

    ax.set_title(title, fontsize=14, pad=12)
    fig.tight_layout()
    _save_fig(fig, output_dir, filename)
    plt.close(fig)
    print(f"  Saved {filename}")


def plot_raw_correlation_matrices(data_by_label, groups, labels, n_canjet, raw_dir):
    """Plot Pearson correlation matrices of raw CanJet and scalar ancillary inputs.

    Produces one plot per physics label present in `data_by_label` plus one combined
    plot (`correlation_matrix_all.png`). Padded `NotCanJet` slots are excluded so
    correlations are computed over well-defined per-event features.
    """
    feature_specs = []
    for group_name, branches in groups.items():
        if group_name == "NotCanJet":
            continue
        if group_name == "CanJet":
            for branch in branches:
                for jet_idx in range(n_canjet):
                    feature_specs.append((f"{branch}[{jet_idx}]", branch, jet_idx))
        else:
            for branch in branches:
                feature_specs.append((branch, branch, None))

    if len(feature_specs) < 2:
        return

    all_cols = []
    all_names = None
    for label in labels:
        if label not in data_by_label:
            continue
        label_data = data_by_label[label]
        cols = []
        names = []
        n_events = None
        for fname, branch, jet_idx in feature_specs:
            arr = label_data.get(branch, np.array([]))
            if arr.size == 0:
                continue
            if jet_idx is not None:
                if arr.ndim < 2 or jet_idx >= arr.shape[1]:
                    continue
                col = np.asarray(arr[:, jet_idx], dtype=np.float64)
            else:
                col = np.asarray(arr, dtype=np.float64).reshape(-1)
            if n_events is None:
                n_events = col.shape[0]
            elif col.shape[0] != n_events:
                continue
            cols.append(col)
            names.append(fname)

        if len(cols) < 2:
            continue
        mat = np.column_stack(cols)
        _plot_single_correlation_matrix(
            names, mat,
            f"Raw Input Correlation Matrix ({label})",
            raw_dir, f"correlation_matrix_{label}.png",
        )
        if all_names is None:
            all_names = names
            all_cols.append(mat)
        elif names == all_names:
            all_cols.append(mat)

    if len(all_cols) > 1:
        combined = np.concatenate(all_cols, axis=0)
        _plot_single_correlation_matrix(
            all_names, combined,
            "Raw Input Correlation Matrix (all labels)",
            raw_dir, "correlation_matrix_all.png",
        )


def plot_raw(args, saved, files_by_label):
    """Plot raw input branches from friend tree ROOT files, split by label.

    For multi-jet branches (CanJet, NotCanJet), produces one plot per jet index.
    For scalar branches (Ancillary), produces one plot per branch.
    """
    labels = saved["label"]
    input_cfg = saved["input"]
    groups = _branch_groups(input_cfg)
    all_branches = [b for bs in groups.values() for b in bs]
    n_canjet = 4
    n_notcanjet = input_cfg.get("n_NotCanJet", 8)

    data_by_label = {}
    for label in labels:
        paths = files_by_label.get(label, [])
        if not paths:
            print(f"  No files for {label}, skipping")
            continue
        print(f"Reading {len(paths)} files for {label}...")
        data_by_label[label] = read_branches(
            paths, all_branches, label=label, n_canjet=n_canjet, n_notcanjet=n_notcanjet
        )

    raw_dir = os.path.join(args.output_dir, "raw")
    if not raw_dir.startswith("root://"):
        os.makedirs(raw_dir, exist_ok=True)

    for group_name, branches in groups.items():
        for branch in branches:
            # Determine number of jets for this branch
            if group_name == "CanJet":
                n_jets = n_canjet
            elif group_name == "NotCanJet":
                n_jets = n_notcanjet
            else:
                n_jets = 0  # scalar

            if n_jets > 0:
                # Per-jet plots
                for jet_idx in range(n_jets):
                    # Collect values per label for shared binning
                    vals_per_label = {}
                    for label in labels:
                        if label not in data_by_label:
                            continue
                        arr = data_by_label[label].get(branch, np.array([]))
                        if arr.size == 0 or arr.ndim < 2:
                            continue
                        vals = arr[:, jet_idx]
                        vals = vals[np.isfinite(vals)]
                        if group_name == "NotCanJet":
                            vals = vals[vals != -1]
                        if len(vals) > 0:
                            vals_per_label[label] = vals
                    bins = _shared_bins(list(vals_per_label.values()), args.nbins)
                    fig, ax = plt.subplots(figsize=(8, 5))
                    for i, label in enumerate(labels):
                        if label not in vals_per_label:
                            continue
                        ax.hist(
                            vals_per_label[label], bins=bins, histtype="step", density=True,
                            label=label, color=LABEL_COLORS[i % len(LABEL_COLORS)],
                            linewidth=1.5,
                        )
                    ax.set_xlabel(f"{branch}[{jet_idx}]")
                    ax.set_ylabel("Density")
                    ax.set_title(f"Raw: {branch} — jet {jet_idx}")
                    ax.legend()
                    fig.tight_layout()
                    _save_fig(fig, raw_dir, f"{branch}_jet{jet_idx}.png")
                    plt.close(fig)
                    print(f"  Saved {branch}_jet{jet_idx}.png")
            else:
                # Scalar branch — single plot
                vals_per_label = {}
                for label in labels:
                    if label not in data_by_label:
                        continue
                    vals = data_by_label[label].get(branch, np.array([]))
                    if vals.size == 0:
                        continue
                    vals = vals[np.isfinite(vals)]
                    if len(vals) > 0:
                        vals_per_label[label] = vals
                bins = _shared_bins(list(vals_per_label.values()), args.nbins)
                fig, ax = plt.subplots(figsize=(8, 5))
                for i, label in enumerate(labels):
                    if label not in vals_per_label:
                        continue
                    ax.hist(
                        vals_per_label[label], bins=bins, histtype="step", density=True,
                        label=label, color=LABEL_COLORS[i % len(LABEL_COLORS)],
                        linewidth=1.5,
                    )
                ax.set_xlabel(branch)
                ax.set_ylabel("Density")
                ax.set_title(f"Raw: {branch}")
                ax.legend()
                fig.tight_layout()
                _save_fig(fig, raw_dir, f"{branch}.png")
                plt.close(fig)
                print(f"  Saved {branch}.png")

    plot_raw_correlation_matrices(data_by_label, groups, labels, n_canjet, raw_dir)

    print(f"Raw plots saved to {raw_dir}/")


def _build_tensors(file_paths, input_cfg, label=None):
    """Read friend tree ROOT files and build (j, o, a) tensors for dataPrep.

    Layout matches what dataPrep expects before reshape:
      j: (N, n_CanJet_features * 4)  — e.g. (N, 16) for [pt,eta,phi,mass]×4
      o: (N, n_NotCanJet_features * n_NotCanJet) — e.g. (N, 40)
      a: (N, n_ancillary)
    Features are concatenated in the order given by input_cfg, matching
    the reshape in dataPrep: j.view(n, n_features, 4), o.view(n, n_features, -1).
    """
    import torch
    import uproot
    import awkward as ak

    canjet_branches = list(input_cfg["feature_CanJet"])
    notcanjet_branches = list(input_cfg["feature_NotCanJet"])
    ancillary_branches = list(input_cfg["feature_ancillary"])
    n_notcanjet = input_cfg["n_NotCanJet"]

    n_canjet = 4
    j_list, o_list, a_list = [], [], []
    for path in file_paths:
        try:
            with uproot.open(path + ":Events") as tree:
                # Filter: only events with enough CanJets
                ncanjet = tree["nCanJet"].array(library="np")
                mask = ncanjet >= n_canjet

                # Event-level selection for FvT / SvB sub-classes
                if label in ("t4", "d4"):
                    if "fourTag" in tree:
                        mask = mask & (tree["fourTag"].array(library="np") != 0)
                    if label == "d4" and "SB" in tree:
                        mask = mask & (tree["SB"].array(library="np") != 0)
                elif label in ("t3", "d3", "multijet"):
                    if "threeTag" in tree:
                        mask = mask & (tree["threeTag"].array(library="np") != 0)
                elif label in ("ttbar", "ttHbb", "ggF", "ZH", "ZZ"):
                    if "fourTag" in tree:
                        mask = mask & (tree["fourTag"].array(library="np") != 0)

                # CanJet: jagged → pad to exactly 4 jets
                j_parts = []
                for b in canjet_branches:
                    arr = tree[b].array(library="ak")[mask]
                    padded = ak.fill_none(ak.pad_none(arr, n_canjet, clip=True), 0)
                    j_parts.append(ak.to_numpy(padded))
                j_list.append(np.concatenate(j_parts, axis=1))

                # NotCanJet: jagged → pad to n_notcanjet
                o_parts = []
                for b in notcanjet_branches:
                    arr = tree[b].array(library="ak")[mask]
                    padded = ak.fill_none(ak.pad_none(arr, n_notcanjet, clip=True), -1)
                    o_parts.append(ak.to_numpy(padded))
                o_list.append(np.concatenate(o_parts, axis=1))

                # Ancillary: scalars
                a_parts = []
                for b in ancillary_branches:
                    if b == "year":
                        match = re.search(r"UL(\d{2})", path)
                        if not match:
                            match = re.search(r"20(\d{2})", path)
                        if match:
                            y_val = float(match.group(1))
                        else:
                            raise ValueError(f"Could not parse year from path: {path}")
                        n_events = np.sum(mask)
                        arr = np.full((n_events, 1), y_val, dtype=np.float32)
                    elif b.startswith("year_"):
                        era_tag = b[len("year_"):]
                        n_events = int(np.sum(mask))
                        val = 1.0 if re.search(rf"(?<![A-Za-z0-9]){re.escape(era_tag)}(?![A-Za-z0-9])", path) else 0.0
                        arr = np.full((n_events, 1), val, dtype=np.float32)
                    else:
                        arr = ak.to_numpy(tree[b].array(library="ak")[mask])
                        if arr.ndim == 1:
                            arr = arr[:, np.newaxis]
                    a_parts.append(arr)
                a_list.append(np.concatenate(a_parts, axis=1))
        except Exception as e:
            print(f"  Warning: skipping {path}: {e}")

    # Files can be read fine but hold 0 events (e.g. a sparse declustered label); dataPrep's
    # reshape fails on an empty tensor, so treat that like no data.
    if not j_list or sum(len(j) for j in j_list) == 0:
        return None, None, None

    return (
        torch.tensor(np.concatenate(j_list), dtype=torch.float32),
        torch.tensor(np.concatenate(o_list), dtype=torch.float32),
        torch.tensor(np.concatenate(a_list), dtype=torch.float32),
    )


def _build_model(saved):
    """Reconstruct HCR or CoReNet model from checkpoint."""
    from src.classifier.ml.models.HCR import HCRArch

    arch = HCRArch.load(saved["arch"])
    if arch.network is not None:
        from corenet.models.config import parse_config
        from src.classifier.config.setting.HCR import Input
        from src.classifier.ml.models.HCR import _CoReNetNetwork, resolve_corenet_spec

        if arch.resolved is not None:
            spec = parse_config(arch.resolved)
        else:
            spec, _ = resolve_corenet_spec(
                arch,
                saved["label"],
                saved["input"]["feature_ancillary"],
                canjet_features=saved["input"].get("feature_CanJet"),
                notcanjet_features=saved["input"].get("feature_NotCanJet"),
            )
        inputs = arch.inputs or {"b": Input.CanJet, "other": Input.NotCanJet}
        corenet = _CoReNetNetwork(device="cpu", inputs=inputs, spec=spec)
        corenet.nn.load_state_dict(saved["model"])
        corenet.nn.eval()
        return corenet

    try:
        from coffea4bees.classifier.nn.blocks.HCR import HCR as HCRNet
    except ImportError:
        from src.classifier.nn.blocks.HCR import HCR as HCRNet

    extra = {}
    if "offsets" in saved["model"]:
        from coffea4bees.classifier.model.HCR_lowpt import HCR_lowpt as HCRNet
    else:
        # The training's candidate-jet features (as ml/models/HCR.py builds it): the network
        # sizes its per-jet input from their count, so the 4-feature default fails to load a
        # model trained with extra CanJet features (e.g. the c6 b-tag set, 16).
        extra["canJetFeatures"] = saved["input"].get("feature_CanJet", ("pt", "eta", "phi", "mass"))

    nn = HCRNet(
        dijetFeatures=arch.n_features,
        quadjetFeatures=arch.n_features,
        ancillaryFeatures=saved["input"]["feature_ancillary"],
        useOthJets="attention" if arch.attention else "",
        device="cpu",
        nClasses=len(saved["label"]),
        use_attention_gate=getattr(arch, "use_attention_gate", False),
        use_kv_proj=getattr(arch, "use_kv_proj", False),
        **extra,
    )
    nn.load_state_dict(saved["model"])
    nn.eval()
    return nn


def _dataprep_tensor_info(input_cfg):
    """Map post-dataPrep tensor keys to human-readable feature names."""
    ancillary_names = list(input_cfg["feature_ancillary"])
    extra_can = list(input_cfg.get("feature_CanJet", ()))[4:]
    extra_notcan = list(input_cfg.get("feature_NotCanJet", ()))[5:]
    return {
        "j": ["log(1+pt)", "eta", "deltaPhi", "log(1+mass)"] + extra_can,
        "d": ["log(1+pt)", "eta", "deltaPhi", "log(1+mass)"],
        "q": ["log(1+pt)", "eta", "log(1+mass)"],
        "a": [_ancillary_post_name(n) for n in ancillary_names],
        "o": ["log(1+pt)", "eta", "log(1+mass)", "isSelJet/isCanJet"] + extra_notcan,
    }


def _run_dataprep(model, j, o, a):
    """Run input preparation for either legacy HCR or CoReNet, returning dict of numpy tensors."""
    import torch

    if hasattr(model, "inputEmbed"):
        with torch.no_grad():
            j_out, d_out, q_out, a_out, o_out, *_ = model.inputEmbed.dataPrep(j, o, a)
        return {
            "j": j_out.numpy(),
            "d": d_out.numpy(),
            "q": q_out.numpy(),
            "a": a_out.numpy(),
            "o": o_out.numpy() if o_out is not None else None,
        }

    from src.classifier.config.setting.HCR import Input

    batch = {
        Input.CanJet: j,
        Input.NotCanJet: o,
        Input.ancillary: a,
    }
    with torch.no_grad():
        inputs = model.inputs(batch, device="cpu")
        prep = model.nn._prepare(inputs)
    h = model.main
    hp = prep["hyp"][h]
    first = hp["first"]
    slot_feats = hp["slot_feats"][first]
    j_out = torch.stack(slot_feats, dim=3).reshape(
        slot_feats[0].shape[0], slot_feats[0].shape[1], -1
    )
    d_out = prep["embed_in"][first] if first != h else None
    q_out = prep["embed_in"][h]
    a_out = prep["event"]
    o_out = hp["context"]["feats"] if "context" in hp else None
    return {
        "j": j_out.numpy(),
        "d": d_out.numpy() if d_out is not None else None,
        "q": q_out.numpy(),
        "a": a_out.numpy(),
        "o": o_out.numpy() if o_out is not None else None,
    }


def _ancillary_post_name(raw_name):
    """Map raw ancillary feature name to its post-dataPrep description."""
    if "nSelJets" in raw_name:
        return f"log({raw_name})"
    return raw_name


def plot_dataprep(args, saved, files_by_label):
    """Run dataPrep on raw inputs and plot the transformed features."""
    model = _build_model(saved)
    labels = saved["label"]
    input_cfg = saved["input"]
    tensor_info = _dataprep_tensor_info(input_cfg)

    # Run dataPrep per label
    results = {}
    for label in labels:
        paths = files_by_label.get(label, [])
        if not paths:
            continue
        print(f"Building tensors for {label} ({len(paths)} files)...")
        j, o, a = _build_tensors(paths, input_cfg, label=label)
        if j is None:
            print(f"  No data loaded for {label}, skipping")
            continue
        print(f"  Running dataPrep ({j.shape[0]} events)...")
        results[label] = _run_dataprep(model, j, o, a)

    dp_dir = os.path.join(args.output_dir, "dataprep")
    if not dp_dir.startswith("root://"):
        os.makedirs(dp_dir, exist_ok=True)

    for tensor_name, feat_names in tensor_info.items():
        for feat_idx, feat_name in enumerate(feat_names):
            # Collect values per label for shared binning
            vals_per_label = {}
            for label in labels:
                if label not in results:
                    continue
                tensor = results[label][tensor_name]
                if tensor is None:
                    continue
                vals = tensor[:, feat_idx, :].flatten()
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    vals_per_label[label] = vals
            bins = _shared_bins(list(vals_per_label.values()), args.nbins)
            fig, ax = plt.subplots(figsize=(8, 5))
            for i, label in enumerate(labels):
                if label not in vals_per_label:
                    continue
                ax.hist(
                    vals_per_label[label], bins=bins, histtype="step", density=True,
                    label=label, color=LABEL_COLORS[i % len(LABEL_COLORS)],
                    linewidth=1.5,
                )
            ax.set_xlabel(f"{tensor_name}[{feat_idx}]: {feat_name}")
            ax.set_ylabel("Density")
            ax.set_title(f"dataPrep: {tensor_name} — {feat_name}")
            ax.legend()
            fig.tight_layout()
            safe_name = feat_name.replace("(", "").replace(")", "").replace("+", "p").replace("/", "_").replace(" ", "_")
            _save_fig(fig, dp_dir, f"{tensor_name}_{feat_idx}_{safe_name}.png")
            plt.close(fig)
            print(f"  Saved {tensor_name}_{feat_idx}_{safe_name}.png")

    print(f"DataPrep plots saved to {dp_dir}/")


if __name__ == "__main__":
    main()
