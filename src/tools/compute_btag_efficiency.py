"""MC b-tagging efficiency maps for the fixed-WP b-tag SF.

Input: the output file(s) of an efficiency processor (e.g. coffea4bees
processor_btag_efficiency.py), with the jet columns `pt`, `eta`, `hadronFlavour`, `btagScore`
under output["jets"]["<process>|<year>"]. The files are read one at a time (the jet columns are
large), so each sample and year must be contained in one file.

For each sample and year the jets are passed to the BTV function compute_btagging_efficiency()
(src/physics/objects/btv_tools/btag_sf.py) for all the working points of the tagger in the BTV
file of the year, and the map is checked with validate_efficiency_map(). The maps of a year are
written to one file, with one correction per sample, named after the sample:

    <output>/btagEff_<year>.json      corrections <process>(wp, flav, abseta, pt)

together with the efficiency plots and a summary (<output>/btag_efficiency_summary.yml). The
processes are the keys of the input: a sample split in categories (e.g. the ttB, ttC and ttLF
events of a ttbar sample) comes as one process per category and gets one map per category.

    python -m src.tools.compute_btag_efficiency -i jets__*.coffea -o output_dir

The plots use the CMS style of mplhep. To make them again from existing map files, without
reading the jets and without touching the maps:

    python -m src.tools.compute_btag_efficiency --plot-maps output_dir/btagEff_*.json -o output_dir
"""

import argparse
import json
import logging
import os
import re

import awkward as ak
import correctionlib
import numpy as np
import yaml
from coffea.util import load

from src.physics.objects.btag_fixedwp import efficiency_name, fixedwp_wp_values
from src.physics.objects.btv_tools.btag_sf import (
    _ABSETA_EDGES,
    _FLAVOR_LABEL,
    _FLAVORS,
    _PT_EDGES,
    compute_btagging_efficiency,
    validate_efficiency_map,
)

KEY_SEPARATOR = "|"
COLUMNS = ("pt", "eta", "hadronFlavour", "btagScore")


def map_file_name(year: str) -> str:
    return f"btagEff_{year}.json"


def _values(column) -> np.ndarray:
    """numpy array of a coffea column_accumulator (or of a plain array)."""
    return np.asarray(getattr(column, "value", column))


def build_jets(columns: dict, btag_algo: str) -> ak.Array:
    """Jet collection, as one "event", with the fields read by compute_btagging_efficiency."""
    missing = [c for c in COLUMNS if c not in columns]
    if missing:
        raise KeyError(f"Missing jet column(s) {missing} (found: {list(columns)})")
    arrays = {c: _values(columns[c]) for c in COLUMNS}
    n = len(arrays["pt"])
    if any(len(a) != n for a in arrays.values()):
        raise ValueError(f"Jet columns of different lengths: { {c: len(a) for c, a in arrays.items()} }")
    jets = ak.zip(
        {
            "pt": arrays["pt"],
            "eta": arrays["eta"],
            "hadronFlavour": arrays["hadronFlavour"].astype(np.int64),
            btag_algo: arrays["btagScore"],
        }
    )
    return ak.unflatten(jets, np.array([n]))


def jet_counts(jets: ak.Array) -> dict:
    """{flavour: number of jets per (abseta, pt) bin}, in the binning of the map (flow clamped)."""
    pt = np.clip(ak.to_numpy(ak.flatten(jets["pt"])), _PT_EDGES[0], np.nextafter(_PT_EDGES[-1], 0))
    abseta = np.clip(np.abs(ak.to_numpy(ak.flatten(jets["eta"]))), _ABSETA_EDGES[0], np.nextafter(_ABSETA_EDGES[-1], 0))
    flav = ak.to_numpy(ak.flatten(jets["hadronFlavour"]))
    return {
        f: np.histogram2d(abseta[flav == f], pt[flav == f], bins=(_ABSETA_EDGES, _PT_EDGES))[0]
        for f in _FLAVORS
    }


def check_map(efficiency_map, working_points: list, counts: dict, label: str, min_jets: float) -> dict:
    """Warn about the bins where the map is unreliable; returns their numbers.

    Only the bins with jets are reported as degenerate. A bin with efficiency exactly 0 or 1 makes a factor of the event weight vanish (the BTV
    function then sets the weight to 1), and so does a bin where two working points have the
    same efficiency.
    """
    abseta = 0.5 * (np.array(_ABSETA_EDGES[:-1]) + np.array(_ABSETA_EDGES[1:]))
    pt = 0.5 * (np.array(_PT_EDGES[:-1]) + np.array(_PT_EDGES[1:]))
    grid_eta, grid_pt = [g.ravel() for g in np.meshgrid(abseta, pt, indexing="ij")]
    report = {"empty_bins": 0, "low_stat_bins": 0, "degenerate_bins": 0}
    for flav in _FLAVORS:
        n = counts[flav].ravel()
        report["empty_bins"] += int(np.sum(n == 0))
        report["low_stat_bins"] += int(np.sum((n > 0) & (n < min_jets)))
        effs = [1.0] + [
            np.asarray(efficiency_map.evaluate(wp, np.full(len(n), flav), grid_eta, grid_pt))
            for wp in working_points
        ] + [0.0]
        degenerate = np.zeros(len(n), dtype=bool)
        for hi, lo in zip(effs[:-1], effs[1:]):
            degenerate |= (hi - lo) <= 0
        degenerate &= n > 0
        report["degenerate_bins"] += int(np.sum(degenerate))
        for i in np.flatnonzero((n == 0) | (n < min_jets) | degenerate):
            logging.warning(
                f"{label}: {_FLAVOR_LABEL[flav]} jets, |eta| ~ {grid_eta[i]:.2f}, pT ~ {grid_pt[i]:.0f} GeV: "
                f"{int(n[i])} jets" + (", degenerate efficiencies" if degenerate[i] else "")
            )
    return report


def compute_map(columns: dict, btag_algo: str, wp_values: dict, label: str = "", min_jets: float = 100.0,
                check_wps: list | None = None):
    """Efficiency CorrectionSet (JSON text), evaluator and checks for one sample and year.

    The map holds all the working points of `wp_values`; `check_wps` are the ones the checks
    are done for (default: all), i.e. the ones the analysis applies the SF for.
    """
    jets = build_jets(columns, btag_algo)
    if len(jets[0]) == 0:
        raise ValueError(f"{label}: no jets to compute the b-tagging efficiency from")
    cset = compute_btagging_efficiency(jets, btag_algo, wp_values)
    efficiency_map = cset[efficiency_name(btag_algo)]
    validate_efficiency_map(efficiency_map)
    text = getattr(cset, "_data", None)
    if not isinstance(text, str):
        raise RuntimeError("Cannot get the JSON text of the efficiency CorrectionSet (correctionlib internals changed?)")
    counts = jet_counts(jets)
    working_points = [wp for wp in dict(sorted(wp_values.items(), key=lambda item: item[1])) if not check_wps or wp in check_wps]
    unknown = [wp for wp in (check_wps or []) if wp not in wp_values]
    if unknown:
        raise KeyError(f"{label}: working point(s) {unknown} not available for {btag_algo} (available: {list(wp_values)})")
    report = check_map(efficiency_map, working_points, counts, label, min_jets)
    report["checked_working_points"] = working_points
    report["nJet"] = {_FLAVOR_LABEL[f]: int(counts[f].sum()) for f in _FLAVORS}
    return text, efficiency_map, report


def named_correction(text: str, process: str, btag_algo: str) -> dict:
    """The efficiency correction of a CorrectionSet from compute_btagging_efficiency, named `process`."""
    name = efficiency_name(btag_algo)
    corrections = [c for c in json.loads(text)["corrections"] if c["name"] == name]
    if len(corrections) != 1:
        raise KeyError(f"Expected one correction '{name}' in the efficiency CorrectionSet, found {len(corrections)}")
    correction = corrections[0]
    correction["name"] = process
    # the description names the discriminator: BtagEfficiency.get checks it against the analysis one
    correction["description"] = f"MC b-tagging efficiency of {process} for {btag_algo}. " + (
        "Axes: wp (string), flav (int: 0=udsg, 4=c, 5=b), abseta (float), pt (float)."
    )
    return correction


def write_maps(corrections: list, path: str, year: str):
    """Write the maps of a year to one file and check that each of them reads back as a valid map."""
    names = [c["name"] for c in corrections]
    if len(set(names)) != len(names):
        raise ValueError(f"Repeated sample(s) in the efficiency maps of {year}: {names}")
    cset = {
        "schema_version": 2,
        "description": f"MC b-tagging efficiency maps {year}",
        "corrections": corrections,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(cset, f, indent=1)
    written = correctionlib.CorrectionSet.from_file(path)
    for name in names:
        validate_efficiency_map(written[name])
    logging.info(f"Wrote {path} ({len(names)} samples: {names})")


def plot_map(efficiency_map, working_points: list, btag_algo: str, label: str, outdir: str):
    """Efficiency plots of one sample (BTV plotting function) in the CMS style of mplhep."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    from src.physics.objects.btv_tools.plotting import plot_btagging_efficiency

    # The style is applied for these plots only. The BTV function sets its own figure size and
    # the font sizes of labels, title and legend (11-13 pt for an 8x6 figure): the tick labels
    # of the CMS style, meant for a 10x10 figure, are scaled to match them.
    with plt.style.context([hep.style.CMS, {"xtick.labelsize": 13, "ytick.labelsize": 13}]):
        plot_btagging_efficiency(efficiency_map, working_points, btag_algo, label, outdir)


def plot_existing_maps(map_files: list, output: str, corrections_metadata: dict):
    """Efficiency plots of all the samples of existing map files (btagEff_<year>.json)."""
    for path in map_files:
        match = re.fullmatch(r"btagEff_(.+)\.json", os.path.basename(path))
        if not match:
            raise ValueError(f"Cannot get the year from the file name {path} (expected btagEff_<year>.json)")
        year = match.group(1)
        btag_algo = corrections_metadata[year]["btag_algo"]
        working_points = list(fixedwp_wp_values(corrections_metadata[year]["btagSF"], btag_algo))
        cset = correctionlib.CorrectionSet.from_file(path)
        for process in sorted(cset.keys()):
            efficiency_map = cset[process]
            validate_efficiency_map(efficiency_map)
            if btag_algo not in efficiency_map.description:
                raise ValueError(f"{path}: the map '{process}' was not derived for {btag_algo} ({efficiency_map.description})")
            plot_map(efficiency_map, working_points, btag_algo, f"{process} {year}", os.path.join(output, "plots", year, process))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", nargs="+", help="Input coffea file(s) with the jet columns")
    parser.add_argument("--plot-maps", nargs="+", default=None, metavar="MAP",
                        help="Only make the efficiency plots of these existing map files (btagEff_<year>.json)")
    parser.add_argument("-o", "--output", required=True, help="Output folder")
    parser.add_argument("--corrections", default="src/physics/corrections.yml",
                        help="Corrections metadata: b-tag algorithm (btag_algo) and BTV file (btagSF) of each year")
    parser.add_argument("--working-points", nargs="*", default=None,
                        help="Working points the checks are done for (default: all). The maps always hold all of them")
    parser.add_argument("--min-jets", type=float, default=100.0, help="Warn for bins with fewer jets")
    parser.add_argument("--no-plots", action="store_true", help="Do not produce the efficiency plots")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with open(args.corrections) as f:
        corrections_metadata = yaml.safe_load(f)

    if args.plot_maps:
        if args.input:
            parser.error("--plot-maps only makes plots from existing maps: it cannot be combined with -i")
        plot_existing_maps(args.plot_maps, args.output, corrections_metadata)
        return
    if not args.input:
        parser.error("-i/--input is required (or --plot-maps to plot existing maps)")

    summary = {}
    done = {}
    corrections = {}
    for input_file in args.input:
        samples = load(input_file).get("jets")
        if not samples:
            raise ValueError(f"No jets in {input_file}")
        for key in sorted(samples):
            if key in done:
                raise ValueError(f"{key} found in both {done[key]} and {input_file}: merge the jet columns of a sample first")
            done[key] = input_file
            process, year = key.split(KEY_SEPARATOR)
            btag_algo = corrections_metadata[year]["btag_algo"]
            wp_values = fixedwp_wp_values(corrections_metadata[year]["btagSF"], btag_algo)
            label = f"{process} {year}"
            if len(_values(samples[key]["pt"])) == 0:
                # e.g. a category of a split sample without events: no map, so that using it
                # in the analysis fails instead of silently taking efficiencies of 0
                logging.warning(f"{label}: no jets, no efficiency map written")
                summary.setdefault(year, {})[process] = {"nJet": {_FLAVOR_LABEL[f]: 0 for f in _FLAVORS}, "skipped": True}
                continue
            logging.info(f"{label}: {btag_algo}, working points {wp_values}")
            text, efficiency_map, report = compute_map(samples[key], btag_algo, wp_values, label, args.min_jets, args.working_points)
            corrections.setdefault(year, []).append(named_correction(text, process, btag_algo))
            summary.setdefault(year, {})[process] = report | {"btag_algo": btag_algo, "working_points": wp_values}
            if not args.no_plots:
                plot_map(efficiency_map, list(wp_values), btag_algo, label, os.path.join(args.output, "plots", year, process))
        del samples

    for year in sorted(corrections):
        write_maps(sorted(corrections[year], key=lambda c: c["name"]), os.path.join(args.output, map_file_name(year)), year)

    path = os.path.join(args.output, "btag_efficiency_summary.yml")
    with open(path, "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    logging.info(f"Wrote {path}")


if __name__ == "__main__":
    main()
