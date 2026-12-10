"""Fixed working point b-tagging scale factors (one or several working points).

The fixed-WP SFs (``<tagger>_comb`` for b and c jets, ``<tagger>_light`` for light jets) are applied
as an event weight built from the SFs and from the MC b-tagging efficiencies, following the BTV
prescription
https://btv-wiki.docs.cern.ch/PerformanceCalibration/fixedWPSFRecommendations/#scale-factor-recommendations-for-event-reweighting

The efficiencies must be measured in the analysis phase space before any b-tag requirement. They
are derived by ``processor_btag_efficiency.py`` + ``src/tools/compute_btag_efficiency.py`` and
stored as one correctionlib file per sample and year, holding the correction
``<tagger>_efficiency(wp, flav, abseta, pt)``.

The computations themselves are the ones of the BTV library, vendored in ``src/physics/objects/btv_tools``:
``compute_btagging_efficiency``, ``validate_efficiency_map`` and
``compute_btag_event_weight_multi_wp`` (the same function for one and for several WPs).
"""

import functools
import gzip
import json
import logging

import awkward as ak
import correctionlib
import fsspec
import numpy as np

from src.physics.objects.btv_tools.btag_sf import (
    compute_btag_event_weight_multi_wp,
    correctionlib_keys,
    validate_efficiency_map,
)

CENTRAL = "central"

# Total and era-(un)correlated variations of the heavy-flavour SF: not part of the breakdown
# into sources (they would double count it)
_HEAVY_NOT_A_SOURCE = ("correlated", "uncorrelated")

# Prefix of the variation names: CMS_btag_hf_<source>, CMS_btag_lf_<source>
HEAVY_PREFIX = "hf"
LIGHT_PREFIX = "lf"


def tagger_key(btag_algo: str) -> str:
    """NanoAOD discriminator branch (btagUParTAK4B) -> correctionlib tagger name (UParTAK4)."""
    if btag_algo not in correctionlib_keys:
        raise ValueError(f"b-tag algorithm '{btag_algo}' not recognized. Available: {list(correctionlib_keys)}")
    return correctionlib_keys[btag_algo]


def efficiency_name(btag_algo: str) -> str:
    """Name of the efficiency correction written by compute_btagging_efficiency."""
    return f"{tagger_key(btag_algo)}_efficiency"


# ---------------------------------------------------------------------------------------------
# BTV scale factor file
# ---------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def _sf_set(correction_file: str):
    return correctionlib.CorrectionSet.from_file(correction_file)


def _category_keys(node, input_name: str) -> list[str]:
    """Keys of the first category node on `input_name` found in a correction."""
    if not isinstance(node, dict):
        return []
    if node.get("nodetype") == "category":
        if node["input"] == input_name:
            return [str(c["key"]) for c in node["content"]]
        children = [c["value"] for c in node["content"]]
    else:
        children = node.get("content", [])
        children = children if isinstance(children, list) else [children]
    for child in children:
        keys = _category_keys(child, input_name)
        if keys:
            return keys
    return []


@functools.lru_cache(maxsize=16)
def _sf_file_summary(correction_file: str) -> dict:
    """{correction name: {"systematics": [...], "wp_values": {...}}} of a BTV file."""
    opener = gzip.open if str(correction_file).endswith(".gz") else open
    with opener(correction_file, "rt") as f:
        data = json.load(f)
    summary = {}
    for corr in data["corrections"]:
        entry = {"systematics": _category_keys(corr["data"], "systematic")}
        if corr["name"].endswith("_wp_values"):
            entry["wp_values"] = {str(c["key"]): float(c["value"]) for c in corr["data"]["content"]}
        summary[corr["name"]] = entry
    return summary


def fixedwp_wp_values(correction_file: str, btag_algo: str) -> dict:
    """{WP: threshold} of the tagger in a BTV file, ordered from loosest to tightest."""
    name = f"{tagger_key(btag_algo)}_wp_values"
    summary = _sf_file_summary(correction_file)
    if name not in summary:
        raise KeyError(f"No '{name}' in {correction_file} (available: {list(summary)})")
    return dict(sorted(summary[name]["wp_values"].items(), key=lambda item: item[1]))


def fixedwp_sources(correction_file: str, btag_algo: str) -> dict:
    """Uncertainty sources of the fixed-WP SFs available in a BTV file.

    Returns ``{"heavy": [...], "light": [...]}``. Heavy flavour: the full breakdown of
    ``<tagger>_comb``, i.e. every source except the total and its era-correlated / uncorrelated
    split. Light flavour: ``<tagger>_light`` only provides the correlated / uncorrelated split.
    """
    key = tagger_key(btag_algo)
    summary = _sf_file_summary(correction_file)
    sources = {}
    for flavour, name in (("heavy", f"{key}_comb"), ("light", f"{key}_light")):
        if name not in summary:
            raise KeyError(
                f"No fixed-WP SF '{name}' in {correction_file} (available: {list(summary)})"
            )
        systematics = summary[name]["systematics"]
        found = [s[len("up_"):] for s in systematics if s.startswith("up_")]
        found = [s for s in found if f"down_{s}" in systematics]
        if flavour == "heavy":
            found = [s for s in found if s not in _HEAVY_NOT_A_SOURCE]
        sources[flavour] = found
    return sources


def fixedwp_variations(correction_file: str, btag_algo: str, uncertainties=None) -> dict:
    """``{variation name: (flavour, source)}`` in a fixed order.

    uncertainties: None for everything available in the file (see :func:`fixedwp_sources`), or
    ``{"heavy": [sources], "light": [sources]}`` to restrict it.
    """
    available = fixedwp_sources(correction_file, btag_algo)
    requested = available if uncertainties is None else {k: list(uncertainties.get(k) or []) for k in available}
    variations = {}
    for flavour, prefix in (("heavy", HEAVY_PREFIX), ("light", LIGHT_PREFIX)):
        for source in requested[flavour]:
            if source not in available[flavour]:
                raise KeyError(
                    f"b-tag SF uncertainty '{source}' not available for {flavour} flavour in "
                    f"{correction_file} (available: {available[flavour]})"
                )
            variations[f"{prefix}_{source}"] = (flavour, source)
    return variations


def check_working_points(correction_file: str, btag_algo: str, working_points, analysis_wps: dict | None = None) -> list:
    """Validate the WPs and return them ordered from loosest to tightest.

    Each WP must be calibrated in the BTV file and, when the analysis cuts on a WP of the same
    name (`analysis_wps`, the `btagWP` of corrections.yml), the two thresholds must be equal:
    a fixed-WP SF is only valid for the threshold it was measured at.
    """
    if isinstance(working_points, str):
        working_points = [working_points]
    working_points = list(working_points or [])
    if not working_points:
        raise ValueError("Fixed-WP b-tag SF requested but no working point was given")
    if len(set(working_points)) != len(working_points):
        raise ValueError(f"Repeated b-tag working points: {working_points}")
    official = fixedwp_wp_values(correction_file, btag_algo)
    for wp in working_points:
        if wp not in official:
            raise KeyError(f"b-tag working point '{wp}' not in {correction_file} for {btag_algo} (available: {list(official)})")
        if analysis_wps and wp in analysis_wps and not np.isclose(float(analysis_wps[wp]), official[wp], rtol=1e-6, atol=0):
            raise ValueError(
                f"b-tag working point '{wp}' of {btag_algo}: the analysis cuts at {analysis_wps[wp]} but the "
                f"fixed-WP SF is measured at {official[wp]} ({correction_file}). Fixed-WP SFs cannot be used for it."
            )
    return [wp for wp in official if wp in working_points]


# ---------------------------------------------------------------------------------------------
# Event weight
# ---------------------------------------------------------------------------------------------
def apply_btag_sf_fixedwp(
    jets,
    btag_algo: str,
    correction_file: str,
    efficiency_map,
    working_points,
    analysis_wps: dict | None = None,
    run_systematics: bool = False,
    uncertainties: dict | None = None,
) -> tuple[dict, list]:
    """Fixed-WP b-tag SF event weights, for one or several working points.

    Parameters
    ----------
    jets :
        Jets of the analysis (all selected jets, tagged or not), with the fields `pt`, `eta`,
        `hadronFlavour` and the discriminator `btag_algo`.
    btag_algo : str
        NanoAOD discriminator branch, e.g. ``btagUParTAK4B``.
    correction_file : str
        BTV correctionlib file with ``<tagger>_comb``, ``<tagger>_light``, ``<tagger>_wp_values``.
    efficiency_map :
        ``<tagger>_efficiency`` correction of the sample (see :class:`BtagEfficiency`).
    working_points : list
        One or several WPs, e.g. ``["M"]`` or ``["M", "T"]``.
    analysis_wps : dict, optional
        ``{WP: threshold}`` used by the analysis, checked against the BTV file.
    run_systematics : bool
        Also compute the up / down variations.
    uncertainties : dict, optional
        Restriction of the sources, see :func:`fixedwp_variations`.

    Returns
    -------
    (weights, variation names): `weights` has the same layout as the output of ``apply_btag_sf``,
    ``btagSF_central`` and, per variation, ``btagSF_up_<name>`` and ``btagSF_down_<name>``.
    """
    working_points = check_working_points(correction_file, btag_algo, working_points, analysis_wps)
    validate_efficiency_map(efficiency_map)
    sf_set = _sf_set(correction_file)

    # Only what the BTV function reads, as plain arrays
    jets = ak.zip(
        {
            "pt": ak.values_astype(jets.pt, np.float64),
            "eta": ak.values_astype(jets.eta, np.float64),
            "hadronFlavour": ak.values_astype(jets.hadronFlavour, np.int64),
            btag_algo: ak.values_astype(jets[btag_algo], np.float64),
        }
    )
    jets = ak.to_packed(jets)

    def weight(variation_heavy, variation_light):
        return compute_btag_event_weight_multi_wp(
            jets,
            btag_algo,
            sf_set,
            efficiency_map,
            working_points,
            variation_heavy,
            variation_light,
            # the BTV function asserts on negative products: keep it for the central value only
            ignore_warnings=not (variation_heavy == CENTRAL and variation_light == CENTRAL),
        )

    weights = {"btagSF_central": weight(CENTRAL, CENTRAL)}
    names = []
    if run_systematics:
        for name, (flavour, source) in fixedwp_variations(correction_file, btag_algo, uncertainties).items():
            names.append(name)
            for direction in ("up", "down"):
                varied = f"{direction}_{source}"
                weights[f"btagSF_{direction}_{name}"] = (
                    weight(varied, CENTRAL) if flavour == "heavy" else weight(CENTRAL, varied)
                )
    return weights, names


# ---------------------------------------------------------------------------------------------
# Efficiency maps
# ---------------------------------------------------------------------------------------------
def load_btag_efficiency(path: str) -> str:
    """Read an efficiency file (local path or ``root://`` URL) and return its JSON text."""
    compression = "gzip" if str(path).endswith(".gz") else None
    with fsspec.open(path, "rt", compression=compression) as f:
        text = f.read()
    logging.info(f"Loaded b-tagging efficiency from {path}")
    return text


def build_btag_efficiency(text: str, btag_algo: str):
    """Build and validate the ``<tagger>_efficiency`` evaluator from the JSON text of a file."""
    name = efficiency_name(btag_algo)
    cset = correctionlib.CorrectionSet.from_string(text)
    if name not in list(cset.keys()):
        raise KeyError(f"No '{name}' in the b-tagging efficiency file (available: {list(cset.keys())})")
    efficiency_map = cset[name]
    validate_efficiency_map(efficiency_map)
    return efficiency_map


class BtagEfficiency:
    """Per-sample, per-year access to the efficiency files, to be stored on a processor.

    Parameters
    ----------
    files : str | dict
        One path with the placeholders ``{sample}`` and ``{year}``, or a dict ``{year: path}``
        whose paths contain ``{sample}``.
    sample_map : dict, optional
        ``{sample: sample whose map is used}``. Samples not listed use their own name.

    Files are read on first use (on the worker) and the evaluators are not pickled.
    """

    def __init__(self, files, sample_map: dict | None = None):
        if not files:
            raise ValueError("Fixed-WP b-tag SF requested but no b-tagging efficiency file was given (btag_efficiency_file)")
        self.files = dict(files) if isinstance(files, dict) else str(files)
        self.sample_map = dict(sample_map) if sample_map else {}
        self._cache = {}

    def __getstate__(self):
        return self.__dict__ | {"_cache": {}}

    def path(self, year: str, sample: str) -> str:
        if isinstance(self.files, dict):
            if year not in self.files:
                raise KeyError(f"No b-tagging efficiency file for year '{year}' (available: {list(self.files)})")
            template = self.files[year]
        else:
            template = self.files
        return template.format(year=year, sample=self.sample_map.get(sample, sample))

    def get(self, year: str, sample: str, btag_algo: str):
        """``<tagger>_efficiency`` evaluator of `sample` in `year`."""
        key = (year, sample, btag_algo)
        if key not in self._cache:
            path = self.path(year, sample)
            try:
                text = load_btag_efficiency(path)
            except FileNotFoundError as e:
                # Do not fall back to another sample: the efficiencies are sample dependent
                raise FileNotFoundError(
                    f"No b-tagging efficiency map for sample '{sample}' in {year}: {path} not found. "
                    "Derive it (Snakefile_btag_efficiency.smk) or use btag_efficiency_sample_map "
                    "to point it to another sample."
                ) from e
            self._cache[key] = build_btag_efficiency(text, btag_algo)
        return self._cache[key]
