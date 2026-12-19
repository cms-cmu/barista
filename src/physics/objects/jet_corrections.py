import os, sys
import tarfile
import logging
import gzip
import json

import numpy as np
import awkward as ak
import correctionlib


def extract_jetmet_tar_files(tar_file_name: str=None,
                            jet_type: str='AK4PFchs'
                            ):
    """Extracts a tar.gz file to a specified path and returns a list of extracted files with their locations.

    Args:
        tar_file_name: The name of the tar.gz file.
        jet_type: The type of jet to apply correction

    Returns:
        A list of tuples, where each tuple contains the file name and its full path.
    """

    extracted_files = []
    # Prefer Condor scratch, then TMPDIR, then fallback to /tmp
    extract_path = (
        os.getenv("_CONDOR_SCRATCH_DIR")
        or os.getenv("TMPDIR")
        or f"/tmp/{os.getenv('USER') or os.getuid()}/"
    )
    os.makedirs(extract_path, exist_ok=True)

    with tarfile.open(tar_file_name, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                # Extract the file to the specified path
                member.name = os.path.basename(member.name)  # Remove any directory structure from the archive

                new_file_name = member.name
                if ('Puppi' in jet_type) and (jet_type in member.name):
                    if ('Summer23' not in member.name) and ('Summer24' not in member.name):  # only apply to old JECs where puppi and CHS files have different name formats
                        new_file_name = member.name.replace('_', '', 1) #22 and 23 corrections have different name formats
                        member.name = new_file_name

                new_file_path = os.path.join(extract_path, new_file_name)

                if not os.path.isfile(new_file_path):
                    tar.extract(member, path=extract_path)
                    old_file_path = os.path.join(extract_path, member.name)
                    # Rename the file if the name was changed
                    if old_file_path != new_file_path:
                        os.rename(old_file_path, new_file_path)

                # Get the full path of the extracted file
                file_path = os.path.join(extract_path, member.name)
                if jet_type in member.name:
                    extracted_files.append(f"* * {file_path}")

    logging.debug(f"Extracted files for jet type {jet_type}: {extracted_files}")

    return extracted_files

# following example here: https://github.com/CoffeaTeam/coffea/blob/master/tests/test_jetmet_tools.py#L529
def apply_jerc_corrections( event,
                    corrections_metadata: dict = {},
                    run_systematics: bool = False,
                    isMC: bool = False,
                    dataset: str = None,
                    jet_type: str = 'AK4PFchs',
                    jec_levels: list = ["L1FastJet", "L2Relative", "L2L3Residual", "L3Absolute"],
                    jer_levels: list = ["PtResolution", "SF"],
                    jet_corr_factor: float = 1.0
                    ):

    """Legacy txt/tarball JERC path (``JEC_MC`` / ``JEC_DATA`` / ``JER_MC`` /
    ``JES_uncertainties`` keys). Superseded by :func:`apply_jerc_corrections_jsonpog`
    (``jec`` / ``jes_unc`` keys); kept for Run 2 only -- Run 3 eras carry no tarball
    metadata and must use the JSON-POG path.
    """
    logging.info(f"Applying JEC/JER corrections for {dataset}")

    if isMC:
        jec_file = corrections_metadata['JEC_MC']
    else:
        jec_data = corrections_metadata['JEC_DATA']
        jec_file = None
        for key in sorted(jec_data, key=len, reverse=True):
            if dataset.endswith(key):
                jec_file = jec_data[key]
                break
        if jec_file is None:
            raise KeyError(f"No JEC_DATA key matched dataset {dataset!r}; available keys: {list(jec_data.keys())}")
    extracted_files = extract_jetmet_tar_files(jec_file, jet_type=jet_type)
    if run_systematics: jec_levels.append("RegroupedV2")
    weight_sets = list(set([file for level in jec_levels for file in extracted_files if level in file]))  ## list(set()) to remove duplicates

    if isMC and ('202' not in dataset):
        jer_file = corrections_metadata["JER_MC"]
        extracted_files = extract_jetmet_tar_files(jer_file, jet_type=jet_type)
        weight_sets += [file for level in jer_levels for file in extracted_files if level in file]

    logging.debug(f"For {dataset}, applying these corrections: {weight_sets}")

    event['Jet', 'pt_raw']    = (1 - event.Jet.rawFactor) * event.Jet.pt * jet_corr_factor
    event['Jet', 'mass_raw']  = (1 - event.Jet.rawFactor) * event.Jet.mass * jet_corr_factor
    nominal_jet = event.Jet
    if isMC: nominal_jet['pt_gen'] = ak.values_astype(ak.fill_none(nominal_jet.matched_gen.pt, 0), np.float32)

    nominal_jet['rho_value'] = ak.broadcast_arrays((event.Rho.fixedGridRhoFastjetAll if 'Rho' in event.fields else event.fixedGridRhoFastjetAll), nominal_jet.pt)[0]

    from coffea.lookup_tools import extractor
    extract = extractor()
    extract.add_weight_sets(weight_sets)
    extract.finalize()
    evaluator = extract.make_evaluator()

    from src.physics.objects.jetmet_tools import CorrectedJetsFactory
    from coffea.jetmet_tools import JECStack
    jec_stack_names = []
    for key in evaluator.keys():
        jec_stack_names.append(key)
        if 'UncertaintySources' in key:
            jec_stack_names.append(key)

    logging.debug(jec_stack_names)
    jec_inputs = {name: evaluator[name] for name in jec_stack_names}
    logging.debug('jec_inputs:')
    logging.debug(jec_inputs)
    jec_stack = JECStack(jec_inputs)
    logging.debug('jec_stack')
    logging.debug(jec_stack.__dict__)

    name_map = jec_stack.blank_name_map
    name_map["JetPt"]    = "pt"
    name_map["JetPhi"]    = "phi"
    name_map["JetMass"]  = "mass"
    name_map["JetEta"]   = "eta"
    name_map["JetA"]     = "area"
    name_map['ptGenJet'] = 'pt_gen'
    name_map['ptRaw']    = 'pt_raw'
    name_map['massRaw']  = 'mass_raw'
    name_map['Rho']      = 'rho_value'
    logging.debug(name_map)

    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    uncertainties = jet_factory.uncertainties()
    if uncertainties:
        for unc in uncertainties:
            logging.debug(unc)
    else:
        logging.warning('WARNING: No uncertainties were loaded in the jet factory')

    jet_variations = jet_factory.build(nominal_jet, event.event)

    return jet_variations

# ── JSON-POG (correctionlib) based JERC ───────────────────────────────────────

# Cache parsed CorrectionSets so the JSON-POG file (≈70 MB) is loaded once
# per file path rather than once per chunk.
_cset_cache: dict = {}
_run_range_cache: dict = {}

def _get_run_range(path: str) -> tuple[float, float] | None:
    """Return (run_min, run_max) from the first DATA correction that bins on run, or None."""
    if path in _run_range_cache:
        return _run_range_cache[path]
    def _find_run_edges(node, depth=0):
        if depth > 10:
            return None
        if isinstance(node, dict):
            if node.get("nodetype") == "binning" and node.get("input") == "run":
                edges = node.get("edges", [])
                if len(edges) >= 2:
                    return (edges[0], edges[-1])
            for v in node.values():
                r = _find_run_edges(v, depth + 1)
                if r is not None:
                    return r
        elif isinstance(node, list):
            for v in node:
                r = _find_run_edges(v, depth + 1)
                if r is not None:
                    return r
        return None
    try:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path) as f:
            data = json.load(f)
        for corr in data.get("corrections", []):
            if "DATA" in corr.get("name", ""):
                r = _find_run_edges(corr.get("data", {}))
                if r is not None:
                    _run_range_cache[path] = r
                    return r
    except Exception:
        pass
    _run_range_cache[path] = None
    return None

def _get_correction_set(path: str):
    """Return a cached ``correctionlib.CorrectionSet`` for *path*."""
    if path not in _cset_cache:
        if not os.path.exists(path):
            logging.warning(f"Correction file not found: {path}. Returning None.")
            _cset_cache[path] = None
            return None
        logging.debug(f"CorrectionSet cache miss — loading {path}")
        _cset_cache[path] = correctionlib.CorrectionSet.from_file(path)
    else:
        logging.debug(f"CorrectionSet cache hit for {path}")
    return _cset_cache[path]

# Correction levels that appear in the JSON-POG key names but are NOT
# JES uncertainty sources (used to filter them out during auto-detection).
_JEC_LEVELS = frozenset({"L1FastJet", "L2Relative", "L3Absolute", "L2L3Residual", "L1RC"})

def _detect_junc_sources(cset, prefix: str, suffix: str) -> list:
    """Return all JES uncertainty source names present in *cset*.

    Iterates over ``cset.keys()`` and strips *prefix* / *suffix* from each
    matching key, then filters out known JEC correction levels so only genuine
    uncertainty sources (``Total``, ``Regrouped_*``, individual sources, …)
    are returned.
    """
    return [
        key[len(prefix):-len(suffix)]
        for key in cset.keys()
        if key.startswith(prefix) and key.endswith(suffix)
        and key[len(prefix):-len(suffix)] not in _JEC_LEVELS
    ]


def apply_jerc_corrections_jsonpog(
    event,
    corrections_metadata: dict = {},
    isMC: bool = True,
    dataset: str = None,
    run_systematics: bool = False,
    jet_type: str = "AK4PFchs",
    seeds=("JER",),
    jet_corr_factor: float = 1.0,
    collection: str = "Jet",
):
    """Apply JEC/JER corrections from a CMS JSON-POG file via correctionlib.

    Drop-in replacement for :func:`apply_jerc_corrections` that reads directly
    from the JSON-POG files shipped in
    ``/cvmfs/.../jsonpog-integration/POG/JME/…/jet_jerc.json.gz``
    instead of extracting txt files from tar archives.

    All JEC/JER campaign names, versions, run tags, and uncertainty source
    lists are read from ``corrections_metadata``, mirroring the interface
    of :func:`apply_jerc_corrections`.

    The ``corrections_metadata`` dict must contain a ``jec`` sub-dict with::

        jec:
          file:          <path to jet_jerc.json.gz>
          jet_type:      AK4PFPuppi       # optional; overrides the AK4PFchs default
          jec_campaign:  Summer19UL18
          jec_version:   V5
          jer_campaign:  Summer19UL18      # optional; JER skipped if absent
          jer_version:   JRV2              # optional
          run_tags:                        # DATA only: era letter → run tag
            A: RunA
            ...

    And optionally ``jes_unc`` (list of JES uncertainty source names).

    Args:
        event:               NanoAOD event array.
        corrections_metadata: Year-level corrections dict (e.g.
                             ``corrections_metadata['UL18']``).
        isMC:                ``True`` for simulation, ``False`` for data.
        dataset:             Dataset name; last character is used to look up
                             the run tag for DATA.
        run_systematics:     Compute JER up/down and JES up/down variations.
        jet_type:            Jet algorithm label, e.g. ``"AK4PFchs"``.
        seeds:               Seed sequence for the deterministic JER RNG.
        jet_corr_factor:     Multiplicative factor on raw pt/mass (default 1).
        collection:          NanoAOD jet collection name (default ``"Jet"``; use
                             ``"FatJet"`` for AK8 jets, etc.).

    Returns:
        Awkward array with the same structure as :func:`apply_jerc_corrections`.
    """
    logging.info(f"Applying JSON-POG JEC/JER corrections for {dataset}")

    jec_meta     = corrections_metadata.get("jec")
    jerc_file    = jec_meta.get("file", "") if jec_meta else ""
    if not jerc_file or _get_correction_set(jerc_file) is None:
        logging.warning("JEC correction file not found or not configured. Returning uncorrected jets.")
        return event[collection]

    from src.physics.objects.jetmet_tools.correctionlib_adapters import (
        CorrectionLibJEC as _JsonPogJEC,
        CorrectionLibJER as _JsonPogJER,
        CorrectionLibJERSF as _JsonPogJERSF,
        CorrectionLibJUNC as _JsonPogJUNC,
        CorrectionLibJECStack as _JsonPogJECStack,
    )

    # ── extract parameters from corrections_metadata ──────────────────────────
    jerc_file    = jec_meta["file"]
    jec_campaign = jec_meta["jec_campaign"]
    jec_version  = jec_meta["jec_version"]
    jer_campaign = jec_meta.get("jer_campaign")
    jer_version  = jec_meta.get("jer_version")
    # JES uncertainty sources exist only in the MC payload; skip them for data.
    junc_sources = corrections_metadata.get("jes_unc") if (run_systematics and isMC) else None

    # Resolve run_tag for DATA: match the dataset suffix against run_tags keys
    # (longest match first to handle multi-char eras like C01, D1, etc.)
    run_tag = None
    if not isMC and dataset:
        run_tags = jec_meta.get("run_tags", {})
        for key in sorted(run_tags, key=len, reverse=True):
            if dataset.endswith(key):
                run_tag = run_tags[key]
                break
        if run_tag is None and run_tags:
            logging.warning(f"No run_tag matched for dataset {dataset!r} in {list(run_tags.keys())}")

    # Auto-detect jet_type from metadata or campaign if using default AK4PFchs for Run 3.
    #
    # Run 3 JERC payloads are Puppi-only -- they carry no AK4PFchs keys at all --
    # so any Run 3 campaign missing from this list raises
    # KeyError('<campaign>_<version>_MC_L1L2L3Res_AK4PFchs') the first time a
    # chunk is corrected. "Summer24"/"2024" were absent, which broke every 2024
    # job (jec_campaign is "Summer24Prompt24", matching none of the old keys).
    # Checked safe: no Run 2 campaign string (Summer19UL16APV/UL16/UL17/UL18)
    # contains any of these substrings.
    if jet_type == "AK4PFchs":
        if "jet_type" in jec_meta:
            jet_type = jec_meta["jet_type"]
        elif any(k in jec_campaign for k in ["Summer22", "Summer23", "Summer24",
                                             "2022", "2023", "2024", "Run3", "RunIII"]):
            jet_type = "AK4PFPuppi"

    cset       = _get_correction_set(jerc_file)
    era        = "MC" if isMC else "DATA"
    run_tag_prefix = f"{run_tag}_" if run_tag else ""
    jec_tag    = f"{run_tag_prefix}{jec_version}_{era}"
    key_suffix = f"_{jet_type}"

    # ── prepare raw quantities (identical to apply_jerc_corrections) ──────────
    jets = event[collection]
    event[collection, "pt_raw"]   = (1 - jets.rawFactor) * jets.pt   * jet_corr_factor
    event[collection, "mass_raw"] = (1 - jets.rawFactor) * jets.mass * jet_corr_factor
    nominal_jet = event[collection]
    if isMC:
        nominal_jet["pt_gen"] = ak.values_astype(
            ak.fill_none(nominal_jet.matched_gen.pt, 0), np.float32
        )
    nominal_jet["rho_value"] = ak.broadcast_arrays(
        event.Rho.fixedGridRhoFastjetAll if "Rho" in event.fields else event.fixedGridRhoFastjetAll,
        nominal_jet.pt,
    )[0]

    # ── JEC adapter ───────────────────────────────────────────────────────────
    compound_key = f"{jec_campaign}_{jec_tag}_L1L2L3Res{key_suffix}"
    jec = _JsonPogJEC(cset.compound[compound_key])

    # Broadcast run number to per-jet only when the compound correction needs it.
    # Clamp to the correction's valid run range — picoAODs near the preVFP/postVFP
    # boundary can contain runs that fall just outside the range for their assigned era.
    if "run" in jec.signature:
        run_vals = ak.values_astype(event.run, np.float32)
        run_range = _get_run_range(jerc_file)
        if run_range is not None:
            run_min, run_max = np.float32(run_range[0]), np.float32(run_range[1])
            run_vals = np.clip(ak.to_numpy(run_vals), run_min, run_max)
            run_vals = ak.Array(run_vals)
        nominal_jet["run"] = ak.broadcast_arrays(run_vals, nominal_jet.pt)[0]

    # ── JER adapters (MC only, when campaign/version are provided) ────────────
    jer   = None
    jersf = None
    if isMC and jer_campaign and jer_version:
        jer_prefix = f"{jer_campaign}_{jer_version}_MC"
        jer = _JsonPogJER(cset[f"{jer_prefix}_PtResolution{key_suffix}"])
        # JRV2+/JRV3+ payloads split the SF into ScaleFactor (nominal only) and
        # SFUncertainty; JRV1 and older carry a single ScaleFactor with a
        # "systematic" input. The adapter handles both given the unc key when present.
        jersf_unc_key = f"{jer_prefix}_SFUncertainty{key_suffix}"
        jersf = _JsonPogJERSF(
            cset[f"{jer_prefix}_ScaleFactor{key_suffix}"],
            cset[jersf_unc_key] if jersf_unc_key in set(cset.keys()) else None,
        )

    # ── JES uncertainty adapters ──────────────────────────────────────────────
    junc = None
    if run_systematics and isMC and junc_sources is not None:
        key_prefix   = f"{jec_campaign}_{jec_tag}_"
        sources      = junc_sources or _detect_junc_sources(cset, key_prefix, key_suffix)
        known_keys   = set(cset.keys())
        source_pairs = []
        for src in sources:
            key = f"{jec_campaign}_{jec_tag}_{src}{key_suffix}"
            if key in known_keys:
                source_pairs.append((src, cset[key]))
            else:
                logging.warning(f"JES source {key!r} not found in CorrectionSet, skipping")
        if source_pairs:
            junc = _JsonPogJUNC(source_pairs)

    # ── assemble mock JECStack and run FixedCorrectedJetsFactory ─────────────
    jec_stack = _JsonPogJECStack(jec=jec, jer=jer, jersf=jersf, junc=junc)

    name_map = {
        "JetPt":    "pt",
        "JetMass":  "mass",
        "JetEta":   "eta",
        "JetPhi":   "phi",
        "JetA":     "area",
        "ptGenJet": "pt_gen",
        "ptRaw":    "pt_raw",
        "massRaw":  "mass_raw",
        "Rho":      "rho_value",
        "run":      "run",
    }

    from src.physics.objects.jetmet_tools import CorrectedJetsFactory
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    return jet_factory.build(nominal_jet, event.event, seeds=seeds)


# ── pT-regression jet types ───────────────────────────────────────────────────

# NanoAOD ``Jet`` branches holding the raw-pt regression factor for each
# regressed JERC jet type shipped by JME in ``regJet_jerc.json.gz``. The JEC
# of these jet types is derived for ``pt_raw * prod(branches)``, so the same
# product must be passed as ``jet_corr_factor`` when applying it.
#
# PNet and UParT differ: PNetRegPtRawCorrNeutrino is relative to the visible (regressed) pt, so the
# full PNet regression is the product of both branches; UParTAK4RegPtRawCorrNeutrino already includes
# the visible part (relative to raw pt), and JME recommends it ALONE -- UParTAK4RegPtRawCorr is not
# multiplied in. Multiplying both (the PNet convention) inflated 2024/2025 regressed b-jets by
# UParTAK4RegPtRawCorr (5-50%): Summer24 HH signal dijet masses came out ~12% above the 2022/2023 PNet
# ones (lead/sublead mean 137.7/127.8 vs 123.4/114.5 GeV), and the jets disagreed with another
# group's ntuples (JME-style, Neutrino only) by exactly that factor.
REGRESSION_PT_FACTOR_BRANCHES = {
    "AK4PFPuppiPNetRegression":              ("PNetRegPtRawCorr",),
    "AK4PFPuppiPNetRegressionPlusNeutrino":  ("PNetRegPtRawCorr", "PNetRegPtRawCorrNeutrino"),
    "AK4PFPuppiUParTRegression":             ("UParTAK4RegPtRawCorr",),
    "AK4PFPuppiUParTRegressionPlusNeutrino": ("UParTAK4RegPtRawCorrNeutrino",),
}


def regression_pt_factor(jets, jet_type: str):
    """Return the per-jet raw-pt regression factor matching *jet_type*.

    Looks up the NanoAOD branches in :data:`REGRESSION_PT_FACTOR_BRANCHES` and
    multiplies them (e.g. ``PNetRegPtRawCorr * PNetRegPtRawCorrNeutrino``).
    """
    try:
        branches = REGRESSION_PT_FACTOR_BRANCHES[jet_type]
    except KeyError:
        raise KeyError(
            f"Unknown regression jet type {jet_type!r}; known types: "
            f"{sorted(REGRESSION_PT_FACTOR_BRANCHES)}"
        ) from None
    missing = [b for b in branches if b not in jets.fields]
    if missing:
        raise KeyError(
            f"Jet collection has no branch(es) {missing} required by regression "
            f"jet type {jet_type!r} (available: {[f for f in jets.fields if 'RegPtRaw' in f]})"
        )
    factor = jets[branches[0]]
    for b in branches[1:]:
        factor = factor * jets[b]
    return factor


def apply_jerc_corrections_regressed(
    event,
    corrections_metadata: dict,
    isMC: bool,
    dataset: str,
    run_systematics: bool = False,
    regression_mask=None,
    jet_type: str = None,
    regression_jet_type: str = None,
    collection: str = "Jet",
    seeds=("JER",),
):
    """JSON-POG JERC with a pT-regressed JEC on a subset of jets.

    Jets flagged by *regression_mask* (jagged bool, aligned with
    ``event[collection]``; typically the b-tagged jets) are corrected with the
    *regression_jet_type* payload applied on top of the matching regression
    factor (:func:`regression_pt_factor`); all other jets get the plain
    *jet_type* payload. Both are built with the same *run_systematics*, so the
    ``JER`` / ``JES_*`` variation records survive the per-jet merge.

    ``jet_type`` defaults to ``corrections_metadata['jec']['jet_type']`` and
    ``regression_jet_type`` to ``corrections_metadata['jec']['regression_jet_type']``;
    when the latter is unset (Run 2, or an era without regression payloads) or
    *regression_mask* is ``None`` this reduces to :func:`apply_jerc_corrections_jsonpog`.

    ``corrections_metadata['jec']['regression_jec_jet_type']`` (optional) names the
    payload used to correct the regressed jets when it differs from
    ``regression_jet_type``, which still selects the regression-factor branches. It
    covers eras whose JERC file has no regression payload yet (2026 prompt: the
    plain ``AK4PFPuppi`` JEC on the regressed raw pt, which on 2025 data is always
    >= the regression-JEC pt, so selections only get looser).
    """
    jec_meta = corrections_metadata["jec"]
    if jet_type is None:
        jet_type = jec_meta.get("jet_type", "AK4PFchs")
    if regression_jet_type is None:
        regression_jet_type = jec_meta.get("regression_jet_type")
    regression_jec_jet_type = jec_meta.get("regression_jec_jet_type") or regression_jet_type

    common = dict(
        corrections_metadata=corrections_metadata, isMC=isMC, dataset=dataset,
        run_systematics=run_systematics, collection=collection, seeds=seeds,
    )
    if not regression_jet_type or regression_mask is None:
        if regression_jet_type and regression_mask is None:
            logging.warning(
                f"regression_jet_type={regression_jet_type!r} configured but no "
                "regression_mask given; applying the plain {jet_type} JEC to all jets"
            )
        return apply_jerc_corrections_jsonpog(event, jet_type=jet_type, **common)

    # Regressed first, plain last: each call rewrites event[collection].pt_raw,
    # so the event ends up carrying the unscaled raw pt.
    factor = regression_pt_factor(event[collection], regression_jet_type)
    regressed = apply_jerc_corrections_jsonpog(
        event, jet_type=regression_jec_jet_type, jet_corr_factor=factor, **common
    )
    plain = apply_jerc_corrections_jsonpog(event, jet_type=jet_type, **common)
    logging.info(
        f"{dataset}: {regression_jet_type} JEC on {int(ak.sum(regression_mask))} / "
        f"{int(ak.count(regression_mask))} jets, {jet_type} JEC on the rest"
    )
    return ak.where(regression_mask, regressed, plain)


def apply_jet_veto_maps( corrections_metadata, jets, event_veto: bool = False ):
    '''
    taken from https://github.com/PocketCoffea/PocketCoffea/blob/main/pocket_coffea/lib/cut_functions.py#L65
    modified to veto jets not events
    '''

    mask_for_VetoMap = (
        ((jets.jetId & 2)==2) # Must fulfill tight jetId
        & (abs(jets.eta) < 5.19) # Must be within HCal acceptance
        & ((jets.neEmEF + jets.chEmEF) < 0.9) # Energy fraction not dominated by ECal
    )
    if 'muonSubtrFactor' in jets.fields:  ### AGE: this should be temporary for old picos. New skims should have this field
        mask_for_VetoMap = mask_for_VetoMap & (jets.muonSubtrFactor < 0.8) # May no be Muons misreconstructed as jets
    else: logging.warning("muonSubtrFactor NOT in jets fields. This is correct only for mixeddata and old picos.")

    corr = _get_correction_set(corrections_metadata['file'])[corrections_metadata['tag']]

    etaFlat, phiFlat, etaCounts = ak.flatten(jets.eta), ak.flatten(jets.phi), ak.num(jets.eta)
    phiFlat = np.clip(phiFlat, -3.14159, 3.14159) # Needed since no overflow included in phi binning
    weight = ak.unflatten(
        corr.evaluate("jetvetomap", etaFlat, phiFlat),
        counts=etaCounts,
    )
    jetMask = ak.where( weight == 0, True, False )  # if 0 is not vetoed, then True

    if event_veto == False:
        veto_mask = jetMask & mask_for_VetoMap
    else:
        veto_mask = jetMask | ~(mask_for_VetoMap)

    return veto_mask
