"""Tests of the fixed-WP b-tag SF: efficiency maps, file format, event weight for one and several WPs.

    ./run_container python -m src.tests.btag_fixedwp
"""

import json
import os
import tempfile
import unittest

import awkward as ak
import numpy as np

from src.physics.objects.btag_fixedwp import (
    BtagEfficiency,
    apply_btag_sf_fixedwp,
    check_working_points,
    fixedwp_variations,
    fixedwp_wp_values,
)
from src.physics.objects.btv_tools.btag_sf import validate_efficiency_map
from src.tools.compute_btag_efficiency import compute_map, map_file_name, named_correction, write_maps

ALGO = "btagUParTAK4B"
WP_VALUES = {"L": 0.05, "M": 0.3, "T": 0.7}

# {systematic: {WP: SF}}
SF_HEAVY = {
    "central": {"L": 0.98, "M": 0.95, "T": 0.9},
    "up": {"L": 1.05, "M": 1.02, "T": 1.0},
    "down": {"L": 0.9, "M": 0.88, "T": 0.8},
    "up_correlated": {"L": 1.0, "M": 0.97, "T": 0.93},
    "down_correlated": {"L": 0.96, "M": 0.93, "T": 0.87},
    "up_uncorrelated": {"L": 1.0, "M": 0.97, "T": 0.93},
    "down_uncorrelated": {"L": 0.96, "M": 0.93, "T": 0.87},
    "up_jes": {"L": 0.99, "M": 0.97, "T": 0.94},
    "down_jes": {"L": 0.97, "M": 0.93, "T": 0.86},
    "up_statistic": {"L": 0.985, "M": 0.96, "T": 0.92},
    "down_statistic": {"L": 0.975, "M": 0.94, "T": 0.88},
}
SF_LIGHT = {
    "central": {"L": 1.1, "M": 1.2, "T": 1.3},
    "up": {"L": 1.2, "M": 1.4, "T": 1.6},
    "down": {"L": 1.0, "M": 1.0, "T": 1.0},
    "up_correlated": {"L": 1.15, "M": 1.3, "T": 1.45},
    "down_correlated": {"L": 1.05, "M": 1.1, "T": 1.15},
    "up_uncorrelated": {"L": 1.13, "M": 1.25, "T": 1.4},
    "down_uncorrelated": {"L": 1.07, "M": 1.15, "T": 1.2},
}


def _sf_correction(name, table):
    return {
        "name": name,
        "version": 1,
        "inputs": [
            {"name": "systematic", "type": "string"},
            {"name": "working_point", "type": "string"},
            {"name": "flavor", "type": "int"},
            {"name": "abseta", "type": "real"},
            {"name": "pt", "type": "real"},
        ],
        "output": {"name": "weight", "type": "real"},
        "data": {
            "nodetype": "category",
            "input": "systematic",
            "content": [
                {
                    "key": syst,
                    "value": {
                        "nodetype": "category",
                        "input": "working_point",
                        "content": [{"key": wp, "value": sf} for wp, sf in wps.items()],
                    },
                }
                for syst, wps in table.items()
            ],
        },
    }


def _write_sf_file(path, heavy=SF_HEAVY, light=SF_LIGHT, wp_values=WP_VALUES):
    cset = {
        "schema_version": 2,
        "corrections": [
            {
                "name": "UParTAK4_wp_values",
                "version": 1,
                "inputs": [{"name": "working_point", "type": "string"}],
                "output": {"name": "wp", "type": "real"},
                "data": {
                    "nodetype": "category",
                    "input": "working_point",
                    "content": [{"key": wp, "value": v} for wp, v in wp_values.items()],
                },
            },
            _sf_correction("UParTAK4_comb", heavy),
            _sf_correction("UParTAK4_light", light),
        ],
    }
    with open(path, "w") as f:
        json.dump(cset, f)
    return path


def _toy_jets(n_events=3000, seed=3):
    rng = np.random.default_rng(seed)
    counts = rng.integers(4, 9, n_events)
    n = int(counts.sum())
    flav = rng.choice([0, 4, 5], n, p=[0.5, 0.15, 0.35])
    # b jets peak at high score, light jets at low score
    score = np.where(flav == 5, rng.beta(4, 1.2, n), np.where(flav == 4, rng.beta(1.2, 2, n), rng.beta(1, 6, n)))
    jets = ak.zip(
        {
            "pt": rng.uniform(25, 400, n).astype(np.float32),
            "eta": rng.uniform(-2.4, 2.4, n).astype(np.float32),
            "hadronFlavour": flav.astype(np.uint8),
            ALGO: score.astype(np.float32),
        }
    )
    return ak.unflatten(jets, counts)


def _columns(jets):
    return {
        "pt": ak.to_numpy(ak.flatten(jets.pt)),
        "eta": ak.to_numpy(ak.flatten(jets.eta)),
        "hadronFlavour": ak.to_numpy(ak.flatten(jets.hadronFlavour)),
        "btagScore": ak.to_numpy(ak.flatten(jets[ALGO])),
    }


def _expected_weight(jets, efficiency_map, working_points, sf_heavy, sf_light):
    """Direct implementation of the BTV formula, jet by jet."""
    wps = sorted(working_points, key=WP_VALUES.get)
    out = []
    for event in ak.to_list(jets):
        p_mc, p_data = 1.0, 1.0
        for jet in event:
            sf = sf_heavy if jet["hadronFlavour"] > 3 else sf_light
            eff = [1.0] + [
                efficiency_map.evaluate(wp, int(jet["hadronFlavour"]), abs(jet["eta"]), jet["pt"]) for wp in wps
            ] + [0.0]
            eff_data = [1.0] + [sf[wp] * e for wp, e in zip(wps, eff[1:-1])] + [0.0]
            # index of the tightest WP passed (0: fails all)
            k = sum(jet[ALGO] > WP_VALUES[wp] for wp in wps)
            p_mc *= eff[k] - eff[k + 1]
            p_data *= eff_data[k] - eff_data[k + 1]
        out.append(p_data / p_mc if p_mc != 0 and np.isfinite(p_data / p_mc) else 1.0)
    return np.array(out)


class TestBtagFixedWP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sf_file = _write_sf_file(os.path.join(cls.tmp.name, "btagging.json"))
        cls.jets = _toy_jets()
        text, cls.efficiency_map, cls.report = compute_map(_columns(cls.jets), ALGO, WP_VALUES, "toy", min_jets=1)
        # second sample: the first third of the events only (different efficiencies)
        cls.n_other = len(cls.jets) // 3
        text_other, cls.efficiency_map_other, _ = compute_map(_columns(cls.jets[: cls.n_other]), ALGO, WP_VALUES, "toy_other", min_jets=1)
        cls.map_file = os.path.join(cls.tmp.name, map_file_name("2024"))
        write_maps([named_correction(text, "toy", ALGO), named_correction(text_other, "toy_other", ALGO)], cls.map_file, "2024")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_wp_values_ordered(self):
        self.assertEqual(list(fixedwp_wp_values(self.sf_file, ALGO)), ["L", "M", "T"])

    def test_efficiency_map(self):
        validate_efficiency_map(self.efficiency_map)
        jets = self.jets
        flat = ak.flatten(jets)
        sel = (flat.hadronFlavour == 5) & (abs(flat.eta) < 1.305) & (flat.pt >= 50) & (flat.pt < 70)
        expected = np.mean(ak.to_numpy(flat[ALGO][sel]) > WP_VALUES["M"])
        self.assertAlmostEqual(self.efficiency_map.evaluate("M", 5, 0.5, 60.0), expected, places=6)
        self.assertEqual(self.report["nJet"]["b"], int(np.sum(ak.to_numpy(flat.hadronFlavour) == 5)))
        # nested cuts: efficiency decreases from L to T
        effs = [self.efficiency_map.evaluate(wp, 5, 0.5, 60.0) for wp in ("L", "M", "T")]
        self.assertTrue(effs[0] > effs[1] > effs[2])

    def test_efficiency_file(self):
        template = os.path.join(self.tmp.name, "btagEff_{year}.json")
        eff = BtagEfficiency(template, {"toy_stitched": "toy", "toy_split": {"a": "toy", "b": "toy_other"}})
        for sample in ("toy", "toy_stitched"):
            corr = eff.get("2024", sample, ALGO)
            self.assertEqual(corr.evaluate("T", 5, 0.5, 60.0), self.efficiency_map.evaluate("T", 5, 0.5, 60.0))
        other = eff.get("2024", "toy_other")
        self.assertEqual(other.evaluate("T", 5, 0.5, 60.0), self.efficiency_map_other.evaluate("T", 5, 0.5, 60.0))
        split = eff.get("2024", "toy_split", ALGO)
        self.assertEqual(list(split), ["a", "b"])
        self.assertEqual(split["b"].evaluate("M", 0, 0.5, 60.0), self.efficiency_map_other.evaluate("M", 0, 0.5, 60.0))
        with self.assertRaises(KeyError):
            eff.get("2024", "missing", ALGO)
        with self.assertRaises(KeyError):
            BtagEfficiency(template, {"toy_split": {"a": "toy", "b": "missing"}}).get("2024", "toy_split")
        # maps derived for another discriminator are refused
        with self.assertRaises(ValueError):
            eff.get("2024", "toy", "btagPNetB")
        by_year = BtagEfficiency({"2025": template.replace("{year}", "2024")})
        by_year.get("2025", "toy", ALGO)
        with self.assertRaises(KeyError):
            by_year.get("2024", "toy", ALGO)
        with self.assertRaises(ValueError):
            BtagEfficiency(None)
        with self.assertRaises(ValueError):
            write_maps([named_correction(self._text(), "toy", ALGO)] * 2, os.path.join(self.tmp.name, "dup.json"), "2024")

    def _text(self):
        return compute_map(_columns(self.jets), ALGO, WP_VALUES, "toy", min_jets=1)[0]

    def test_split_sample(self):
        """Events of a sample using different maps: same result as each subset with its own map."""
        n = len(self.jets)
        first = np.arange(n) < self.n_other
        maps = [(self.efficiency_map_other, first), (self.efficiency_map, ~first)]
        weights, names = apply_btag_sf_fixedwp(self.jets, ALGO, self.sf_file, maps, ["M", "T"], run_systematics=True)
        for name, heavy, light in (("btagSF_central", "central", "central"), ("btagSF_up_hf_jes", "up_jes", "central")):
            expected = np.concatenate([
                _expected_weight(self.jets[first], self.efficiency_map_other, ["M", "T"], SF_HEAVY[heavy], SF_LIGHT[light]),
                _expected_weight(self.jets[~first], self.efficiency_map, ["M", "T"], SF_HEAVY[heavy], SF_LIGHT[light]),
            ])
            np.testing.assert_allclose(ak.to_numpy(weights[name]), expected, rtol=1e-9)
        # differs from using one map for all the events
        single = ak.to_numpy(self._weights(["M", "T"])[0]["btagSF_central"])
        self.assertFalse(np.allclose(ak.to_numpy(weights["btagSF_central"])[first], single[first]))
        # an empty category is allowed, masks that are not a partition are not
        empty = np.zeros(n, dtype=bool)
        w, _ = apply_btag_sf_fixedwp(self.jets, ALGO, self.sf_file, [(self.efficiency_map, ~empty), (self.efficiency_map_other, empty)], ["M"])
        np.testing.assert_allclose(ak.to_numpy(w["btagSF_central"]), ak.to_numpy(self._weights(["M"])[0]["btagSF_central"]))
        with self.assertRaises(ValueError):
            apply_btag_sf_fixedwp(self.jets, ALGO, self.sf_file, [(self.efficiency_map, first), (self.efficiency_map_other, first)], ["M"])

    def _weights(self, working_points, **kwargs):
        return apply_btag_sf_fixedwp(self.jets, ALGO, self.sf_file, self.efficiency_map, working_points, **kwargs)

    def test_single_wp(self):
        weights, names = self._weights(["M"])
        self.assertEqual(names, [])
        self.assertEqual(list(weights), ["btagSF_central"])
        expected = _expected_weight(self.jets, self.efficiency_map, ["M"], SF_HEAVY["central"], SF_LIGHT["central"])
        np.testing.assert_allclose(ak.to_numpy(weights["btagSF_central"]), expected, rtol=1e-9)
        self.assertFalse(np.allclose(expected, 1.0))

    def test_single_wp_as_string(self):
        np.testing.assert_allclose(
            ak.to_numpy(self._weights("M")[0]["btagSF_central"]), ak.to_numpy(self._weights(["M"])[0]["btagSF_central"])
        )

    def test_multi_wp(self):
        for wps in (["M", "T"], ["T", "M"], ["L", "M", "T"]):
            weights, _ = self._weights(wps)
            expected = _expected_weight(self.jets, self.efficiency_map, wps, SF_HEAVY["central"], SF_LIGHT["central"])
            np.testing.assert_allclose(ak.to_numpy(weights["btagSF_central"]), expected, rtol=1e-9)

    def test_unit_sf_gives_unit_weight(self):
        ones = {syst: {wp: 1.0 for wp in WP_VALUES} for syst in ("central",)}
        sf_file = _write_sf_file(os.path.join(self.tmp.name, "ones.json"), heavy=ones, light=ones)
        weights, _ = apply_btag_sf_fixedwp(self.jets, ALGO, sf_file, self.efficiency_map, ["M", "T"])
        np.testing.assert_allclose(ak.to_numpy(weights["btagSF_central"]), 1.0, rtol=1e-12)

    def test_normalization(self):
        """With the efficiencies of the same jets, the SF does not change the inclusive yield."""
        for wps in (["M"], ["M", "T"]):
            w = ak.to_numpy(self._weights(wps)[0]["btagSF_central"])
            self.assertLess(abs(np.mean(w) - 1), 5 * np.std(w) / np.sqrt(len(w)))

    def test_variations(self):
        variations = fixedwp_variations(self.sf_file, ALGO)
        self.assertEqual(
            variations,
            {
                "hf_jes": ("heavy", "jes"),
                "hf_statistic": ("heavy", "statistic"),
                "lf_correlated": ("light", "correlated"),
                "lf_uncorrelated": ("light", "uncorrelated"),
            },
        )
        weights, names = self._weights(["M", "T"], run_systematics=True)
        self.assertEqual(names, list(variations))
        self.assertEqual(len(weights), 1 + 2 * len(names))
        expected = _expected_weight(self.jets, self.efficiency_map, ["M", "T"], SF_HEAVY["up_jes"], SF_LIGHT["central"])
        np.testing.assert_allclose(ak.to_numpy(weights["btagSF_up_hf_jes"]), expected, rtol=1e-9)
        expected = _expected_weight(self.jets, self.efficiency_map, ["M", "T"], SF_HEAVY["central"], SF_LIGHT["down_correlated"])
        np.testing.assert_allclose(ak.to_numpy(weights["btagSF_down_lf_correlated"]), expected, rtol=1e-9)

    def test_restricted_variations(self):
        weights, names = self._weights(["M"], run_systematics=True, uncertainties={"heavy": ["jes"], "light": []})
        self.assertEqual(names, ["hf_jes"])
        with self.assertRaises(KeyError):
            self._weights(["M"], run_systematics=True, uncertainties={"heavy": ["missing"]})

    def test_working_point_checks(self):
        self.assertEqual(check_working_points(self.sf_file, ALGO, ["T", "M"], {"M": 0.3, "T": 0.7}), ["M", "T"])
        # an analysis WP that is not requested may differ from the official one
        check_working_points(self.sf_file, ALGO, ["M"], {"L": 0.1, "M": 0.3})
        with self.assertRaises(ValueError):
            check_working_points(self.sf_file, ALGO, ["L", "M"], {"L": 0.1, "M": 0.3})
        with self.assertRaises(KeyError):
            check_working_points(self.sf_file, ALGO, ["XT"])
        with self.assertRaises(ValueError):
            check_working_points(self.sf_file, ALGO, [])
        with self.assertRaises(ValueError):
            check_working_points(self.sf_file, ALGO, ["M", "M"])

    def test_empty_events(self):
        jets = ak.concatenate([self.jets[:3], self.jets[:1][:, :0]])
        weights, _ = apply_btag_sf_fixedwp(jets, ALGO, self.sf_file, self.efficiency_map, ["M", "T"])
        self.assertEqual(float(weights["btagSF_central"][-1]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
