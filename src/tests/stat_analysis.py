import os
import sys
import unittest
from types import SimpleNamespace

# Add current directory and submit wrapper directory to sys.path
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "software/snakemake/scripts"))

# Mock snakemake modules to avoid dependency errors in non-snakemake environments
from unittest.mock import MagicMock
sys.modules['snakemake'] = MagicMock()
sys.modules['snakemake.utils'] = MagicMock()

from src.stat_analysis.helpers import (
    make_poi_maps,
    get_default_othersignals,
    get_grid_split_points,
    get_likelihood_scan_chunks,
    get_likelihood_scan_freeze_groups,
)
import submit_wrapper


class TestStatAnalysisHelpers(unittest.TestCase):

    def test_make_poi_maps_string(self):
        signals = "sigA sigB"
        res = make_poi_maps(signals, "1,-10,10")
        self.assertEqual(res, "--PO 'map=.*/sigA:rsigA[1,-10,10]' --PO 'map=.*/sigB:rsigB[1,-10,10]'")

    def test_make_poi_maps_dict(self):
        signals = {"sigA": "1,-5,5", "sigB": "1,-10,10"}
        res = make_poi_maps(signals)
        self.assertEqual(res, "--PO 'map=.*/sigA:rsigA[1,-5,5]' --PO 'map=.*/sigB:rsigB[1,-10,10]'")

    def test_make_poi_maps_list(self):
        signals = ["sigA", "sigB"]
        res = make_poi_maps(signals, ["1,-5,5", "1,-10,10"])
        self.assertEqual(res, "--PO 'map=.*/sigA:rsigA[1,-5,5]' --PO 'map=.*/sigB:rsigB[1,-10,10]'")

    def test_get_default_othersignals(self):
        config = {
            "channels": {
                "HH4b": {
                    "signallabel": "ggHH",
                    "othersignal": "sigA sigB"
                }
            }
        }
        # 1. By wildcards.path containing channel
        wildcards_path = SimpleNamespace(path="output/v4/HH4b/workspace/datacard")
        self.assertEqual(get_default_othersignals(wildcards_path, config), ["sigA", "sigB"])

        # 2. By wildcards.signallabel
        wildcards_label = SimpleNamespace(signallabel="ggHH")
        self.assertEqual(get_default_othersignals(wildcards_label, config), ["sigA", "sigB"])

    def test_get_grid_split_points(self):
        config = {
            "likelihood_scan_points": "50",
            "likelihood_scan_split_size": "10"
        }
        wildcards = SimpleNamespace(split_index="0")
        self.assertEqual(get_grid_split_points(wildcards, config), (0, 9))

        wildcards = SimpleNamespace(split_index="4")
        self.assertEqual(get_grid_split_points(wildcards, config), (40, 49))

    def test_get_likelihood_scan_chunks(self):
        wildcards = SimpleNamespace(path="output/scan", signallabel="ggHH")

        # Default when datacard does not exist yet at DAG-build time (groups == {}):
        # schedules decomposed fit types for non-stat-only channels.
        config = {
            "likelihood_scan_points": "25",
            "likelihood_scan_split_size": "10"
        }
        chunks = get_likelihood_scan_chunks(wildcards, config)
        expected_decomposed = []
        for fit_type in ["obs", "obs_bkg", "obs_sig", "obs_stat", "exp", "exp_bkg", "exp_sig", "exp_stat"]:
            expected_decomposed.append(f"output/scan/likelihood_scan/datacard_likelihood_scan_snapshot_{fit_type}__ggHH.root")
            for i in range(3):
                expected_decomposed.append(f"output/scan/likelihood_scan/datacard_likelihood_scan_chunk_{fit_type}_{i}__ggHH.root")
        self.assertEqual(chunks, expected_decomposed)

        # Test blinded mode
        config_blinded = {
            "likelihood_scan_points": "25",
            "likelihood_scan_split_size": "10",
            "combine_flags": "--blind"
        }
        chunks_blinded = get_likelihood_scan_chunks(wildcards, config_blinded)
        expected_blinded = []
        for fit_type in ["exp", "exp_bkg", "exp_sig", "exp_stat"]:
            expected_blinded.append(f"output/scan/likelihood_scan/datacard_likelihood_scan_snapshot_{fit_type}__ggHH.root")
            for i in range(3):
                expected_blinded.append(f"output/scan/likelihood_scan/datacard_likelihood_scan_chunk_{fit_type}_{i}__ggHH.root")
        self.assertEqual(chunks_blinded, expected_blinded)

        # Test opt-out via decompose_likelihood_scan: False
        config_no_decomp = {
            "likelihood_scan_points": "25",
            "likelihood_scan_split_size": "10",
            "decompose_likelihood_scan": False,
        }
        chunks_no_decomp = get_likelihood_scan_chunks(wildcards, config_no_decomp)
        self.assertEqual(chunks_no_decomp, [
            "output/scan/likelihood_scan/datacard_likelihood_scan_snapshot_obs__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_obs_0__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_obs_1__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_obs_2__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_snapshot_exp__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_exp_0__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_exp_1__ggHH.root",
            "output/scan/likelihood_scan/datacard_likelihood_scan_chunk_exp_2__ggHH.root",
        ])

    def test_get_likelihood_scan_freeze_groups_no_fallback(self):
        from unittest.mock import patch

        with patch("src.stat_analysis.helpers.get_channel_groups", return_value={"background": ["bkg_var"]}):
            wc_bkg = SimpleNamespace(path="output/scan", signallabel="ttHbb", fit_type="exp_bkg")
            wc_sig = SimpleNamespace(path="output/scan", signallabel="ttHbb", fit_type="exp_sig")
            self.assertEqual(get_likelihood_scan_freeze_groups(wc_bkg), "")
            self.assertEqual(get_likelihood_scan_freeze_groups(wc_sig), "background")

        with patch("src.stat_analysis.helpers.get_channel_groups", return_value={"signal": ["btag"]}):
            wc_bkg = SimpleNamespace(path="output/scan", signallabel="ttHbb", fit_type="exp_bkg")
            wc_sig = SimpleNamespace(path="output/scan", signallabel="ttHbb", fit_type="exp_sig")
            self.assertEqual(get_likelihood_scan_freeze_groups(wc_bkg), "signal")
            self.assertEqual(get_likelihood_scan_freeze_groups(wc_sig), "")


class TestSubmitWrapper(unittest.TestCase):

    def test_get_output_base_dir(self):
        job_props = {"log": ["output/v4_systematics_test/HH4b/logs/workspace.log"]}
        self.assertEqual(submit_wrapper.get_output_base_dir(job_props), "output/v4_systematics_test/HH4b")

        job_props_out = {"output": ["output/v4/HH4b/workspace/datacard.root"]}
        self.assertEqual(submit_wrapper.get_output_base_dir(job_props_out), "output/v4/HH4b")

    def test_format_template(self):
        template = "run --input {input} --output {output} --sig {params.signallabel} ${{VAR:-0}} awk '{{print $1}}'"
        job_props = {
            "rule": "test_rule",
            "input": ["in.root"],
            "output": ["out.root"],
            "params": {"signallabel": "ggHH"},
            "wildcards": {},
            "log": ["log.txt"],
            "threads": 1
        }
        res = submit_wrapper.format_template(template, job_props)
        self.assertEqual(res, "run --input in.root --output out.root --sig ggHH ${VAR:-0} awk '{print $1}'")

    def test_extract_rule_shell_from_combine_smk(self):
        for rule_name in submit_wrapper.CONDOR_ELIGIBLE_RULES:
            shell = submit_wrapper.extract_rule_shell(rule_name)
            self.assertIsNotNone(shell, f"Missing shell block for {rule_name}")
            self.assertTrue(len(shell) > 0)

        impacts_shell = submit_wrapper.extract_rule_shell("impacts_do_fits")
        self.assertIn("{params.asimov_opt}", impacts_shell)
        self.assertIn("{output.fits_dir}", impacts_shell)

        gof_shell = submit_wrapper.extract_rule_shell("gof_toys_chunk")
        self.assertIn("stat_only", gof_shell)

    def test_get_condor_rules(self):
        rules = submit_wrapper.get_condor_rules({"combine_condor_rules": "limits,significance"})
        self.assertIn("impacts_do_fits", rules)
        self.assertIn("limits", rules)
        self.assertIn("significance", rules)
        self.assertNotIn("workspace", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertNotIn("gof", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertNotIn("gof_data", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertNotIn("impacts_initial_fit", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertNotIn("likelihood_scan", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertIn("likelihood_scan_snapshot", submit_wrapper.CONDOR_ELIGIBLE_RULES)
        self.assertIn("likelihood_scan_chunk", submit_wrapper.CONDOR_ELIGIBLE_RULES)


if __name__ == "__main__":
    unittest.main()
