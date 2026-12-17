#!/usr/bin/env python3
"""Unit tests for src/tools/validate_config.py."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add src to sys.path
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import yaml

from tools.validate_config import (
    Issue,
    ValidationReport,
    audit_datasets_consistency,
    audit_filesystem_references,
    audit_flags_and_duplicates,
    audit_producer_consumer_paths,
    audit_schema_and_typos,
    audit_year_eras_consistency,
    format_report,
    format_summary_matrix,
    resolve_config_chain,
    validate_config,
)


class TestConfigLayeringAndResolution(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.root = Path(self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_direct_config_loading(self):
        cfg_file = self.root / "config.yml"
        cfg_file.write_text("analysis: HH4b\nyear: 2024\n")
        data, bases, issues = resolve_config_chain(cfg_file, repo_root=self.root)
        self.assertEqual(data["analysis"], "HH4b")
        self.assertEqual(data["year"], 2024)
        self.assertEqual(len(bases), 0)
        self.assertEqual(len(issues), 0)

    def test_base_inheritance_merging(self):
        base_file = self.root / "base.yml"
        base_file.write_text(
            "analysis: HH4b\n"
            "year_eras:\n"
            "  UL18: [A, B]\n"
            "classifier_setting:\n"
            "  epochs: 20\n"
        )
        child_file = self.root / "child.yml"
        child_file.write_text(
            "base: base.yml\n"
            "year_eras:\n"
            "  UL18: [C, D]\n"
            "classifier_setting:\n"
            "  lr: 0.001\n"
        )
        data, bases, issues = resolve_config_chain(child_file, repo_root=self.root)
        self.assertEqual(data["analysis"], "HH4b")
        self.assertEqual(data["year_eras"]["UL18"], ["C", "D"])
        self.assertEqual(data["classifier_setting"]["epochs"], 20)
        self.assertEqual(data["classifier_setting"]["lr"], 0.001)
        self.assertEqual(len(bases), 1)
        self.assertEqual(len(issues), 0)

    def test_circular_base_detection(self):
        a_file = self.root / "a.yml"
        b_file = self.root / "b.yml"
        a_file.write_text("base: b.yml\nfoo: 1\n")
        b_file.write_text("base: a.yml\nbar: 2\n")

        data, bases, issues = resolve_config_chain(a_file, repo_root=self.root)
        errs = [i for i in issues if i.severity == "ERROR"]
        self.assertTrue(any("Cyclic config inheritance detected" in e.message for e in errs))

    def test_missing_base_detection(self):
        a_file = self.root / "a.yml"
        a_file.write_text("base: nonexistent_base.yml\n")
        data, bases, issues = resolve_config_chain(a_file, repo_root=self.root)
        errs = [i for i in issues if i.severity == "ERROR"]
        self.assertTrue(any("not found" in e.message for e in errs))

    def test_single_master_base_policy(self):
        cfg_dir = self.root / "coffea4bees" / "workflows" / "config"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "ttHbb_stat_only_base.yml").write_text("label: base\n")
        (cfg_dir / "study_a.yml").write_text("base: coffea4bees/workflows/config/ttHbb_stat_only_base.yml\n")
        (cfg_dir / "study_bad.yml").write_text("base: coffea4bees/workflows/config/study_a.yml\n")

        _, _, ok_issues = resolve_config_chain(cfg_dir / "study_a.yml", repo_root=self.root)
        self.assertEqual([i for i in ok_issues if i.severity == "ERROR"], [])

        _, _, bad_issues = resolve_config_chain(cfg_dir / "study_bad.yml", repo_root=self.root)
        errs = [i for i in bad_issues if i.severity == "ERROR"]
        self.assertTrue(any(e.category == "LAYERING" and "non-base config" in e.message for e in errs))


class TestDuplicateAndDivergenceAudits(unittest.TestCase):
    def test_dataset_synchronization_detects_missing_signal_in_training(self):
        cfg = {
            "dataset": ["GluGluToHHTo4B_cHHH1", "data"],
            "classifier_inputs": {
                "datasets": ["TTTo2L2Nu"],  # Missing GluGluToHHTo4B_cHHH1
            },
        }
        issues: list[Issue] = []
        audit_datasets_consistency(cfg, issues)
        errs = [i for i in issues if i.severity == "ERROR"]
        self.assertTrue(any("GluGluToHHTo4B_cHHH1" in e.message for e in errs))

    def test_dataset_synchronization_matches_cleanly(self):
        cfg = {
            "dataset": ["GluGluToHHTo4B_cHHH1", "data"],
            "classifier_inputs": {
                "datasets": ["GluGluToHHTo4B_cHHH1", "TTTo2L2Nu"],
            },
        }
        issues: list[Issue] = []
        audit_datasets_consistency(cfg, issues)
        errs = [i for i in issues if i.severity == "ERROR"]
        self.assertEqual(len(errs), 0)

    def test_era_synchronization_divergence(self):
        cfg = {
            "year_eras": {
                "UL17": ["C", "D", "E", "F"],  # Missing B
            },
            "classifier_setting": {
                "option": [
                    {
                        "eras": {
                            "UL17": ["B", "C", "D", "E", "F"],  # Has B
                        }
                    }
                ]
            },
        }
        issues: list[Issue] = []
        audit_year_eras_consistency(cfg, issues)
        self.assertTrue(len(issues) > 0)
        self.assertTrue(any("UL17" in i.message and "B" in i.message for i in issues))

    def test_flag_conflicts_detection(self):
        cfg = {
            "fvt_closure": {"config": {"require_trigWeight": True}},
            "classifier_inputs": {"config": {"require_trigWeight": False}},
        }
        issues: list[Issue] = []
        audit_flags_and_duplicates(cfg, issues)
        warns = [i for i in issues if i.severity == "WARNING"]
        self.assertEqual(len(warns), 1)
        self.assertIn("Conflicting trigger weight flags", warns[0].message)

    def test_redundant_keys_informational(self):
        cfg = {
            "sec1": {"require_trigWeight": True},
            "sec2": {"require_trigWeight": True},
        }
        issues: list[Issue] = []
        audit_flags_and_duplicates(cfg, issues)
        infos = [i for i in issues if i.severity == "INFO"]
        self.assertEqual(len(infos), 1)
        self.assertIn("redundantly defined in 2 sections", infos[0].message)

    def test_friend_path_producer_consumer_mismatch(self):
        cfg = {
            "fvt": {
                "label": "FvT_v1",
            },
            "analysis_config": {
                "config": {
                    "friends": {
                        "FvT": "root://cmseos.fnal.gov/store/user/test/FvT_v2/friend.json",
                    }
                }
            },
        }
        issues: list[Issue] = []
        audit_producer_consumer_paths(cfg, issues)
        warns = [i for i in issues if i.severity == "WARNING"]
        self.assertEqual(len(warns), 1)
        self.assertIn("Producer Phase C label is 'FvT_v1'", warns[0].message)


class TestFullValidator(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.root = Path(self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_validate_clean_config(self):
        cfg_file = self.root / "valid.yml"
        cfg_file.write_text(yaml.dump({
            "analysis": "HH4b",
            "year_eras": {"UL18": ["C", "D"]},
            "dataset": ["GluGluToHHTo4B_cHHH1", "data"],
            "classifier_inputs": {
                "datasets": ["GluGluToHHTo4B_cHHH1", "data"],
            },
        }))
        report = validate_config(cfg_file, repo_root=self.root)
        self.assertTrue(report.is_valid(strict=False))
        self.assertEqual(len(report.errors), 0)

    def test_format_report_and_summary_matrix(self):
        rep = ValidationReport(
            config_path=Path("dummy.yml"),
            bases=[Path("dummy.yml")],
            issues=[
                Issue(severity="ERROR", category="CONSISTENCY", key="test", message="bad divergence"),
                Issue(severity="WARNING", category="SCHEMA", key="test_w", message="missing field"),
                Issue(severity="INFO", category="DUPLICATE", key="test_i", message="redundant"),
            ],
        )
        self.assertFalse(rep.is_valid())
        out = format_report(rep, color=False)
        self.assertIn("Status: FAILED", out)
        self.assertIn("bad divergence", out)

        matrix = format_summary_matrix([rep], color=False)
        self.assertIn("Total Configs: 1 | Errors: 1 | Warnings: 1", matrix)


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_upstream_roast_consistency_passing(tmp_path: Path):
    pre_fvt_id = "pre_fvt_20261029_aaaaaaa-bbbbbbb"
    nominal_id = "nominal_20261029_ccccccc-ddddddd"
    declib_id = "declib_20261003_eeeeeee-fffffff"
    cand_cfg = "analysis/metadata/candidates_selection_thresholds_corner_veto.yml"

    _write_yaml(
        tmp_path / "roasts" / pre_fvt_id / "config.yml",
        {
            "candidates_selection_cfg": cand_cfg,
            "inputs": {
                "upstream_roasts": {
                    "nominal": nominal_id,
                    "declib": declib_id,
                },
                "mixeddata_all": "{roast:declib}/handoff/synthetic_data.yml",
                "jcm_hists": "{roast:nominal}/output/computeJCM/histAll_NoJCM.coffea",
                "nominal_hists": "{roast:nominal}/output/histAll_nominal.coffea",
                "classifier_inputs": "{roast:nominal}/handoff/classifier_inputs.json",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
                "SvB_MA": "{roast:nominal}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:nominal}/classifier/SvB_MA/result.json",
            },
        },
    )

    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "bkg_syst_test.yml",
        {
            "analysis": "HH4b",
            "upstream_pre_fvt": "pre_fvt",
            "candidates_selection_cfg": cand_cfg,
            "inputs": {
                "upstream_roasts": {
                    "nominal": nominal_id,
                    "declib": declib_id,
                    "pre_fvt": pre_fvt_id,
                },
                "input_handoff_eos": "{roast:pre_fvt}/handoff",
                "mixeddata_all": "{roast:declib}/handoff/synthetic_data.yml",
                "jcm_hists": "{roast:nominal}/output/computeJCM/histAll_NoJCM.coffea",
                "nominal_hists": "{roast:nominal}/output/histAll_nominal.coffea",
                "classifier_inputs": "{roast:nominal}/handoff/classifier_inputs.json",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
                "SvB_MA": "{roast:nominal}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:nominal}/classifier/SvB_MA/result.json",
            },
        },
    )

    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert report.is_valid(strict=False), [str(e) for e in report.errors]
    assert len(report.errors) == 0


def test_upstream_roast_transitive_mismatch_errors(tmp_path: Path):
    pre_fvt_id = "pre_fvt_20261029_aaaaaaa-bbbbbbb"
    old_nominal_id = "nominal_20261012_1111111-2222222"
    new_nominal_id = "nominal_20261029_3333333-4444444"

    _write_yaml(
        tmp_path / "roasts" / pre_fvt_id / "config.yml",
        {
            "inputs": {
                "upstream_roasts": {
                    "nominal": new_nominal_id,
                    "nominal_baseline": old_nominal_id,
                },
                "jcm_hists": "{roast:nominal}/output/computeJCM/histAll_NoJCM.coffea",
                "nominal_hists": "{roast:nominal_baseline}/output/histAll_nominal.coffea",
                "SvB": "{roast:nominal_baseline}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal_baseline}/classifier/SvB/result.json",
                "SvB_MA": "{roast:nominal_baseline}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:nominal_baseline}/classifier/SvB_MA/result.json",
            },
        },
    )

    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "bkg_syst_mismatch.yml",
        {
            "analysis": "HH4b",
            "upstream_pre_fvt": "pre_fvt",
            "inputs": {
                "upstream_roasts": {
                    "nominal": new_nominal_id,
                    "pre_fvt": pre_fvt_id,
                },
                "input_handoff_eos": "{roast:pre_fvt}/handoff",
                "jcm_hists": "{roast:nominal}/output/computeJCM/histAll_NoJCM.coffea",
                "nominal_hists": "{roast:nominal}/output/histAll_nominal.coffea",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
                "SvB_MA": "{roast:nominal}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:nominal}/classifier/SvB_MA/result.json",
            },
        },
    )

    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert not report.is_valid(strict=False)
    consistency_errs = [e for e in report.errors if e.category == "CONSISTENCY"]
    assert len(consistency_errs) >= 1
    msg = consistency_errs[0].message
    assert pre_fvt_id in msg
    assert old_nominal_id in msg
    assert new_nominal_id in msg
    assert "SvB_MA" in msg
    assert "SvB_MA_model" in msg
    assert "nominal_hists" in msg


def test_intra_config_svb_model_mismatch_errors(tmp_path: Path):
    nom_a = "nominal_20261012_1111111-2222222"
    nom_b = "nominal_20261029_3333333-4444444"

    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "intra_mismatch.yml",
        {
            "analysis": "HH4b",
            "inputs": {
                "upstream_roasts": {
                    "nominal": nom_a,
                    "nominal_b": nom_b,
                },
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal_b}/classifier/SvB/result.json",
                "SvB_MA": "{roast:nominal}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:nominal_b}/classifier/SvB_MA/result.json",
            },
        },
    )

    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert not report.is_valid(strict=False)
    err_keys = {e.key for e in report.errors if e.category == "CONSISTENCY"}
    assert "inputs.SvB" in err_keys
    assert "inputs.SvB_MA" in err_keys


def test_missing_upstream_roast_config_graceful(tmp_path: Path):
    missing_id = "archived_pre_fvt_20260101_0000000-1111111"
    nominal_id = "nominal_20261029_3333333-4444444"

    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "missing_upstream.yml",
        {
            "analysis": "HH4b",
            "upstream_pre_fvt": "pre_fvt",
            "inputs": {
                "upstream_roasts": {
                    "nominal": nominal_id,
                    "pre_fvt": missing_id,
                },
                "input_handoff_eos": "{roast:pre_fvt}/handoff",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
            },
        },
    )

    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert report.is_valid(strict=False), [str(e) for e in report.errors]
    assert any(
        i.severity == "INFO" and i.category == "CONSISTENCY" and missing_id in i.message
        for i in report.infos
    )


def test_four_tag_use_tight_conflict_errors(tmp_path: Path):
    tmpl = _write_yaml(
        tmp_path / "coffea4bees" / "workflows" / "config" / "subsamples_nontight.yml",
        {"config": {"fourTag_use_tight": False}},
    )
    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "ft_conflict.yml",
        {
            "analysis": "ttHbb",
            "fourTag_use_tight": True,
            "subsample_processor_config": "coffea4bees/workflows/config/subsamples_nontight.yml",
            "analysis_config": {"config": {"fourTag_use_tight": False}},
        },
    )
    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert not report.is_valid(strict=False)
    assert any(e.key == "fourTag_use_tight" for e in report.errors)

    # Template conflict when workflow sections agree
    wf_cfg2 = _write_yaml(
        tmp_path / "workflows" / "config" / "ft_tmpl_conflict.yml",
        {
            "analysis": "ttHbb",
            "fourTag_use_tight": True,
            "subsample_processor_config": str(tmpl.relative_to(tmp_path)),
            "analysis_config": {"config": {"fourTag_use_tight": True}},
        },
    )
    report2 = validate_config(wf_cfg2, repo_root=tmp_path)
    assert not report2.is_valid(strict=False)
    assert any(e.key == "subsample_processor_config.fourTag_use_tight" for e in report2.errors)


def test_combine_metadata_years_mismatch_errors(tmp_path: Path):
    _write_yaml(
        tmp_path / "coffea4bees" / "stats_analysis" / "metadata" / "ttHbb_run3.yml",
        {"bin": ["ttHbb_2022_preEE", "ttHbb_2022_EE", "ttHbb_2023_preBPix", "ttHbb_2023_BPix", "ttHbb_2024"]},
    )
    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "combine_years_mismatch.yml",
        {
            "analysis": "ttHbb",
            "years": ["2022_preEE", "2022_EE", "2023_preBPix", "2023_BPix"],
            "year_eras": {
                "2022_preEE": ["B"],
                "2022_EE": ["E"],
                "2023_preBPix": ["C01"],
                "2023_BPix": ["D1"],
            },
            "make_combine_inputs": {
                "metadata_template": "coffea4bees/stats_analysis/metadata/ttHbb_run3.yml",
            },
        },
    )
    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert not report.is_valid(strict=False)
    assert any(
        e.key == "make_combine_inputs.metadata_template" and "2024" in e.message
        for e in report.errors
    )


def test_feature_ancillary_extra_year_warns(tmp_path: Path):
    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "anc_year_warn.yml",
        {
            "analysis": "ttHbb",
            "years": ["2022_preEE", "2022_EE"],
            "year_eras": {"2022_preEE": ["B"], "2022_EE": ["E"]},
            "classifier_setting": [
                {
                    "module": "HCR.InputBranch",
                    "option": [{"feature_ancillary": ["xW", "year_2022_preEE", "year_2024"]}],
                }
            ],
        },
    )
    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert report.is_valid(strict=False)
    assert any(
        w.key == "classifier_setting.HCR.InputBranch.feature_ancillary" and "year_2024" in w.message
        for w in report.warnings
    )


def test_svb_binning_file_mismatch_errors(tmp_path: Path):
    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "binning_mismatch.yml",
        {
            "classifiers": ["SvB_MA"],
            "inputs": {
                "upstream_roasts": {
                    "nominal": "stat_only_20261214_aaaaaaa-bbbbbbb",
                    "svbma_fix": "stat_only_svbma_fix_20261216_ccccccc-ddddddd",
                },
                "nominal_hists": "{roast:svbma_fix}/output/histAll.coffea",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
                "SvB_MA": "{roast:svbma_fix}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:svbma_fix}/classifier/SvB_MA/result.json",
            },
            "analysis_config": {
                "config": {
                    "svb_binning_file": "{roast:nominal}/handoff/svb_quantiles.json",
                }
            },
        },
    )
    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert not report.is_valid(strict=False)
    assert any(
        e.key == "inputs.upstream_roasts" and "svb_binning_file=stat_only_20261214_aaaaaaa-bbbbbbb" in e.message
        for e in report.errors
    )


def test_svb_binning_file_aligned_svbma_only_passes(tmp_path: Path):
    wf_cfg = _write_yaml(
        tmp_path / "workflows" / "config" / "binning_aligned.yml",
        {
            "classifiers": ["SvB_MA"],
            "inputs": {
                "upstream_roasts": {
                    "nominal": "stat_only_20261214_aaaaaaa-bbbbbbb",
                    "svbma_fix": "stat_only_svbma_fix_20261216_ccccccc-ddddddd",
                },
                "nominal_hists": "{roast:svbma_fix}/output/histAll.coffea",
                "SvB": "{roast:nominal}/friend/SvB/result.json",
                "SvB_model": "{roast:nominal}/classifier/SvB/result.json",
                "SvB_MA": "{roast:svbma_fix}/friend/SvB_MA/result.json",
                "SvB_MA_model": "{roast:svbma_fix}/classifier/SvB_MA/result.json",
            },
            "analysis_config": {
                "config": {
                    "svb_binning_file": "{roast:svbma_fix}/handoff/svb_quantiles.json",
                }
            },
        },
    )
    report = validate_config(wf_cfg, repo_root=tmp_path)
    assert report.is_valid(strict=False)


if __name__ == "__main__":
    unittest.main()
