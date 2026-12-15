"""Tests of the automatic evaluation splits (src/classifier/workflow/eval_splits.py).

    python -m pytest src/classifier/test/test_eval_splits.py
"""
from src.classifier.workflow.eval_splits import _eval_has_mc, default_eval_splits

FVT_EVAL = {"dataset": [{"module": "HCR.FvT.Eval", "option": ["--metadata x", "--data-source detector"]}]}
SVB_EVAL = {"dataset": [{"module": "HCR.SvB.Eval", "option": ["--metadata x"]}]}
BKG_EVAL = {"dataset": [{"module": "HCR.FvT.EvalBackground", "option": ["--mc-processes ttbar"]}]}
YEAR_ERAS = {"2022_preEE": ["B", "C", "D"], "2023_preBPix": ["C01", "C02", "C11", "C12", "C3", "C4"]}


def test_data_only_evaluation_has_no_mc():
    assert _eval_has_mc({"eval_workflow": FVT_EVAL}) is False


def test_evaluation_with_mc():
    assert _eval_has_mc({"eval_workflow": SVB_EVAL}) is True
    assert _eval_has_mc({"eval_workflow": BKG_EVAL}) is True


def test_other_blocks_do_not_leak_into_the_workflow_being_run():
    # Phase C of a full analysis config: the FvT workflow at the top level, the SvB blocks beside it
    config = {"eval_workflow": FVT_EVAL, "svb": {"eval_workflow": SVB_EVAL}, "svb_ma": {"eval_workflow": SVB_EVAL}}
    assert _eval_has_mc(config) is False
    splits = default_eval_splits(dict(config, year_eras=YEAR_ERAS))
    assert "MC" not in splits
    assert all("--mc-processes" not in ov for ov in splits.values())


def test_nested_blocks_are_used_when_there_is_no_top_level_workflow():
    # Phase D with several models: only per-model blocks
    assert _eval_has_mc({"svb": {"eval_workflow": SVB_EVAL}, "svb_ma": {"eval_workflow": SVB_EVAL}}) is True
    assert _eval_has_mc({"fvt": {"eval_workflow": FVT_EVAL}}) is False


def test_workflow_file_is_the_last_resort(tmp_path):
    import yaml

    path = tmp_path / "evaluate.yml"
    path.write_text(yaml.safe_dump(SVB_EVAL))
    assert _eval_has_mc({}, eval_wf_path=str(path)) is True
    assert _eval_has_mc({"eval_workflow": FVT_EVAL}, eval_wf_path=str(path)) is False


def test_splits_with_mc_keep_the_mc_split():
    splits = default_eval_splits({"eval_workflow": SVB_EVAL, "year_eras": YEAR_ERAS})
    assert splits["MC"] == {"--data-source": ""}
    assert splits["y2022_preEE"]["--mc-processes"] == ""
    assert sorted(k for k in splits if k.startswith("y2023")) == [
        "y2023_preBPix_C01_C02", "y2023_preBPix_C11_C12", "y2023_preBPix_C3_C4"]


def test_explicit_settings_win():
    assert default_eval_splits({"eval_splits": False, "year_eras": YEAR_ERAS, "eval_workflow": SVB_EVAL}) == {}
    explicit = {"a": {"--data-eras": ["2022_preEE:B"]}}
    assert default_eval_splits({"eval_splits": explicit, "year_eras": YEAR_ERAS}) == explicit
    assert default_eval_splits({"test": True, "year_eras": YEAR_ERAS, "eval_workflow": SVB_EVAL}) == {}
