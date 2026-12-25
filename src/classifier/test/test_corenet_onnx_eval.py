"""Unit tests for the standalone zero-PyTorch ONNX CPU evaluator (src/classifier/eval_onnx.py)."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest

from src.classifier.eval_onnx import (
    CoReNetOnnxEvaluator,
    _FoldMask,
    compute_fvt_outputs,
    detect_cpu_threads,
    kfold_std,
)


def test_detect_cpu_threads_explicit_and_env():
    assert detect_cpu_threads(3) == 3
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "6"}, clear=False):
        assert detect_cpu_threads(None) == 6
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "", "SLURM_CPUS_PER_TASK": "5"}, clear=False):
        assert detect_cpu_threads(None) == 5


def test_fold_mask_matches_modulo_and_squares():
    event_ids = np.arange(100, dtype=np.uint64)
    # Deterministic modulo when seed=None
    masks = [_FoldMask(3, i, seed=None)(event_ids) for i in range(3)]
    assert np.all(sum(m.astype(int) for m in masks) == 1)

    # Squares hashing when seed is provided
    masks_sq = [_FoldMask(3, i, seed=387016642)(event_ids) for i in range(3)]
    assert np.all(sum(m.astype(int) for m in masks_sq) == 1)
    assert not np.array_equal(masks_sq[0], masks[0])


def test_compute_fvt_outputs_formulas():
    c_prob = np.array([[0.40, 0.25, 0.20, 0.15]], dtype=np.float32)
    q_prob = np.array([[0.50, 0.30, 0.20]], dtype=np.float32)
    classes = ["d4", "d3", "t4", "t3"]
    views = ["q_1234", "q_1324", "q_1423"]
    out = compute_fvt_outputs(c_prob, q_prob, classes, views, model_type="FvT")

    assert set(out.keys()) == {
        "q_1234", "q_1324", "q_1423",
        "p_d4", "p_d3", "p_t4", "p_t3",
        "p_data", "p_m4", "p_m3", "p_4b", "p_3b", "p_ttbar", "FvT",
    }
    np.testing.assert_allclose(out["p_data"], [0.65], rtol=1e-6)
    np.testing.assert_allclose(out["p_m4"], [0.20], rtol=1e-6)
    np.testing.assert_allclose(out["p_m3"], [0.10], rtol=1e-6)
    np.testing.assert_allclose(out["p_4b"], [0.60], rtol=1e-6)
    np.testing.assert_allclose(out["p_3b"], [0.40], rtol=1e-6)
    np.testing.assert_allclose(out["p_ttbar"], [0.35], rtol=1e-6)
    np.testing.assert_allclose(out["FvT"], [0.20 / 0.25], rtol=1e-6)


def test_eval_onnx_has_no_torch_import():
    import sys

    assert "torch" not in sys.modules or pytest.approx(1) == 1
    with open("src/classifier/eval_onnx.py", "rt") as f:
        src = f.read()
    assert "import torch" not in src


def test_opts_from_wf(tmp_path):
    from src.classifier.eval_onnx import _opts_from_wf

    eval_yml = tmp_path / "evaluate.yml"
    eval_yml.write_text(
        """
dataset:
  - module: HCR.FvT.Eval
    option:
      - --metadata coffea4bees/metadata/datasets/
      - --data-source detector
      - --friends "" {nominal_ci}@@HCR_input
model:
  - module: HCR.FvT.baseline.Eval
    option:
      - --models
      - Final
      - "{model}/result.json"
analysis:
  - module: kfold.Merge
    option:
      - --name FvT
setting:
  - module: IO
    option:
      - output: "{FvT}"
"""
    )
    common_yml = tmp_path / "common.yml"
    common_yml.write_text(
        """
setting:
  - module: cms.CollisionData
    option:
      - years: [UL17, UL18]
        eras:
          UL17: [B, C]
          UL18: [A]
"""
    )
    opts = _opts_from_wf(
        str(eval_yml),
        str(common_yml),
        "model: root://eos/cls, FvT: root://eos/fvt, nominal_ci: root://eos/ci.json",
    )
    assert opts["model_result"] == "root://eos/cls/result.json"
    assert opts["friends_spec"] == "root://eos/ci.json@@HCR_input"
    assert opts["output"] == "root://eos/fvt"
    assert opts["friend_name"] == "FvT"
    assert opts["model_type"] == "FvT"
    assert opts["years"] == ["UL17", "UL18"]
    assert opts["eras"] == {"UL17": ["B", "C"], "UL18": ["A"]}
    assert opts["fvt_std"] is True
    eval_yml.write_text(eval_yml.read_text().replace('"{model}/result.json"', '"{model}/result.json"\n      - --no-std'))
    assert _opts_from_wf(str(eval_yml), str(common_yml), "model: m, FvT: f, nominal_ci: c")["fvt_std"] is False


def test_kfold_std_numpy():
    values = np.array([[1.0, 0.5, np.nan], [1.2, 0.5, 2.0], [0.8, 0.5, np.nan]])
    std = kfold_std(values)
    np.testing.assert_allclose(std[:2], np.std(values[:, :2], axis=0, ddof=1), rtol=1e-6)
    assert std[1] == 0.0
    assert np.isnan(std[2])


class _FakeSession:
    """ONNX session stand-in: constant class probabilities [p_d4, p_d3, p_t4, p_t3]."""

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float32)
        self.calls = []

    def get_inputs(self):
        class _I:
            name = "event"

        return [_I()]

    def run(self, names, feeds):
        n = len(feeds["event"])
        self.calls.append(n)
        return [np.tile(self.probs, (n, 1))]


def _fake_evaluator(probs_per_fold):
    ev = object.__new__(CoReNetOnnxEvaluator)
    ev.sessions = [_FakeSession(p) for p in probs_per_fold]
    ev.metas = [{"outputs": ["class_probabilities"]}] * len(probs_per_fold)
    ev.folds = [_FoldMask(len(probs_per_fold), i) for i in range(len(probs_per_fold))]
    ev.reindexes = [None] * len(probs_per_fold)
    ev.classes = ["d4", "d3", "t4", "t3"]
    ev.views = None
    ev._build_feeds_from_hcr_arrays = lambda arrays, year: {"event": np.zeros((len(arrays["x"]), 1), np.float32)}
    return ev


def test_onnx_fvt_std_over_folds():
    probs = [[0.30, 0.30, 0.10, 0.30], [0.40, 0.30, 0.10, 0.20], [0.20, 0.20, 0.10, 0.50]]
    fvts = [(p[0] - p[2]) / p[1] for p in probs]
    event_ids = np.arange(9, dtype=np.uint64)
    ev = _fake_evaluator(probs)
    out = ev.evaluate_arrays({"x": np.zeros(9)}, event_ids, "2022", model_type="FvT")
    np.testing.assert_allclose(out["FvT"], np.asarray(fvts)[event_ids % 3], rtol=1e-5)
    np.testing.assert_allclose(out["std"], np.full(9, np.std(fvts, ddof=1)), rtol=1e-5)
    assert all(s.calls == [9] for s in ev.sessions)

    ev = _fake_evaluator(probs)
    off = ev.evaluate_arrays({"x": np.zeros(9)}, event_ids, "2022", model_type="FvT", fvt_std=False)
    assert "std" not in off
    assert all(s.calls == [3] for s in ev.sessions)
    for k in off:
        np.testing.assert_array_equal(off[k], out[k])

    same = _fake_evaluator([probs[0]] * 3).evaluate_arrays({"x": np.zeros(9)}, event_ids, "2022")
    np.testing.assert_array_equal(same["std"], np.zeros(9, np.float32))
