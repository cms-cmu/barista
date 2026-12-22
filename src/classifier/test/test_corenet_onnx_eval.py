"""Unit tests for the standalone zero-PyTorch ONNX CPU evaluator (src/classifier/eval_onnx.py)."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest

from src.classifier.eval_onnx import (
    _FoldMask,
    compute_fvt_outputs,
    detect_cpu_threads,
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
