"""Tests of the k-fold spread of classifier outputs (``std_outputs``, e.g. ``FvT.std``).

    python -m pytest src/classifier/test/test_kfold_std.py
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.classifier.config.setting.ml import KFold as KFoldCfg  # noqa: E402
from src.classifier.ml.models.HCR import HCRMultiModelEval, kfold_std  # noqa: E402
from src.classifier.ml.skimmer import KFold  # noqa: E402

K = 3


def test_kfold_std_is_sample_std():
    values = torch.tensor([[1.0, 0.5, 2.0], [1.2, 0.5, 1.0], [0.8, 0.5, 3.0]])
    np.testing.assert_allclose(kfold_std(values).numpy(), np.std(values.numpy(), axis=0, ddof=1), rtol=1e-6)


def test_kfold_std_zero_when_networks_agree():
    values = torch.full((K, 5), 0.7)
    assert torch.equal(kfold_std(values), torch.zeros(5))


def test_kfold_std_ignores_nan():
    values = torch.tensor([[1.0, float("nan")], [3.0, float("nan")], [float("nan"), 2.0]])
    std = kfold_std(values)
    assert std[0].item() == pytest.approx(np.std([1.0, 3.0], ddof=1))
    assert torch.isnan(std[1])  # a single finite value: no spread


class _FakeFoldModel:
    """Stands in for HCRModelEval: a 'network' predicting a constant FvT."""

    def __init__(self, offset: int, fvt: float):
        self._splitter = KFold(K, offset)
        self._corenet = object()  # take the _evaluate_corenet branch
        self.nn = torch.nn.Identity()
        self.fvt = fvt
        self.calls: list[int] = []

    def _evaluate_corenet(self, batch, selection):
        n = int(selection.sum())
        self.calls.append(n)
        return {"FvT": torch.full((n,), self.fvt), "p_d4": torch.full((n,), self.fvt / 10)}


def _batch(n: int):
    return {KFoldCfg.offset: torch.arange(n, dtype=torch.int64)}


def _evaluate(fvts, std_outputs):
    models = [_FakeFoldModel(i, v) for i, v in enumerate(fvts)]
    out = HCRMultiModelEval(torch.device("cpu"), models, std_outputs=std_outputs).evaluate(_batch(9))
    return out, models


def test_central_value_from_validation_fold_and_spread_over_folds():
    fvts = [1.0, 2.0, 4.0]
    out, models = _evaluate(fvts, {"FvT": "std"})
    offsets = np.arange(9) % K
    # the central value is still the validation-fold network's prediction
    np.testing.assert_allclose(out["FvT"].numpy(), np.asarray(fvts)[offsets])
    # every network ran on every event; std is their spread, the same for all events here
    assert all(m.calls == [9] for m in models)
    np.testing.assert_allclose(out["std"].numpy(), np.full(9, np.std(fvts, ddof=1)), rtol=1e-6)


def test_std_zero_when_all_folds_agree():
    out, _ = _evaluate([1.5, 1.5, 1.5], {"FvT": "std"})
    assert torch.equal(out["std"], torch.zeros(9))


def test_no_std_by_default_and_central_values_unchanged():
    fvts = [1.0, 2.0, 4.0]
    out, models = _evaluate(fvts, None)
    with_std, _ = _evaluate(fvts, {"FvT": "std"})
    assert "std" not in out
    assert all(m.calls == [3] for m in models)  # validation fold only
    for k in out:
        assert torch.equal(out[k], with_std[k])
