"""Unit tests for CoReNet LAYERNORM-FAST opt-in mode (HCRArch.layer_norm)."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import yaml

try:
    import torch
    import corenet  # noqa: F401
    _HAS_CORENET = True
except ImportError:
    _HAS_CORENET = False


def _load_hh4b_spec():
    spec_path = Path("coffea4bees/classifier/config/corenet/HH4b.yml")
    with open(spec_path) as f:
        return yaml.safe_load(f)


@unittest.skipUnless(_HAS_CORENET, "Requires torch and corenet (run inside ./run_container classifier)")
class TestCoreNetLayerNorm(unittest.TestCase):
    def _build_model(self, layer_norm: bool):
        import src.classifier.ml.models.HCR as h

        spec_raw = _load_hh4b_spec()
        arch = h.HCRArch(
            network=spec_raw,
            architecture={
                "n_features": 8,
                "attention": True,
                "use_attention_gate": False,
                "use_kv_proj": False,
            },
            layer_norm=layer_norm,
        )
        anc = [
            "xW",
            "nSelJets",
            "xbW",
            "year_UL16_preVFP",
            "year_UL16_postVFP",
            "year_UL17",
            "year_UL18",
        ]
        parsed, resolved = h.resolve_corenet_spec(arch, ["d4", "d3", "t4", "t3"], anc)
        arch.resolved = resolved
        model = h.HCRModel(torch.device("cpu"), arch, h.HCRBenchmarks(), corenet_spec=parsed)
        return model, arch

    def _random_inputs(self, n: int = 4, seed: int = 42):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        b = torch.randn((n, 5, 4), generator=gen)
        b[:, 4, :] = 1.0
        o = torch.randn((n, 5, 8), generator=gen)
        o[:, 4, :] = 1.0
        o[:, 4, 5:] = -1.0
        e = torch.randn((n, 7), generator=gen)
        return {"b": b, "other": o, "event": e}

    def test_default_unchanged(self):
        from corenet.models.blocks import ChannelLayerNorm, GhostBatchNorm1d

        model, arch = self._build_model(layer_norm=False)
        self.assertFalse(arch.layer_norm)
        self.assertFalse(model._corenet.spec.training.layer_norm)
        model._set_ghost_batches(64)
        gbns = [m for m in model._nn.modules() if isinstance(m, GhostBatchNorm1d)]
        self.assertTrue(any(m._n_ghost == 64 for m in gbns))
        self.assertTrue(all(type(m) is GhostBatchNorm1d for m in gbns))
        self.assertFalse(any(isinstance(m, ChannelLayerNorm) for m in model._nn.modules()))

    def test_layer_norm_structure_and_batch_independence(self):
        from corenet.models.blocks import ChannelLayerNorm, GhostBatchNorm1d

        model, _ = self._build_model(layer_norm=True)
        self.assertTrue(model._corenet.spec.training.layer_norm)
        model._nn.train()
        inp = self._random_inputs(n=4)
        model._nn.updateMeanStd(inp)
        model._nn.initMeanStd()
        model._set_ghost_batches(64)

        input_ids = {id(m) for m in model._nn._input_embedders()}
        n_input, n_ln, n_skip = 0, 0, 0
        for m in model._nn.modules():
            if not isinstance(m, GhostBatchNorm1d):
                continue
            self.assertEqual(m._n_ghost, 0)
            self.assertEqual(int(m.nGhostBatches.item()), 0)
            self.assertTrue(m._frozen_ghost)
            if id(m) in input_ids:
                self.assertIs(type(m), GhostBatchNorm1d)
                n_input += 1
            elif m.features <= 2:
                self.assertIs(type(m), GhostBatchNorm1d)
                n_skip += 1
                self.assertTrue(torch.allclose(m.m, torch.zeros_like(m.m)))
                self.assertTrue(torch.allclose(m.s, torch.ones_like(m.s)))
            else:
                self.assertIs(type(m), ChannelLayerNorm)
                n_ln += 1

        self.assertEqual(n_input, 6)
        self.assertEqual(n_ln, 21)
        self.assertEqual(n_skip, 2)

        # Batch independence in train() mode: perturbing event 1 must not affect event 0
        inp1 = {k: v[:2].clone() for k, v in inp.items()}
        inp2 = {k: v[:2].clone() for k, v in inp.items()}
        for k in inp2:
            inp2[k][1] *= 10.0
        with torch.no_grad():
            out1 = model._nn(inp1)["logits"][0]
            out2 = model._nn(inp2)["logits"][0]
        diff = float((out1 - out2).abs().max())
        self.assertLess(diff, 1e-5, f"Batch-independence violated: max diff = {diff:.3e}")

    def test_skim_sb_only(self):
        import src.classifier.ml.models.HCR as h
        from src.classifier.config.setting.HCR import Input, MassRegion
        from src.classifier.config.setting.ml import SplitterKeys

        class _DummySplitter:
            def step(self, batch):
                n = len(batch[Input.ancillary])
                return {SplitterKeys.training: torch.ones(n, dtype=torch.bool)}

        model_sb, _ = self._build_model(layer_norm=True)
        model_ref, _ = self._build_model(layer_norm=True)
        model_ref._nn.load_state_dict(copy.deepcopy(model_sb._nn.state_dict()))

        inp = self._random_inputs(n=4)
        # Make SR rows (indices 2, 3) wildly different from SB rows (indices 0, 1)
        inp["b"][2:] += 100.0
        inp["other"][2:] += 100.0
        inp["event"][2:] += 100.0

        batch = {
            Input.CanJet: inp["b"][:, :4, :].reshape(4, -1),
            Input.NotCanJet: inp["other"].reshape(4, -1),
            Input.ancillary: inp["event"],
            Input.region: torch.tensor(
                [MassRegion.SB, MassRegion.SB, MassRegion.SR, MassRegion.SR], dtype=torch.int8
            ),
        }
        skim = h._HCRSkim(model_sb._nn, torch.device("cpu"), _DummySplitter(), corenet=model_sb._corenet, sb_only=True)
        skim.train(batch)
        model_sb._nn.initMeanStd()

        # Reference: only SB rows (indices 0, 1)
        sb_only_inp = {k: v[:2] for k, v in inp.items()}
        model_ref._nn.updateMeanStd(sb_only_inp)
        model_ref._nn.initMeanStd()

        for m1, m2 in zip(model_sb._nn._input_embedders(), model_ref._nn._input_embedders()):
            self.assertTrue(torch.allclose(m1.m, m2.m, atol=1e-6))
            self.assertTrue(torch.allclose(m1.s, m2.s, atol=1e-6))

    def test_checkpoint_roundtrip_and_onnx_export(self):
        import src.classifier.ml.models.HCR as h
        from src.classifier.config.setting.HCR import InputBranch

        model, arch = self._build_model(layer_norm=True)
        inp = self._random_inputs(n=4)
        model._nn.updateMeanStd(inp)
        model._nn.initMeanStd()
        model._nn.eval()

        saved_arch = arch.save()
        self.assertTrue(saved_arch["layer_norm"])
        reloaded_arch = h.HCRArch.load(saved_arch)
        self.assertTrue(reloaded_arch.layer_norm)

        # Verify HCRModelEval reproduces HCRModel outputs identically
        saved = {
            "model": model._nn.state_dict(),
            "label": ["d4", "d3", "t4", "t3"],
            "arch": saved_arch,
            "input": {
                k: getattr(InputBranch, k)
                for k in ("feature_ancillary", "feature_CanJet", "feature_NotCanJet", "n_NotCanJet")
            },
        }
        eval_model = h.HCRModelEval(
            device=torch.device("cpu"),
            saved=saved,
            splitter=None,
            mapping=lambda x: x,
        )
        eval_model._nn.eval()
        with torch.no_grad():
            ref_logits = model._nn(inp)["logits"]
            eval_logits = eval_model._nn(inp)["logits"]
        self.assertLess(float((ref_logits - eval_logits).abs().max()), 1e-6)

        # Verify ONNX export (dynamo=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "test_ln.onnx"

            class _W(torch.nn.Module):
                def __init__(self, net):
                    super().__init__()
                    self.net = net

                def forward(self, b, other, event):
                    return torch.softmax(self.net({"b": b, "other": other, "event": event})["logits"], dim=1)

            torch.onnx.export(
                _W(model._nn),
                (inp["b"][:2], inp["other"][:2], inp["event"][:2]),
                str(onnx_path),
                input_names=["b", "other", "event"],
                output_names=["prob"],
                dynamic_axes={"b": {0: "N"}, "other": {0: "N"}, "event": {0: "N"}, "prob": {0: "N"}},
                opset_version=17,
                dynamo=False,
            )
            self.assertTrue(onnx_path.exists() and onnx_path.stat().st_size > 0)

    def test_legacy_hcr_rejects_layer_norm(self):
        import src.classifier.ml.models.HCR as h

        arch = h.HCRArch(network=None, layer_norm=True)
        with self.assertRaises(ValueError):
            h.HCRModel(torch.device("cpu"), arch, h.HCRBenchmarks())

    def test_skim_sb_only_false_allows_sr_only(self):
        import src.classifier.ml.models.HCR as h
        from src.classifier.config.setting.HCR import Input, MassRegion
        from src.classifier.config.setting.ml import SplitterKeys

        class _DummySplitter:
            def step(self, batch):
                n = len(batch[Input.ancillary])
                return {SplitterKeys.training: torch.ones(n, dtype=torch.bool)}

        model, arch = self._build_model(layer_norm=True)
        arch.skim_sb_only = False
        saved_arch = arch.save()
        self.assertIn("skim_sb_only", saved_arch)
        self.assertFalse(saved_arch["skim_sb_only"])
        self.assertFalse(h.HCRArch.load(saved_arch).skim_sb_only)

        inp = self._random_inputs(n=4)
        batch = {
            Input.CanJet: inp["b"][:, :4, :].reshape(4, -1),
            Input.NotCanJet: inp["other"].reshape(4, -1),
            Input.ancillary: inp["event"],
            Input.region: torch.full((4,), MassRegion.SR, dtype=torch.int8),
        }
        skim_all = h._HCRSkim(
            model._nn, torch.device("cpu"), _DummySplitter(), corenet=model._corenet, sb_only=False
        )
        skim_all.train(batch)
        self.assertEqual(skim_all._n_skimmed, 4)

        skim_sb = h._HCRSkim(
            model._nn, torch.device("cpu"), _DummySplitter(), corenet=model._corenet, sb_only=True
        )
        skim_sb.train(batch)
        self.assertEqual(skim_sb._n_skimmed, 0)


if __name__ == "__main__":
    unittest.main()
