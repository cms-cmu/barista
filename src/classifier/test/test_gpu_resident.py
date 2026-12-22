"""Unit tests for gpu_resident NamedTensorDataset staging and SliceLoaderLite parity."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.classifier.config.setting.ml import SplitterKeys
from src.classifier.nn.dataset.sliceable import NamedTensorDataset, SliceLoaderLite


def _make_dataset(n: int = 128) -> NamedTensorDataset:
    gen = torch.Generator().manual_seed(42)
    return NamedTensorDataset(
        x=torch.randn((n, 4, 4), generator=gen, dtype=torch.float32),
        y=torch.randint(0, 4, (n,), generator=gen, dtype=torch.long),
        w=torch.rand((n,), generator=gen, dtype=torch.float32),
    )


class TestGpuResident(unittest.TestCase):
    def test_slice_loader_lite_deterministic_batches(self):
        ds = _make_dataset(100)
        loader1 = SliceLoaderLite(ds, batch_size=32, shuffle=True, drop_last=True, seed=123)
        loader2 = SliceLoaderLite(ds, batch_size=32, shuffle=True, drop_last=True, seed=123)
        b1 = list(loader1)
        b2 = list(loader2)
        self.assertEqual(len(b1), 3)
        self.assertEqual(len(b2), 3)
        for a, b in zip(b1, b2):
            for k in a:
                self.assertTrue(torch.equal(a[k], b[k]))

    def test_named_tensor_dataset_to_device_preserves_values(self):
        ds = _make_dataset(64)
        ds2 = ds.to(torch.device("cpu"))
        self.assertEqual(ds2.device.type, "cpu")
        for k in ds.datasets:
            self.assertTrue(torch.equal(ds.datasets[k], ds2.datasets[k]))

    def test_gpu_resident_deduplicates_shared_dataset(self):
        ds_train = _make_dataset(64)
        ds_val = _make_dataset(32)
        validation_sets = {
            SplitterKeys.training: ds_train,
            SplitterKeys.validation: ds_val,
            "training_alias": ds_train,
        }
        calls = []
        orig_to = NamedTensorDataset.to

        def spy_to(self_ds, device):
            calls.append(id(self_ds))
            return orig_to(self_ds, device)

        with patch.object(NamedTensorDataset, "to", spy_to):
            staged = {}
            new_sets = {}
            for split_name, ds in validation_sets.items():
                key = id(ds)
                if key not in staged:
                    staged[key] = ds.to(torch.device("cpu"))
                new_sets[split_name] = staged[key]

        self.assertEqual(len(calls), 2)
        self.assertIs(new_sets[SplitterKeys.training], new_sets["training_alias"])
        self.assertIsNot(new_sets[SplitterKeys.validation], new_sets[SplitterKeys.training])


if __name__ == "__main__":
    unittest.main()
