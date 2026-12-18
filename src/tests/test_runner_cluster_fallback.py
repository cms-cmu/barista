import argparse
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Allow importing src.runner.cluster in minimal host Python environments without dask
for _mod in ("dask", "dask.distributed", "distributed", "rich", "rich.pretty"):
    if _mod not in sys.modules:
        m = types.ModuleType(_mod)
        if _mod == "dask.distributed":
            m.SchedulerPlugin = object
        elif _mod == "rich.pretty":
            m.pretty_repr = repr
        sys.modules[_mod] = m

from src.runner import cluster  # noqa: E402


class TestRunnerClusterFallback(unittest.TestCase):
    def test_fallback_when_condor_missing(self):
        args = argparse.Namespace(condor=True, shared_dask=True, run_dask=False, test=False)
        cfg = {"workers": 2, "dashboard_address": 10200}
        with (
            mock.patch.object(cluster.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"NAUTILUS_WORKERS": "16"}, clear=False),
        ):
            cluster.resolve_cluster_mode(args, cfg)
        self.assertFalse(args.condor)
        self.assertFalse(args.shared_dask)
        self.assertTrue(args.run_dask)
        self.assertEqual(cfg["workers"], 16)

    def test_fallback_inside_kubernetes_sets_ephemeral_dashboard(self):
        args = argparse.Namespace(condor=True, shared_dask=True, run_dask=False, test=False)
        cfg = {"workers": 2, "dashboard_address": 10200}
        with (
            mock.patch.object(cluster.shutil, "which", return_value="/usr/bin/condor_submit"),
            mock.patch.dict(os.environ, {"KUBERNETES_SERVICE_HOST": "10.96.0.1", "NAUTILUS_WORKERS": "8"}, clear=False),
        ):
            cluster.resolve_cluster_mode(args, cfg)
        self.assertFalse(args.condor)
        self.assertTrue(args.run_dask)
        self.assertEqual(cfg["workers"], 8)
        self.assertEqual(cfg["dashboard_address"], 0)

    def test_preserves_condor_when_available_outside_k8s(self):
        args = argparse.Namespace(condor=True, shared_dask=True, run_dask=False, test=False)
        cfg = {"workers": 2, "dashboard_address": 10200}
        env_clean = {k: v for k, v in os.environ.items() if k != "KUBERNETES_SERVICE_HOST"}
        with (
            mock.patch.object(cluster.shutil, "which", return_value="/usr/bin/condor_submit"),
            mock.patch.dict(os.environ, env_clean, clear=True),
        ):
            cluster.resolve_cluster_mode(args, cfg)
        self.assertTrue(args.condor)
        self.assertTrue(args.shared_dask)
        self.assertFalse(args.run_dask)
        self.assertEqual(cfg["workers"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
