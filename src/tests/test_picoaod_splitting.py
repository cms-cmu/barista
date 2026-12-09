import unittest
import tempfile
import numpy as np
import awkward as ak
import uproot
import os

from src.skimmer.picoaod import PicoAOD


class DummySingleStreamSkimmer(PicoAOD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def select(self, events):
        mask = events.event % 2 == 0
        return mask, None, {}


class DummyMultiStreamSkimmer(PicoAOD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def select(self, events):
        mask_even = events.event % 2 == 0
        mask_odd = events.event % 2 == 1
        return {
            "even": (mask_even, None, {}),
            "odd": (mask_odd, None, {}),
        }


class DummyBranchModifySkimmer(PicoAOD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def select(self, events):
        mask = events.event < 20
        added = ak.zip({"Custom_flag": (events.event % 2 == 0)[mask]}, depth_limit=1)
        return mask, added, {}


class TestPicoAODSplitting(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_file = os.path.join(self.temp_dir.name, "input.root")
        
        # Create a mock ROOT file with Events tree
        data = {
            "event": np.arange(100, dtype=np.int64),
            "run": np.full(100, 1, dtype=np.int32),
            "luminosityBlock": np.full(100, 10, dtype=np.int32),
            "Jet_pt": ak.Array([[20.0, 30.0], [40.0]] * 50),
        }
        with uproot.recreate(self.root_file) as f:
            f["Events"] = data

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_single_stream_backward_compatibility(self):
        """Verify that single-stream skimmer produces standard dataset output."""
        output_dir = os.path.join(self.temp_dir.name, "output_single")
        skimmer = DummySingleStreamSkimmer(base_path=output_dir, step=50)
        
        from coffea.nanoevents import NanoEventsFactory, BaseSchema
        factory = NanoEventsFactory.from_root(
            {self.root_file: "Events"},
            schemaclass=BaseSchema,
            metadata={
                "dataset": "TestDataset",
                "filename": self.root_file,
                "fileuuid": "12345678-1234-5678-1234-567812345678",
                "entrystart": 0,
                "entrystop": 100,
                "treename": "Events",
            }
        )
        events = factory.events()
        res = skimmer.process(events)
            
        self.assertIn("TestDataset", res)
        self.assertEqual(res["TestDataset"]["saved_events"], 50)
        self.assertEqual(res["TestDataset"]["total_events"], 100)
        self.assertEqual(len(res["TestDataset"]["files"]), 1)

    def test_multi_stream_splitting(self):
        """Verify that multi-stream dictionary returns generate separate outputs."""
        output_dir = os.path.join(self.temp_dir.name, "output_multi")
        skimmer = DummyMultiStreamSkimmer(base_path=output_dir, step=50)
        
        from coffea.nanoevents import NanoEventsFactory, BaseSchema
        factory = NanoEventsFactory.from_root(
            {self.root_file: "Events"},
            schemaclass=BaseSchema,
            metadata={
                "dataset": "TestDataset",
                "filename": self.root_file,
                "fileuuid": "12345678-1234-5678-1234-567812345678",
                "entrystart": 0,
                "entrystop": 100,
                "treename": "Events",
            }
        )
        events = factory.events()
        res = skimmer.process(events)
            
        self.assertIn("TestDataset_even", res)
        self.assertIn("TestDataset_odd", res)
        self.assertEqual(res["TestDataset_even"]["saved_events"], 50)
        self.assertEqual(res["TestDataset_odd"]["saved_events"], 50)
        self.assertEqual(len(res["TestDataset_even"]["files"]), 1)
        self.assertEqual(len(res["TestDataset_odd"]["files"]), 1)
        
        # Verify the contents of the written ROOT files
        file_even = res["TestDataset_even"]["files"][0].path
        file_odd = res["TestDataset_odd"]["files"][0].path
        
        with uproot.open(file_even) as f_even:
            tree_even = f_even["Events"]
            self.assertEqual(tree_even.num_entries, 50)
            events_even = tree_even["event"].array()
            self.assertTrue(np.all(events_even % 2 == 0))
            
        with uproot.open(file_odd) as f_odd:
            tree_odd = f_odd["Events"]
            self.assertEqual(tree_odd.num_entries, 50)
            events_odd = tree_odd["event"].array()
            self.assertTrue(np.all(events_odd % 2 == 1))

    def test_branch_modification_and_skipping(self):
        """Verify skip_collections, skip_branches, and added branches in PicoAOD."""
        output_dir = os.path.join(self.temp_dir.name, "output_modify")
        skimmer = DummyBranchModifySkimmer(
            base_path=output_dir,
            step=50,
            skip_collections=["Jet"],
            skip_branches=["luminosityBlock"],
        )

        from coffea.nanoevents import NanoEventsFactory, BaseSchema

        factory = NanoEventsFactory.from_root(
            {self.root_file: "Events"},
            schemaclass=BaseSchema,
            metadata={
                "dataset": "TestDataset",
                "filename": self.root_file,
                "fileuuid": "12345678-1234-5678-1234-567812345678",
                "entrystart": 0,
                "entrystop": 100,
                "treename": "Events",
            },
        )
        res = skimmer.process(factory.events())
        self.assertEqual(res["TestDataset"]["saved_events"], 20)

        out_file = res["TestDataset"]["files"][0].path
        with uproot.open(out_file) as f_out:
            tree = f_out["Events"]
            self.assertEqual(tree.num_entries, 20)
            keys = set(tree.keys())
            self.assertIn("event", keys)
            self.assertIn("run", keys)
            self.assertIn("Custom_flag", keys)
            self.assertNotIn("luminosityBlock", keys)
            self.assertFalse(any(k.startswith("Jet_") for k in keys))


class _CountingCutflow:
    """Minimal cutflow: an int-keyed lumis map (like src.skimmer.cutflow) plus a named cutflow."""

    def __init__(self, n):
        self.n = n

    def addOutputSkim(self, o, dataset):
        o[dataset]["cutFlowTest"] = {"all": float(self.n), "pass": np.float64(self.n / 2)}

    def addOutputLumisProcessed(self, o, dataset, runs, lbs):
        o[dataset]["lumis_processed"] = {np.int32(r): sorted({int(x) for x in lbs[runs == r]})
                                         for r in set(np.asarray(runs))}


class TestPicoAODChunkReuse(unittest.TestCase):
    setUp = TestPicoAODSplitting.setUp
    tearDown = TestPicoAODSplitting.tearDown

    def test_reused_chunk_keeps_cutflow_and_lumis(self):
        """A chunk reused from its output file (dask retry) must return the same cutflow/lumis."""
        from coffea.nanoevents import NanoEventsFactory, BaseSchema

        output_dir = os.path.join(self.temp_dir.name, "output_reuse")
        results = []
        for _ in range(2):  # same campaign: the second call finds the first call's file
            skimmer = DummySingleStreamSkimmer(base_path=output_dir, step=50, campaign="skim-test")
            skimmer._cutFlow = _CountingCutflow(100)
            factory = NanoEventsFactory.from_root(
                {self.root_file: "Events"},
                schemaclass=BaseSchema,
                metadata={
                    "dataset": "TestDataset",
                    "filename": self.root_file,
                    "fileuuid": "12345678-1234-5678-1234-567812345678",
                    "entrystart": 0,
                    "entrystop": 100,
                    "treename": "Events",
                },
            )
            results.append(skimmer.process(factory.events())["TestDataset"])
        first, reused = results
        for key in ("total_events", "saved_events", "cutFlowTest", "lumis_processed"):
            self.assertIn(key, reused, key)
            self.assertEqual(first[key], reused[key], key)
        self.assertEqual(reused["lumis_processed"], {1: [10]})
        self.assertIsInstance(next(iter(reused["lumis_processed"])), int)
        self.assertNotIn("_extras_json", reused)


class TestIntegrityCheckParallel(unittest.TestCase):
    def test_parallel_has_no_events_and_completion_log(self):
        """integrity_check checks missing input files concurrently and logs completion."""
        import logging
        import threading
        from unittest.mock import patch
        from src.skimmer.picoaod import integrity_check

        n_empty = 4
        empty_files = [f"/fake/path/empty_{i}.root" for i in range(n_empty)]
        real_missing = "/fake/path/missing_nonempty.root"
        present_file = "/fake/path/present.root"

        fileset = {
            "ds_a": {"files": [present_file, *empty_files[:2]]},
            "ds_b": {"files": [*empty_files[2:], real_missing]},
        }
        output = {
            "ds_a": {"files": [], "source": {present_file: [(0, 100)]}},
            "ds_b": {"files": [], "source": {}},
        }

        # Barrier requires at least 4 threads to enter _has_no_events concurrently;
        # sequential execution would time out and raise BrokenBarrierError.
        barrier = threading.Barrier(n_empty, timeout=5.0)
        checked = []
        lock = threading.Lock()

        def fake_has_no_events(file):
            s = str(file)
            with lock:
                checked.append(s)
            if "empty_" in s:
                barrier.wait()
                return True
            return False

        with patch("src.skimmer.picoaod._has_no_events", side_effect=fake_has_no_events):
            with self.assertLogs(level=logging.INFO) as cm:
                res, complete = integrity_check(fileset, output, max_workers=8)

        self.assertFalse(complete)
        self.assertEqual(len(checked), n_empty + 1)
        self.assertEqual(res["ds_b"]["missing"]["file_missing"], [real_missing])
        self.assertTrue(
            any("Integrity check finished in" in msg for msg in cm.output),
            f"Expected completion log message, got: {cm.output}",
        )

    def test_all_missing_files_empty_marks_complete(self):
        """Missing input files that all have zero events keep complete=True."""
        from unittest.mock import patch
        from src.skimmer.picoaod import integrity_check

        fileset = {
            "ds_a": {"files": ["/fake/empty_0.root", "/fake/empty_1.root"]},
        }
        output = {
            "ds_a": {"files": [], "source": {}},
        }

        with patch("src.skimmer.picoaod._has_no_events", return_value=True) as mock_check:
            res, complete = integrity_check(fileset, output, max_workers=4)

        self.assertTrue(complete)
        self.assertEqual(mock_check.call_count, 2)
        self.assertEqual(res["ds_a"]["missing"], {})

    def test_missing_dict_isolated_per_dataset(self):
        """Each dataset gets its own missing dict without overwriting other datasets."""
        from unittest.mock import patch
        from src.skimmer.picoaod import integrity_check

        fileset = {
            "ds_a": {"files": ["/fake/a_missing.root"]},
            "ds_b": {"files": ["/fake/b_ok.root"]},
            "ds_c": {"files": ["/fake/c_missing.root"]},
        }
        output = {
            "ds_a": {"files": [], "source": {}},
            "ds_b": {"files": [], "source": {"/fake/b_ok.root": [(0, 10)]}},
            "ds_c": {"files": [], "source": {}},
        }

        with patch("src.skimmer.picoaod._has_no_events", return_value=False):
            res, complete = integrity_check(fileset, output, max_workers=4)

        self.assertFalse(complete)
        self.assertEqual(res["ds_a"]["missing"], {"file_missing": ["/fake/a_missing.root"]})
        self.assertEqual(res["ds_b"]["missing"], {})
        self.assertEqual(res["ds_c"]["missing"], {"file_missing": ["/fake/c_missing.root"]})

    def test_fetch_metadata_uses_num_entries_for_data(self):
        """_fetch_metadata counts data events from TTree num_entries and reports bad files."""
        from src.skimmer.picoaod import _fetch_metadata

        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = os.path.join(tmpdir, "data.root")
            with uproot.recreate(data_file) as f:
                f["Events"] = {"event": np.arange(42, dtype=np.int64)}

            res = _fetch_metadata("data_ds", data_file)
            self.assertEqual(res, {"data_ds": {"count": 42.0}})

            bad_res = _fetch_metadata("data_ds", os.path.join(tmpdir, "nonexistent.root"))
            self.assertIn("bad_files", bad_res["data_ds"])


if __name__ == "__main__":
    unittest.main()
