import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software" / "kubernetes"))

import nautilus_submit  # noqa: E402


class TestNautilusSubmit(unittest.TestCase):
    def test_select_pod_role_and_image(self):
        self.assertEqual(nautilus_submit.select_pod_role("train", {"gpus": 1}), "classifier")
        self.assertEqual(nautilus_submit.select_pod_role("evaluate", {}), "classifier")
        self.assertEqual(nautilus_submit.select_pod_role("workspace", {}), "combine")
        self.assertEqual(nautilus_submit.select_pod_role("limits", {}), "combine")
        self.assertEqual(nautilus_submit.select_pod_role("impacts_do_fits", {}), "combine")
        self.assertEqual(nautilus_submit.select_pod_role("analysis_processor", {}), "analysis")
        self.assertEqual(nautilus_submit.select_pod_role("A1_hists", {}), "analysis")

        self.assertEqual(nautilus_submit.select_pod_image("classifier"), nautilus_submit.CLASSIFIER_IMAGE)
        self.assertEqual(nautilus_submit.select_pod_image("combine"), nautilus_submit.COMBINE_IMAGE)
        self.assertEqual(nautilus_submit.select_pod_image("analysis"), nautilus_submit.ANALYSIS_IMAGE)

    def test_should_submit_cpu_and_combine_rules(self):
        self.assertTrue(nautilus_submit.should_submit("analysis_processor", {}, {}))
        self.assertTrue(nautilus_submit.should_submit("workspace", {}, {}))
        self.assertTrue(nautilus_submit.should_submit("limits", {}, {}))
        self.assertTrue(nautilus_submit.should_submit("A1_hists", {}, {}))
        self.assertTrue(nautilus_submit.should_submit("custom_rule", {}, {"nautilus_all": "true"}))
        self.assertFalse(nautilus_submit.should_submit("custom_local_helper", {}, {}))

    def test_build_k8s_job_yaml_gpu_train(self):
        yaml_text = nautilus_submit.build_k8s_job_yaml(
            "smk-test-train-1", "echo train", gpus=1, cpus=6, mem_gb=24, rule="train",
        )
        self.assertIn(f"image: {nautilus_submit.CLASSIFIER_IMAGE}", yaml_text)
        self.assertIn("nvidia.com/gpu: 1", yaml_text)
        self.assertIn("nvidia.com/gpu.product", yaml_text)
        self.assertIn("tolerations:", yaml_text)

    def test_build_k8s_job_yaml_heavy_cpu_analysis(self):
        yaml_text = nautilus_submit.build_k8s_job_yaml(
            "smk-test-ana-1", "echo ana", gpus=0, cpus=1, mem_gb=4, rule="analysis_processor",
        )
        self.assertIn(f"image: {nautilus_submit.ANALYSIS_IMAGE}", yaml_text)
        self.assertNotIn("nvidia.com/gpu", yaml_text)
        self.assertNotIn("tolerations:", yaml_text)
        self.assertNotIn("affinity:", yaml_text)
        self.assertIn("cpu: '16'", yaml_text)
        self.assertIn("memory: 48Gi", yaml_text)
        self.assertIn("export NAUTILUS_WORKERS=16", yaml_text)

    def test_build_k8s_job_yaml_combine(self):
        yaml_text = nautilus_submit.build_k8s_job_yaml(
            "smk-test-lim-1", "combine -M AsymptoticLimits", gpus=0, cpus=4, mem_gb=16, rule="limits",
        )
        self.assertIn(f"image: {nautilus_submit.COMBINE_IMAGE}", yaml_text)
        self.assertNotIn("nvidia.com/gpu", yaml_text)
        self.assertNotIn("tolerations:", yaml_text)
        self.assertIn("apptainer_env.sh", yaml_text)
        self.assertIn("mountPropagation: HostToContainer", yaml_text)
        self.assertNotIn("/opt/conda/envs/hep/bin/pip", yaml_text)

    def test_all_htcondor_combine_rules_dispatch_to_combine_image(self):
        combine_rules = (
            "likelihood_scan_snapshot",
            "likelihood_scan_chunk",
            "impacts_initial_fit",
            "impacts_do_fits",
            "impacts_collect",
            "gof_data",
            "gof_toys_chunk",
            "fit_diagnostics_bonly",
            "fit_diagnostics_sb",
            "postfit",
            "pdf_to_png",
            "split_impacts",
        )
        for r in combine_rules:
            self.assertTrue(nautilus_submit.should_submit(r, {}, {}), msg=f"{r} should submit")
            self.assertEqual(nautilus_submit.select_pod_role(r, {}, {}), "combine", msg=f"{r} role")
            self.assertEqual(
                nautilus_submit.select_pod_image(nautilus_submit.select_pod_role(r, {}, {})),
                nautilus_submit.COMBINE_IMAGE,
                msg=f"{r} image",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
