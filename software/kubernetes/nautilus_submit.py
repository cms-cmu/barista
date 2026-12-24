#!/usr/bin/env python3
"""Snakemake `cluster-generic` submit command for NRP Nautilus Kubernetes.

Used by software/snakemake/profiles/nautilus.
Rules that require GPU resources (e.g. train, evaluate, or rules with `gpus`/`gres`)
are automatically submitted as Kubernetes Jobs to NRP Nautilus using the shared
CephFS volume. All lightweight/local rules run locally on the submit machine.
"""
import getpass
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid

try:
    from snakemake.utils import read_job_properties
except ImportError:
    def read_job_properties(jobscript, prefix="# properties", pattern=re.compile(r"# properties = (.*)")):
        with open(jobscript) as f:
            for line in f:
                if line.startswith(prefix):
                    return json.loads(pattern.match(line).group(1))
        return {}

DEFAULT_GPU_RULES = {
    "train",
    "evaluate",
    "evaluate_split",
    "evaluate_synthetic",
    # CPU pod (gpus 0 below): it needs the classifier image, which the orchestrator pod lacks
    "evaluate_combine",
    "phaseC_merge_year_groups",
    "evaluate_all",
    "evaluate_single_dataset",
    "evaluate_all_svb",
    "evaluate_single_dataset_svb",
    "bkg_syst_C_2_train",
    "bkg_syst_C_3_evaluate",
    "yields",
    "analyze",
    "plot_inputs_raw",
    "plot_inputs_dataprep",
    "plot_weights",
    "compute_svb_binning",
}

DEFAULT_COMBINE_RULES = {
    "workspace",
    "limits",
    "plot_limits",
    "significance",
    "likelihood_scan_snapshot",
    "likelihood_scan_chunk",
    "likelihood_scan",
    "impacts_initial_fit",
    "impacts_do_fits",
    "impacts_collect",
    "gof_data",
    "gof_toys_chunk",
    "gof",
    "fit_diagnostics_bonly",
    "fit_diagnostics_sb",
    "postfit",
    "correlation_matrix",
    "plot_s_over_b",
    "pdf_to_png",
    "split_impacts",
    "make_combine_inputs",
    "make_combine_inputs_mixeddata",
}

DEFAULT_CPU_RULES = {
    "analysis_processor",
    "merging_coffea_files",
    "make_JCM",
    "make_plots",
    "cutflow_closure_table",
    "check_cutflow",
    "run_two_stage_closure",
    "two_stage_closure",
    "convert_hist_to_json",
    "stat_summary",
}

_CPU_RULE_PATTERNS = (
    "analysis_",
    "skimmer",
    "make_jcm",
    "make_plots",
    "merge_",
    "merging_",
    "merging_coffea",
    "check_cutflow",
    "cutflow",
    "phaseb_validation",
    "select_ttbar",
    "handoff",
    "a1_",
    "a2_",
    "a3_",
    "b1_",
    "f1_",
    "f2_",
    "two_stage_closure",
    "closure",
    "btag_",
    "trig",
    "classifier_inputs",
)

_HEAVY_CPU_PATTERNS = (
    "analysis_processor",
    "skimmer",
    "processor",
    "a1_hists",
    "a2_split",
    "a2_study",
    "a2_psdata",
    "a3_",
    "b1_",
    "f1_",
    "classifier_inputs",
    "btag_",
    "decluster",
    "make_mixed",
)

LOG_DIR = "k8s_logs"
# Default extra GPU products used for training jobs on Nautilus
DEFAULT_TRAIN_EXTRA_GPUS = [
    "Tesla-V100-SXM2-16GB",
    "Tesla-V100-PCIE-16GB",
    "Tesla-T4",
]
TRAIN_EXTRA_GPU_PRODUCTS = [p for p in os.environ.get(
    "NAUTILUS_TRAIN_EXTRA_GPUS",
    ",".join(DEFAULT_TRAIN_EXTRA_GPUS),
).split(",") if p.strip()]

DEFAULT_PREFERRED_GPUS = [
    "NVIDIA-H100-80GB-HBM3",
    "NVIDIA-A100-SXM4-80GB",
    "NVIDIA-A100-80GB-PCIe",
    "NVIDIA-A100-SXM4-40GB",
    "NVIDIA-A100-PCIE-40GB",
    "NVIDIA-Tesla-A100",
    "NVIDIA-L40S",
    "NVIDIA-L40",
    "NVIDIA-RTX-6000-Ada-Generation",
    "NVIDIA-RTX-5000-Ada-Generation",
    "NVIDIA-GeForce-RTX-4090",
    "NVIDIA-GeForce-RTX-3090",
    "NVIDIA-RTX-A6000",
    "NVIDIA-RTX-A5000",
    "NVIDIA-A40",
    "Quadro-RTX-8000",
    "Quadro-RTX-6000",
    "NVIDIA-TITAN-RTX",
    "TITAN-RTX",
    "NVIDIA-A10",
    "NVIDIA-L4",
    "Tesla-V100-SXM2-32GB",
    "Tesla-V100-SXM2-16GB",
    "Tesla-V100-PCIE-16GB",
]

DEFAULT_REQUIRED_GPUS = [
    "NVIDIA-H100-80GB-HBM3",
    "NVIDIA-A100-SXM4-80GB",
    "NVIDIA-A100-80GB-PCIe",
    "NVIDIA-A100-SXM4-40GB",
    "NVIDIA-A100-PCIE-40GB",
    "NVIDIA-Tesla-A100",
    "NVIDIA-A40",
    "NVIDIA-L40S",
    "NVIDIA-L40",
    "NVIDIA-RTX-6000-Ada-Generation",
    "NVIDIA-RTX-5000-Ada-Generation",
    "NVIDIA-RTX-A6000",
    "Quadro-RTX-8000",
    "Tesla-V100-SXM2-32GB",
    "Tesla-V100-SXM2-16GB",
    "Tesla-V100-PCIE-16GB",
    "NVIDIA-A10",
    "NVIDIA-L4",
    "NVIDIA-GeForce-RTX-3090",
    "NVIDIA-GeForce-RTX-4090",
    "NVIDIA-RTX-A5000",
    "Quadro-RTX-6000",
    "NVIDIA-TITAN-RTX",
    "TITAN-RTX",
    "NVIDIA-GeForce-RTX-3080",
    "NVIDIA-GeForce-RTX-3080-Ti",
    "NVIDIA-GeForce-RTX-4080",
    "NVIDIA-RTX-A4000",
]


def _parse_list(val):
    if not val:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    return [str(val).strip()]


def _matches_any(product: str, patterns: list[str]) -> bool:
    prod_lower = product.lower().replace("-", " ").replace("_", " ")
    for pat in patterns:
        pat_tokens = pat.lower().replace("-", " ").replace("_", " ").split()
        if pat_tokens and all(tok in prod_lower for tok in pat_tokens):
            return True
    return False
NAMESPACE = os.environ.get("NAUTILUS_NAMESPACE", "cms-cmu")
STORAGE_CLAIM = os.environ.get("NAUTILUS_STORAGE_CLAIM", "cms-cmu-storage")
CLASSIFIER_IMAGE = os.environ.get(
    "NAUTILUS_CLASSIFIER_IMAGE",
    os.environ.get("NAUTILUS_IMAGE", "gitlab-registry.nrp-nautilus.io/cms-cmu/barista:classifier_latest"),
)
ANALYSIS_IMAGE = os.environ.get(
    "NAUTILUS_ANALYSIS_IMAGE", "gitlab-registry.nrp-nautilus.io/cms-cmu/barista:latest"
)
COMBINE_IMAGE = os.environ.get(
    "NAUTILUS_COMBINE_IMAGE",
    "gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0",
)
IMAGE = CLASSIFIER_IMAGE
WORKDIR = os.environ.get(
    "NAUTILUS_WORKDIR", os.getcwd()
)
CVMFS_CLAIM = os.environ.get("NAUTILUS_CVMFS_CLAIM", "cvmfs")
ENABLE_CVMFS = os.environ.get("NAUTILUS_ENABLE_CVMFS", "true").lower() in ("true", "1", "yes")
CONTEXT = os.environ.get("NAUTILUS_CONTEXT", "").strip()


def find_kubectl():
    import shutil
    if not CONTEXT and os.path.exists("/workspace/shared/bin/kubectl"):
        return "/workspace/shared/bin/kubectl"
    return shutil.which("kubectl") or "kubectl"


def kubectl_cmd(*args):
    """Build a kubectl command, honoring NAUTILUS_CONTEXT when set."""
    cmd = [find_kubectl()]
    if CONTEXT:
        cmd.extend(["--context", CONTEXT])
    cmd.extend(args)
    return cmd


def n_gpus(resources):
    """Detect whether this rule needs a GPU."""
    for key in ("request_gpus", "gpus", "gpu"):
        if key in resources:
            try:
                return int(resources[key])
            except (TypeError, ValueError):
                return 1
    gres = str(resources.get("gres", ""))
    if gres:
        m = re.match(r"^(gpu|mps)(?::[^:]+)?:(\d+)$", gres)
        if m and m.group(1) == "gpu":
            return int(m.group(2))
        return 1
    return 0


def _matches_cpu_rule(rule: str) -> bool:
    rl = (rule or "").lower()
    if rule in DEFAULT_CPU_RULES or rule in DEFAULT_COMBINE_RULES:
        return True
    return any(pat in rl for pat in _CPU_RULE_PATTERNS)


def _is_heavy_cpu_rule(rule: str) -> bool:
    rl = (rule or "").lower()
    return any(pat in rl for pat in _HEAVY_CPU_PATTERNS)


def select_pod_role(rule: str, resources=None, config=None, container_img: str = "") -> str:
    """Return 'classifier', 'combine', or 'analysis' for a Snakemake rule."""
    resources = resources or {}
    config = config or {}
    explicit = str(resources.get("pod_role", "")).strip().lower()
    if explicit in ("classifier", "combine", "analysis"):
        return explicit
    if n_gpus(resources) > 0 or rule in DEFAULT_GPU_RULES:
        return "classifier"
    if (
        rule in DEFAULT_COMBINE_RULES
        or "combine-container" in str(resources.get("container", ""))
        or "combine-container" in str(container_img or "")
    ):
        return "combine"
    return "analysis"


def select_pod_image(role: str) -> str:
    """Return the container image URI for a given pod role."""
    if role == "classifier":
        return CLASSIFIER_IMAGE
    if role == "combine":
        return COMBINE_IMAGE
    return ANALYSIS_IMAGE


def should_submit(rule, resources, config):
    """Determine whether to dispatch to Nautilus or run locally."""
    if str(config.get("nautilus_all", "")).lower() in ("true", "1", "yes"):
        return True
    if str(os.environ.get("NAUTILUS_ALL", "")).lower() in ("true", "1", "yes"):
        return True
    if n_gpus(resources) > 0:
        return True
    if _matches_cpu_rule(rule):
        return True
    rules = set(DEFAULT_GPU_RULES)
    extra = config.get("nautilus_rules") or os.environ.get("NAUTILUS_RULES", "")
    if isinstance(extra, str):
        extra = [r.strip() for r in extra.split(",") if r.strip()]
    rules.update(extra)
    return rule in rules


def build_k8s_job_yaml(job_name, jobscript_content, gpus=1, cpus=4, mem_gb=24, labels=None, rule="", config=None, resources=None, role=None, container_img=""):
    """Generate the Kubernetes Job manifest."""
    config = config or {}
    resources = resources or {}
    role = role or select_pod_role(rule, resources=resources, config=config, container_img=container_img)
    pod_image = select_pod_image(role)
    import base64
    b64_script = base64.b64encode(jobscript_content.encode("utf-8")).decode("utf-8")

    labels_block = ""
    if labels:
        lines = [f"    {k}: \"{v}\"" for k, v in labels.items() if v]
        if lines:
            labels_block = "  labels:\n" + "\n".join(lines)

    template_labels_block = ""
    if labels:
        lines = [f"        {k}: \"{v}\"" for k, v in labels.items() if v]
        if lines:
            template_labels_block = "    metadata:\n      labels:\n" + "\n".join(lines)

    if "evaluate" in rule.lower():
        cfg_cpu = config.get("eval_threads") or config.get("eval_cpu")
        env_cpu = os.environ.get("NAUTILUS_EVAL_CPU")
        if cfg_cpu is not None:
            req_cpu = max(int(cfg_cpu), 1)
        elif env_cpu:
            req_cpu = max(int(env_cpu), 1)
        else:
            req_cpu = max(int(cpus), 8)
        lim_cpu = req_cpu

        cfg_mem_gb = config.get("eval_mem_gb")
        if cfg_mem_gb is None and config.get("eval_mem") is not None:
            cfg_mem_gb = max(4, (int(config["eval_mem"]) + 1023) // 1024)
        env_mem_gb = os.environ.get("NAUTILUS_EVAL_MEM_GB")
        if cfg_mem_gb is not None:
            req_mem = f"{max(int(cfg_mem_gb), 4)}Gi"
        elif env_mem_gb:
            req_mem = f"{max(int(env_mem_gb), 4)}Gi"
        else:
            # Default to 48 Gi to prevent full-dataset friend tree OOM
            req_mem = f"{max(int(mem_gb), 48)}Gi"
        lim_mem = req_mem
    elif gpus == 0 and role == "analysis" and _is_heavy_cpu_rule(rule):
        default_cpu = int(os.environ.get("NAUTILUS_CPU_WORKERS", config.get("nautilus_cpu_workers", 16)))
        default_mem_gb = int(os.environ.get("NAUTILUS_CPU_MEM_GB", config.get("nautilus_cpu_mem_gb", 48)))
        req_cpu = max(int(cpus), default_cpu)
        lim_cpu = req_cpu
        req_mem = f"{max(int(mem_gb), default_mem_gb)}Gi"
        lim_mem = req_mem
    elif gpus == 0:
        req_cpu = max(int(cpus), 4) if int(cpus) <= 1 and role in ("analysis", "combine") else max(int(cpus), 1)
        lim_cpu = req_cpu
        req_mem = f"{max(int(mem_gb), 4)}Gi"
        lim_mem = req_mem
    else:
        req_cpu = max(int(cpus), 1)
        lim_cpu = req_cpu
        req_mem = f"{max(int(mem_gb), 4)}Gi"
        lim_mem = req_mem

    if gpus > 0:
        gpu_limits = f"nvidia.com/gpu: {gpus}\n            cpu: '{lim_cpu}'\n            memory: {lim_mem}"
        gpu_requests = f"nvidia.com/gpu: {gpus}\n            cpu: '{req_cpu}'\n            memory: {req_mem}"
    else:
        gpu_limits = f"cpu: '{lim_cpu}'\n            memory: {lim_mem}"
        gpu_requests = f"cpu: '{req_cpu}'\n            memory: {req_mem}"

    labels_section = f"\n{labels_block}" if labels_block else ""
    template_labels_section = f"\n{template_labels_block}" if template_labels_block else ""

    affinity_block = ""
    if gpus > 0:
        whitelist = _parse_list(
            config.get("gpu_whitelist")
            or config.get("nautilus_gpu_whitelist")
            or resources.get("gpu_whitelist")
            or os.environ.get("NAUTILUS_GPU_WHITELIST")
        )
        blacklist = _parse_list(
            config.get("gpu_blacklist")
            or config.get("nautilus_gpu_blacklist")
            or resources.get("gpu_blacklist")
            or os.environ.get("NAUTILUS_GPU_BLACKLIST")
        )
        gpu_pool = str(
            config.get("gpu_pool")
            or config.get("nautilus_gpu_pool")
            or resources.get("gpu_pool")
            or os.environ.get("GCP_GPU_POOL")
            or os.environ.get("NAUTILUS_GPU_POOL")
            or ""
        ).strip()

        # Fallback: inspect running snakemake process commandline if not set via job properties or env
        if not whitelist or not blacklist:
            try:
                for proc_pid in os.listdir("/proc"):
                    if not proc_pid.isdigit():
                        continue
                    try:
                        with open(f"/proc/{proc_pid}/cmdline", "rb") as f:
                            raw = f.read()
                        if b"snakemake" in raw:
                            tokens = raw.decode("utf-8", errors="ignore").split("\0")
                            for tok in tokens:
                                if not blacklist and (tok.startswith("gpu_blacklist=") or tok.startswith("nautilus_gpu_blacklist=")):
                                    blacklist = _parse_list(tok.split("=", 1)[1])
                                if not whitelist and (tok.startswith("gpu_whitelist=") or tok.startswith("nautilus_gpu_whitelist=")):
                                    whitelist = _parse_list(tok.split("=", 1)[1])
                    except Exception:
                        pass
            except Exception:
                pass

        preferred_gpus = list(DEFAULT_PREFERRED_GPUS)
        required_gpus = list(DEFAULT_REQUIRED_GPUS)
        for p in TRAIN_EXTRA_GPU_PRODUCTS:
            if p not in required_gpus:
                required_gpus.append(p)

        if whitelist:
            preferred_gpus = [g for g in preferred_gpus if _matches_any(g, whitelist)]
            for w in whitelist:
                if not any(_matches_any(g, [w]) for g in required_gpus):
                    required_gpus.append(w)
            required_gpus = [g for g in required_gpus if _matches_any(g, whitelist)]

        if blacklist:
            preferred_gpus = [g for g in preferred_gpus if not _matches_any(g, blacklist)]
            required_gpus = [g for g in required_gpus if not _matches_any(g, blacklist)]

        preferred_lines = "".join(f"                - {g}\n" for g in preferred_gpus)
        required_lines = "".join(f"                - {g}\n" for g in required_gpus)

        blacklist_section = ""
        if blacklist:
            not_in_vals = set()
            all_known = DEFAULT_PREFERRED_GPUS + DEFAULT_REQUIRED_GPUS + TRAIN_EXTRA_GPU_PRODUCTS
            for g in all_known:
                if _matches_any(g, blacklist):
                    not_in_vals.add(g)
            for b in blacklist:
                not_in_vals.add(b)
            not_in_lines = "".join(f"                - {v}\n" for v in sorted(not_in_vals))
            blacklist_section = f"""              - key: nvidia.com/gpu.product
                operator: NotIn
                values:
{not_in_lines}"""

        pool_section = ""
        if gpu_pool:
            pool_section = f"""              - key: cloud.google.com/gke-nodepool
                operator: In
                values:
                - {gpu_pool}
"""

        affinity_block = f"""      affinity:
        nodeAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
          - weight: 100
            preference:
              matchExpressions:
              - key: nvidia.com/gpu.product
                operator: In
                values:
{preferred_lines}          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: kubernetes.io/hostname
                operator: NotIn
                values:
                - gpn-fiona-mizzou-8.rnet.missouri.edu
                - gpn-fiona-mizzou-7.rnet.missouri.edu
                - nautilus-ext-gpu01.fullerton.edu
                - nautilus-it-gpu05.fullerton.edu
                - nautilus-it-gpu06.fullerton.edu
                - fiona.offn.oscer.ou.edu
                - dtn-gpu2.kreonet.net
                - dtn-gpu1.kreonet.net
                - ry-gpu-15.sdsc.optiputer.net
                - ry-gpu-08.sdsc.optiputer.net
                - k8s-chase-ci-01.calit2.optiputer.net
                - k8s-chase-ci-02.calit2.optiputer.net
                - k8s-chase-ci-04.calit2.optiputer.net
                - k8s-chase-ci-07.calit2.optiputer.net
                - k8s-chase-ci-10.calit2.optiputer.net
                - hcc-chase-shor-c4705.unl.edu
                - hcc-chase-shor-c4715.unl.edu
                - hcc-chase-shor-c4719.unl.edu
                - hcc-nrp-shor-c5834.unl.edu
                - nautilus-it-gpu06.fullerton.edu
                - cph-dgx-node1.humboldt.edu
                - cph-dgx-node2.humboldt.edu
                - cph-dgx-node3.humboldt.edu
                - cph-dgx-node4.humboldt.edu
                - cph-dgx-node5.humboldt.edu
                - cph-dgx-node6.humboldt.edu
                - cph-dgx-node7.humboldt.edu
                - cph-dgx-node8.humboldt.edu
                - cph-dgx-node9.humboldt.edu
{blacklist_section}{pool_section}              - key: nvidia.com/gpu.product
                operator: In
                values:
{required_lines}"""

    cvmfs_mount_block = ""
    cvmfs_vol_block = ""
    if ENABLE_CVMFS:
        cvmfs_mount_block = """
        - mountPath: /cvmfs
          name: cvmfs-storage
          readOnly: true
          mountPropagation: HostToContainer"""
        cvmfs_vol_block = f"""
      - name: cvmfs-storage
        persistentVolumeClaim:
          claimName: {CVMFS_CLAIM}
          readOnly: true"""

    tolerations_block = """      tolerations:
      - effect: PreferNoSchedule
        key: nvidia.com/gpu
        operator: Exists
      - effect: NoSchedule
        key: nvidia.com/gpu
        operator: Exists
      - effect: NoSchedule
        key: cloud.google.com/gke-spot
        operator: Exists
"""

    if role == "combine":
        role_bootstrap = f"""            export HOME=/tmp
            export XDG_CACHE_HOME=/tmp/.cache
            mkdir -p /tmp/.cache
            PY_BIN="/workspace/users/algomez/barista/.pixi/envs/default/bin/python"
            if [ ! -x "$PY_BIN" ]; then
                PY_BIN="$(command -v python3 2>/dev/null || true)"
            fi
            if [ -r "{WORKDIR}/software/combine/apptainer_env.sh" ]; then
                source "{WORKDIR}/software/combine/apptainer_env.sh" 2>/dev/null || true
            elif [ -r /srv/apptainer_env.sh ]; then
                source /srv/apptainer_env.sh 2>/dev/null || true
            fi"""
    else:
        role_bootstrap = f"""            export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
            export NAUTILUS_WORKERS={req_cpu}
            PY_BIN=""
            for cand in /opt/conda/envs/hep/bin/python /opt/conda/bin/python "$(command -v python3 2>/dev/null || true)"; do
                if [ -n "$cand" ] && [ -x "$cand" ]; then
                    PY_BIN="$cand"
                    break
                fi
            done
            if [ -n "$PY_BIN" ] && ! "$PY_BIN" -c "import snakemake" >/dev/null 2>&1; then
                "$PY_BIN" -m pip install --no-cache-dir --quiet snakemake==9.27.0 2>/dev/null || true
            fi
            if [ -n "$PY_BIN" ]; then
                mkdir -p /opt/conda/envs/snakemake/bin 2>/dev/null || true
                ln -sf "$PY_BIN" /opt/conda/envs/snakemake/bin/python3.14 2>/dev/null || true
                ln -sf "$PY_BIN" /opt/conda/envs/snakemake/bin/python3 2>/dev/null || true
            fi"""

    job_ttl = str(config.get("k8s_job_ttl") or os.environ.get("NAUTILUS_JOB_TTL") or "").strip()
    ttl_block = f"  ttlSecondsAfterFinished: {int(job_ttl)}\n" if job_ttl.isdigit() else ""

    manifest = f"""apiVersion: batch/v1
kind: Job
metadata:
  name: {job_name}
  namespace: {NAMESPACE}{labels_section}
spec:
  backoffLimit: 0
{ttl_block}  template:{template_labels_section}
    spec:
      restartPolicy: Never
{tolerations_block}{affinity_block}      containers:
      - name: worker
        image: {pod_image}
        imagePullPolicy: Always
        workingDir: {WORKDIR}
        command: ["bash", "-c"]
        args:
          - |
            set -e
            source /entrypoint.sh 2>/dev/null || true
            if [ -d /usr/local/nvidia/bin ]; then
                export PATH="/usr/local/nvidia/bin:$PATH"
            fi
            if [ -d /usr/local/nvidia/lib64 ]; then
                export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:${{LD_LIBRARY_PATH:-}}"
            fi
            if [ "{role}" = "combine" ]; then
                export PYTHONPATH={WORKDIR}:${{PYTHONPATH:-}}
            else
                export PYTHONPATH=/workspace/shared/lib/python3.11/site-packages:{WORKDIR}:${{PYTHONPATH:-}}
            fi
            if [ -d "{WORKDIR}/CoReNet/src/corenet" ]; then
                export PYTHONPATH="{WORKDIR}/CoReNet/src:${{PYTHONPATH}}"
            elif [ -f "{WORKDIR}/software/corenet_ref.txt" ]; then
                _cn_ref=$(tr -d '[:space:]' < "{WORKDIR}/software/corenet_ref.txt")
                if [ -n "$_cn_ref" ] && [ -d "{WORKDIR}/.corenet/${{_cn_ref}}/src/corenet" ]; then
                    export PYTHONPATH="{WORKDIR}/.corenet/${{_cn_ref}}/src:${{PYTHONPATH}}"
                fi
            fi
            if [ -r "{WORKDIR}/proxy/x509_proxy" ] && [ -s "{WORKDIR}/proxy/x509_proxy" ]; then
                install -m 600 "{WORKDIR}/proxy/x509_proxy" /tmp/x509_proxy
                export X509_USER_PROXY=/tmp/x509_proxy
            elif [ -s "{WORKDIR}/proxy/x509_proxy" ]; then
                export X509_USER_PROXY={WORKDIR}/proxy/x509_proxy
            fi
            if [ -d /cvmfs/cms.cern.ch/grid/etc/grid-security/certificates ]; then
                export X509_CERT_DIR=/cvmfs/cms.cern.ch/grid/etc/grid-security/certificates
            elif [ -d /cvmfs/grid.cern.ch/etc/grid-security/certificates ]; then
                export X509_CERT_DIR=/cvmfs/grid.cern.ch/etc/grid-security/certificates
            elif [ -d /workspace/shared/certificates ]; then
                export X509_CERT_DIR=/workspace/shared/certificates
            elif [ -d /opt/conda/envs/hep/etc/grid-security/certificates ]; then
                export X509_CERT_DIR=/opt/conda/envs/hep/etc/grid-security/certificates
            fi
            if [ ! -d /etc/grid-security/certificates ] && [ -n "$X509_CERT_DIR" ]; then
                mkdir -p /etc/grid-security && ln -sfn "$X509_CERT_DIR" /etc/grid-security/certificates 2>/dev/null || true
            fi
            export CLASSIFIER_CONFIG_PATHS=coffea4bees
            cd {WORKDIR}
{role_bootstrap}
            echo "{b64_script}" | base64 -d > /tmp/jobscript.sh
            if [ -n "$PY_BIN" ]; then
                sed -i "s|/opt/conda/envs/snakemake/bin/python[0-9.]*|$PY_BIN|g" /tmp/jobscript.sh 2>/dev/null || true
            fi
            if [ "{role}" = "combine" ]; then
                sed -i "s|/root/.cache|/tmp/.cache|g" /tmp/jobscript.sh 2>/dev/null || true
            fi
            exec bash /tmp/jobscript.sh
        resources:
          limits:
            {gpu_limits}
          requests:
            {gpu_requests}
        volumeMounts:
        - mountPath: /workspace
          name: ceph-storage
        - mountPath: /dev/shm
          name: dshm{cvmfs_mount_block}
      volumes:
      - name: ceph-storage
        persistentVolumeClaim:
          claimName: {STORAGE_CLAIM}
      - name: dshm
        emptyDir:
          medium: Memory{cvmfs_vol_block}
"""
    return manifest


def main():
    jobscript = sys.argv[-1]
    props = read_job_properties(jobscript)
    rule = props.get("rule", "unknown")
    jobid = props.get("jobid", 0)
    resources = props.get("resources", {}) or {}
    config = props.get("config", {}) or {}

    # If this is not a GPU rule, execute locally
    if not should_submit(rule, resources, config):
        print(f"[nautilus_submit] running rule '{rule}' locally", file=sys.stderr)
        res = subprocess.run(["/bin/bash", jobscript], stdout=sys.stderr)
        print(f"local_job_{rule}_{jobid}")
        sys.exit(res.returncode)

    gpu_needed_rules = {
        "train",
        "bkg_syst_C_2_train",
    }
    if any(k in resources for k in ("request_gpus", "gpus", "gpu")):
        gpus = max(n_gpus(resources), 0)
    elif rule in gpu_needed_rules:
        gpus = 1
    else:
        gpus = 0
    threads = props.get("threads", 1)
    cpus = int(resources.get("cpu", resources.get("cpus_per_task", threads)))
    default_mem = 24000 if "train" in rule.lower() else 8000
    mem_mb = int(resources.get("mem_mb", default_mem))
    mem_gb = max(4, (mem_mb + 1023) // 1024)

    os.makedirs(LOG_DIR, exist_ok=True)

    roast_id = os.environ.get("ROAST_ID") or config.get("roast_id", "")
    roast_step = os.environ.get("ROAST_STEP", "")

    # Sanitize job name for Kubernetes (RFC 1123, max 63 characters)
    clean_rule = re.sub(r"[^a-z0-9-]", "-", rule.lower())[:20].strip("-")
    uid = uuid.uuid4().hex[:6]
    if roast_id:
        roast_hash = hashlib.sha256(roast_id.encode("utf-8")).hexdigest()[:6]
        job_name = f"smk-{roast_hash}-{clean_rule}-{jobid}-{uid}"
    else:
        job_name = f"smk-{clean_rule}-{jobid}-{uid}"

    with open(jobscript, "r") as f:
        jobscript_content = f.read()

    labels = {}
    if roast_id:
        # RFC 1123 / Kubernetes label value must be at most 63 chars
        labels["roast"] = roast_id if len(roast_id) <= 63 else f"{roast_id[:50]}-{hashlib.sha256(roast_id.encode()).hexdigest()[:12]}"
    if roast_step:
        labels["step"] = roast_step
    labels["rule"] = clean_rule
    labels["app"] = "roast-worker"

    container_img = props.get("container_img", "") or ""
    role = select_pod_role(rule, resources=resources, config=config, container_img=container_img)
    labels["role"] = role

    if role == "combine":
        # combine-container runs as non-root (uid 1000); ensure orchestrator-created
        # output/log directories and existing files are writable by the worker pod.
        chmod_targets = set()
        for p in list(props.get("output", []) or []) + list(props.get("log", []) or []):
            p_str = str(p).strip()
            if not p_str:
                continue
            d = os.path.dirname(p_str)
            if d:
                os.makedirs(d, exist_ok=True)
                chmod_targets.add(d)
                parent = os.path.dirname(d)
                if parent and parent not in (".", "/", "output"):
                    chmod_targets.add(parent)
            if os.path.exists(p_str):
                chmod_targets.add(p_str)
        for target in sorted(chmod_targets):
            subprocess.run(["chmod", "-R", "a+rwX", target], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(".snakemake"):
            subprocess.run(["chmod", "-R", "a+rwX", ".snakemake"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    manifest_yaml = build_k8s_job_yaml(
        job_name, jobscript_content, gpus=gpus, cpus=cpus, mem_gb=mem_gb, labels=labels, rule=rule,
        config=config, resources=resources, role=role, container_img=container_img,
    )
    manifest_path = os.path.join(LOG_DIR, f"{job_name}.yaml")

    with open(manifest_path, "w") as f:
        f.write(manifest_yaml)

    env = os.environ.copy()
    if not CONTEXT and os.path.exists("/var/run/secrets/kubernetes.io/serviceaccount/token"):
        env.pop("KUBECONFIG", None)
    try:
        subprocess.run(
            kubectl_cmd("apply", "--validate=false", "-f", manifest_path),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        print(
            f"[nautilus_submit] kubectl apply failed ({e.returncode}):\n{e.stderr.decode()}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"[nautilus_submit] rule '{rule}' job {jobid} -> NRP Nautilus Job '{job_name}' ({gpus} GPU)",
        file=sys.stderr,
    )
    # Output job ID for Snakemake
    print(job_name)


if __name__ == "__main__":
    main()
