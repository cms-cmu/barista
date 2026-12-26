#!/usr/bin/env python3
"""roast -- reproducible production runs of barista Snakemake workflows.

A *roast* is one production batch: a pinned barista sha, a pinned coffea4bees
sha, a captured workflow config, and an ordered list of steps (Snakemake
invocations) each bound to a host.  Every roast gets its own isolated git
checkout on each host, outside the mutagen-synced development trees, so the
code that produced a result is exactly the code recorded in its manifest.

Results are published to the owner's CERNBox www area and catalogued in the
barista GitLab Pages site ("cupping notes", docs/prod/).

Typical session (from the barista root on your laptop):

    roast init                                   # once: ~/.config/roast/config.json
    roast proxy                                  # voms-proxy-init on cmslpc (weekly), copied to the other hosts;
                                                 # --check to see time left, --push to only copy
    roast new --config coffea4bees/workflows/config/HH4b_Run2.yml --phases B,C,D,F
    roast checkout <id>                          # isolated trees on cmslpc + falcon
    roast submit   <id> --step B --dry-run       # plan only
    roast submit   <id> --step B --test          # small local slice
    roast submit   <id> --step B                 # the real thing, tmux window on cmslpc
    roast status   <id>  |  roast attach <id>
    roast submit   <id> --step C                 # after B is done, on falcon
    roast resume   <id> --step C                 # after a dead driver: --unlock + --rerun-incomplete
    roast publish  <id>                          # CERNBox + docs/prod/<id>.md + index
    roast ls

CERN lxplus: `roast init --lxplus-user <you> --eos-path /eos/cms/store/...` and `roast new --lxplus`
put every phase on lxplus (HTCondor for the processors, HTCondor GPU jobs for the trainings).

Ids look like <label>_<YYYYMMDD>_<barista7>-<coffea4bees7>; any unique prefix works.

Stdlib only.  Manifests live in roasts/<id>/roast.json (commit them).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import fnmatch
import getpass
import hashlib
import html
import json
import time
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import importlib.util
import textwrap
from pathlib import Path

try:
    from src.tools import roast_synthesis
except ImportError:
    _syn_path = Path(__file__).resolve().parent / "roast_synthesis.py"
    _syn_spec = importlib.util.spec_from_file_location("roast_synthesis", _syn_path)
    assert _syn_spec and _syn_spec.loader
    roast_synthesis = importlib.util.module_from_spec(_syn_spec)
    _syn_spec.loader.exec_module(roast_synthesis)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOOL = "roast"
CONFIG_PATH = Path(os.environ.get("ROAST_CONFIG", "~/.config/roast/config.json")).expanduser()
TMUX_SESSION = "roast"
# Reuse one authenticated connection per host for the life of a command, and a minute beyond.
# roast makes several calls per roast -- step state, then EOS, then the deletion -- and a fresh
# handshake to cmslpc costs 2 to 4 seconds against 0.25 for a multiplexed one, so on a `clean
# --all` the handshakes were most of the wall clock.  ControlPath must stay under 104 bytes, so
# it uses %C, a fixed-length hash of the connection parameters.
def _ssh_control_dir() -> Path:
    """Where the multiplexing sockets go: ~/.ssh, unless the home directory is on AFS.

    AFS has no unix sockets ("unix_listener: cannot bind to path ...: Operation not permitted"),
    so with roast run from lxplus itself every ssh would fail outright. Use the per-user runtime
    directory there (node-local tmpfs), or /tmp/<user>.
    """
    home_ssh = Path("~/.ssh").expanduser()
    if not str(home_ssh.resolve() if home_ssh.exists() else home_ssh).startswith("/afs/"):
        return home_ssh
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) if runtime and os.access(runtime, os.W_OK) else Path(tempfile.gettempdir()) / getpass.getuser()
    return base / "roast-ssh"


SSH_CONTROL_DIR = _ssh_control_dir()


def ssh_opts(target: str = "") -> list[str]:
    """SSH command line options.

    Hosts like Bridges-2 use persistent 2FA master sockets managed by ssh-guardian
    or ~/.ssh/config. Overriding ControlPath breaks their existing authentication.
    For standard hosts (cmslpc, falcon), multiplexing into ~/.ssh/roast-cm-%C is enabled.

    CERN hosts (lxplus) authenticate with Kerberos, and the ticket has to be delegated: the roast
    lives on AFS, which a login without a forwarded ticket (hence without an AFS token) cannot
    read. The delegated ticket is also what keeps a running roast's credentials fresh (see
    _lxplus_refresh_script).
    """
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR"]
    if target and ("bridges2" in target or "psc.edu" in target or "delta" in target or "ncsa.illinois.edu" in target):
        return opts
    if target and target.split("@")[-1].endswith("cern.ch"):
        # accept-new: a roast is pinned to whichever lxplusNNN the alias handed out, a node this
        # machine has usually never talked to, and BatchMode cannot answer the host key question
        opts += ["-o", "GSSAPIAuthentication=yes", "-o", "GSSAPIDelegateCredentials=yes",
                 "-o", "StrictHostKeyChecking=accept-new"]
    return [*opts, "-o", "HostName=%h", "-o", "ControlMaster=auto", "-o", f"ControlPath={SSH_CONTROL_DIR}/roast-cm-%C",
            "-o", "ControlPersist=60"]


SSH_OPTS = ssh_opts()

# Fallback phase catalog: used when no workflow YAML registry is found.
FALLBACK_PHASES: dict[str, tuple[str, str]] = {
    "A": ("cmslpc", "coffea4bees/workflows/Snakefile_PhaseA.smk"),
    "B": ("cmslpc", "coffea4bees/workflows/Snakefile_PhaseB.smk"),
    "C": ("falcon", "coffea4bees/workflows/Snakefile_PhaseC.smk"),
    "C4": ("cmslpc", "coffea4bees/workflows/Snakefile_PhaseC_4_FvT_closure.smk"),
    "D": ("falcon", "coffea4bees/workflows/Snakefile_PhaseD.smk"),
    "F": ("cmslpc", "coffea4bees/workflows/Snakefile_PhaseF.smk"),
    "BKG_AB": ("cmslpc", "coffea4bees/workflows/Snakefile_bkg_syst_AB.smk"),
    "BKG_C":  ("falcon", "coffea4bees/workflows/Snakefile_bkg_syst_C.smk"),
    "BKG_C4": ("cmslpc", "coffea4bees/workflows/Snakefile_bkg_syst_C_4_closure.smk"),
    "BKG_F":  ("cmslpc", "coffea4bees/workflows/Snakefile_bkg_syst_F.smk"),
}
FALLBACK_PHASE_EXPANSIONS: dict[str, list[str]] = {
    "C": ["C", "C4"],
    "BKG_C": ["BKG_C", "BKG_C4"],
}
FALLBACK_WORKFLOWS: dict[str, list[str]] = {
    "nominal": ["B", "C", "D", "F"],
    "full": ["A", "B", "C", "D", "F"],
    "bkg_syst": ["BKG_C", "BKG_F"],
    "bkg_syst_full": ["BKG_AB", "BKG_C", "BKG_F"],
}

FALLBACK_DASHBOARDS: list[dict[str, Any]] = [
    {
        "match": "training_summary.html",
        "tag": "Phase C",
        "tag_bkg": "Stage C",
        "title": "FvT Training Summary",
        "title_bkg": "FvT Training Summary (16 Models)",
        "desc": "Model AUCs, loss curves, and training evaluation metrics",
        "desc_bkg": "Cross-sample AUCs, loss curves, and overtraining evaluation metrics",
    },
    {
        "match": "index.html",
        "path_contains": ["phasef_1_analysis/plots_", "phasef/plots_"],
        "path_excludes": ["plots_ttbar_mc_vs_d3", "plots_ttbar3b_mc_vs_d3", "bkg_syst"],
        "tag": "Phase F.1",
        "title": "Analysis & SvB Plots Gallery",
        "desc": "Final analysis distributions, SvB discriminants, and control kinematics",
    },
    {
        "match": "gallery.html",
        "path_contains": ["bkg_syst_f_1_analysis/plots"],
        "tag": "Stage F.1",
        "title": "Analysis & SvB Plots Gallery",
        "desc": "Final analysis distributions, SvB discriminants, and control kinematics",
    },
    {
        "match": "closure_summary.html",
        "tag": "Stage F.2",
        "title": "Two-Stage Closure Summary (SvB_MA)",
        "desc": "Master closure verdict dashboard with interactive SR/SB toggle (SvB_MA)",
    },
    {
        "match": "summary_SvB.html",
        "tag": "Stage F.2",
        "title": "Two-Stage Closure Summary (SvB)",
        "desc": "Two-stage closure verdict dashboard with interactive SR/SB toggle (SvB)",
    },
    {
        "match": "summary.html",
        "path_contains": "bkg_syst_F_4_stats_mixeddata",
        "path_excludes": "rebin",
        "tag": "Stage F.4",
        "title": "MixedData Unblinded Stats Summary",
        "desc": "Statistical inference & limits on unblinded mixed data",
    },
    {
        "match": "summary.html",
        "path_contains": "bkg_syst_F_3_stats",
        "path_excludes": "rebin",
        "tag": "Stage F.3",
        "title": "Standard Stats Summary",
        "desc": "Master multi-rebin statistical inference on standard dataset",
    },
    {
        "match": "summary.html",
        "path_contains": ["phasef_2", "phasef", "stat_analysis"],
        "path_excludes": ["bkg_syst", "rebin"],
        "tag": "Phase F.2",
        "title": "Statistical Analysis Summary",
        "desc": "Expected limits, significance, and likelihood scan overview",
    },
    {
        "match": "hist_crosscheck*.html",
        "tag": "Phase F.1",
        "tag_bkg": "Stage F.1",
        "title": "Histogram Cross-Check (F vs C.4)",
        "desc": "Direct validation that selJets.n and m4j (v4j.mass) match Phase C.4",
        "desc_bkg": "Direct validation that selJets.n and m4j (v4j.mass) match Stage C.4",
    },
]

FALLBACK_STAGES: list[dict[str, Any]] = [
    {
        "id": "stage_f",
        "title": "📊 Stage F — Statistical Inference & Closure",
        "patterns": ["bkg_syst_f", "phasef", "closure_summary", "summary_svb", "stat_analysis"],
        "badge_cls": "chip-accent",
    },
    {
        "id": "stage_d",
        "title": "🧠 Stage D — SvB Classifier",
        "patterns": ["phased", "svb_", "v3_svb"],
        "badge_cls": "chip-neutral",
    },
    {
        "id": "stage_c",
        "title": "🎯 Stage C — FvT Classifier & Closure",
        "patterns": ["bkg_syst_c", "phasec", "fvt_closure", "fvt"],
        "badge_cls": "chip-neutral",
    },
    {
        "id": "stage_b",
        "title": "📈 Stage B — JCM Computation & Validation",
        "patterns": ["bkg_syst_b", "phaseb", "computejcm", "test_v0_closure"],
        "badge_cls": "chip-neutral",
    },
    {
        "id": "stage_a",
        "title": "📁 Stage A — Subsamples & PicoAOD Validation",
        "patterns": ["bkg_syst_a", "phasea", "process_subsamples", "skimmer"],
        "badge_cls": "chip-neutral",
    },
]

DEFAULT_WORKFLOW_REGISTRY = "coffea4bees/workflows/workflows.yml"

# Module-level registries; updated after ROOT resolution below.
PHASES: dict[str, tuple[str, str]] = dict(FALLBACK_PHASES)
PHASE_EXPANSIONS: dict[str, list[str]] = dict(FALLBACK_PHASE_EXPANSIONS)
WORKFLOWS: dict[str, list[str]] = dict(FALLBACK_WORKFLOWS)
DASHBOARDS: list[dict[str, Any]] = list(FALLBACK_DASHBOARDS)
STAGES: list[dict[str, Any]] = list(FALLBACK_STAGES)
PUBLISH_EXTRA: dict[str, list[str]] = {"exclude": ["*/classifier_inputs/classifier_inputs_dataset_*"], "include": []}
ARCHIVE_EXTRA: dict[str, list[str]] = {
    "exclude": [
        "*/classifier_inputs/classifier_inputs_dataset_*",
        "*paramFit*", "*initialFit*", "*gof_toys*",
        "*likelihood_scan_chunk*", "*likelihood_scan_snapshot*",
        "*higgsCombine*", "*fitDiagnostics*", "*FitDiagnostics*", "*diffNuisances*",
    ],
    "include": [],
}
FALLBACK_PUBLISH_EXTRA = dict(PUBLISH_EXTRA)
FALLBACK_ARCHIVE_EXTRA = dict(ARCHIVE_EXTRA)

# What `publish` ships to CERNBox: small, human-readable artefacts.  Override any key under
# "publish" in ~/.config/roast/config.json, or per roast under "publish" in roast.json.
# include: filename globs (find -name); exclude: path globs (find -path, relative to the checkout).
PUBLISH_DEFAULTS = {
    "include": ["*.pdf", "*.png", "*.svg", "*.html", "*.yml", "*.yaml", "*.json", "*.txt", "*.log", "*.md", "*.csv", "*.tex"],
    # per-job logs under output/ stay on the host; the step log logs/<step>.log always ships
    "exclude": ["*_test", "*_test/*", "*dask-report*", "*/performance", "*/performance/*",
                "output/*/logs", "output/*/logs/*", "output/*/*/logs", "output/*/*/logs/*"],
    "max_mb": 50,
}
# What `archive` ships to FNAL EOS (heavy, machine-readable products).  Same override mechanism ("archive" key).
ARCHIVE_DEFAULTS = {
    "include": ["*.coffea", "*.root", "*.yml", "*.yaml", "*.json", "*.pkl"],
    # merged products only: no per-dataset singlefiles or intermediate combine fit outputs
    "exclude": [
        "*_test", "*_test/*", "*dask-report*", "*/performance", "*/performance/*",
        "*/singlefiles", "*/singlefiles/*",
        "output/*/logs", "output/*/logs/*", "output/*/*/logs", "output/*/*/logs/*",
        "*paramFit*", "*initialFit*", "*gof_toys*",
        "*likelihood_scan_chunk*", "*likelihood_scan_snapshot*",
        "*higgsCombine*", "*fitDiagnostics*", "*FitDiagnostics*", "*diffNuisances*",
    ],
    "max_mb": 0,   # 0 = no limit
}

DEFAULT_CONFIG = {
    "hosts": {
        "cmslpc": {
            "ssh": "<user>@cmslpc-el9.fnal.gov",
            "prod_root": "~/nobackup/{analysis}/prod",
            "reference": "~/nobackup/{analysis}/Run3/barista",
            "cores": 8,
        },
        "falcon": {
            "ssh": "<user>@falcon.phys.cmu.edu",
            "prod_root": "~/work/prod",
            "reference": "~/work/barista",
            "cores": 4,
        },
        "lxplus": {
            # the lxplus.cern.ch alias is round-robin: each roast remembers the node it landed on
            "ssh": "<user>@lxplus.cern.ch",
            "prod_root": "/afs/cern.ch/work/<x>/<user>/{analysis}/prod",
            "reference": "/afs/cern.ch/work/<x>/<user>/barista",
            "cores": 8,
            # exported by every step's launcher. AFS home quota: keep the snakemake and pixi caches
            # off $HOME. BARISTA_LXPLUS_SITE: the interim dask_lxplus of `run_container lxplus-setup`
            # (made once in the reference tree; a fresh roast checkout has no .lxplus_site of its own).
            "env": {
                "XDG_CACHE_HOME": "/tmp/$USER/xdg_cache",
                "PIXI_CACHE_DIR": "/tmp/$USER/pixi_cache",
                "BARISTA_LXPLUS_SITE": "/afs/cern.ch/work/<x>/<user>/barista/.lxplus_site",
            },
        },
        "bridges2": {
            "ssh": "<user>@bridges2.psc.edu",
            "prod_root": "/ocean/projects/phy260026p/<user>/{analysis}/prod",
            "reference": "/ocean/projects/phy260026p/<user>/{analysis}/barista",
            "cores": 16,
        },
        "delta": {
            "ssh": "<user>@delta",
            "prod_root": "/projects/bjsv/<user>/workingArea/{analysis}/prod",
            "reference": "/projects/bjsv/<user>/workingArea/HH4b/barista",
            "cores": 16,
        },
        "nautilus": {
            "namespace": "cms-cmu",
            "user": "<user>",
            "prod_root": "/workspace/users/<user>/prod",
            "reference": "/workspace/users/<user>/barista",
            "cores": 16,
        },
        "gcp": {
            "context": "gke_access-phy260193-607959_us-central1-b_barista-gke",
            "namespace": "cms-cmu",
            "user": "<user>",
            "prod_root": "/workspace/users/<user>/prod",
            "reference": "/workspace/users/<user>/barista",
            "profile": "software/snakemake/profiles/gcp",
            "image": "us-central1-docker.pkg.dev/access-phy260193-607959/barista/barista:classifier_latest",
            "enable_cvmfs": False,
            "eval_mem_gb": 36,
            "cores": 16,
        },
    },
    "cernbox": {
        "eos_path": "/eos/user/<x>/<user>/www/{analysis}/prod",
        "url": "https://<user>.web.cern.ch/<user>/{analysis}/prod",
        "analyses": {
            "HH4b": {
                "eos_path": "/eos/user/<x>/<user>/www/HH4b/prod",
                "url": "https://<user>.web.cern.ch/<user>/HH4b/prod",
            },
            "ttHbb": {
                "eos_path": "/eos/user/<x>/<user>/www/ttHbb/prod",
                "url": "https://<user>.web.cern.ch/<user>/ttHbb/prod",
            },
            "HH4b_lowpt": {
                "eos_path": "/eos/user/<x>/<user>/www/HH4b_lowpt/prod",
                "url": "https://<user>.web.cern.ch/<user>/HH4b_lowpt/prod",
            },
        },
    },
    "owner": "<your name>",
    "eos": {"url": "root://cmseos.fnal.gov", "path": "/store/user/<lpc_user>/{analysis}_prod"},
    "publish": PUBLISH_DEFAULTS,
    "archive": ARCHIVE_DEFAULTS,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def die(msg: str, code: int = 1) -> None:
    print(f"{TOOL}: {msg}", file=sys.stderr)
    sys.exit(code)


def info(msg: str) -> None:
    print(f"\033[1;34m[{TOOL}]\033[0m {msg}", file=sys.stderr)


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sh(cmd, cwd=None, check=True, capture=True, input=None) -> subprocess.CompletedProcess:
    if isinstance(cmd, str):
        cmd = shlex.split(cmd)
    # errors="replace": remote logs carry progress bars and box drawing, and any tool on the
    # far side may hand us a partial character.  Status must survive that.
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, errors="replace", input=input,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None)


def repo_root() -> Path:
    """Barista root: walk up from cwd looking for run_container."""
    p = Path.cwd()
    for cand in [p, *p.parents]:
        if (cand / "run_container").exists() and (cand / "coffea4bees").exists():
            return cand
    here = Path(__file__).resolve().parent.parent.parent
    if (here / "run_container").exists():
        return here
    die("not inside a barista checkout (no run_container found)")


ROOT = repo_root()
ROASTS = ROOT / "roasts"
DOCS_PROD = ROOT / "docs" / "prod"


def _read_yaml_file(path: Path, required: bool = True) -> dict:
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            if required:
                die(f"PyYAML is required to parse {path}. Please install pyyaml or run in the project environment.")
            return {}
    except Exception as e:
        if required:
            die(f"failed to read workflow definition from {path}: {e}")
        return {}


def _parse_workflow_dict(
    raw: dict, base_dir: Path | None = None
) -> dict[str, Any]:
    """Parse a workflow registry dictionary into phases, expansions, workflows, dashboards, stages."""
    phases: dict[str, tuple[str, str]] = {}
    expansions: dict[str, list[str]] = {}
    workflows: dict[str, list[str]] = {}
    dashboards: list[dict[str, Any]] = []
    stages: list[dict[str, Any]] = []
    publish_extra: dict[str, list[str]] = {"exclude": [], "include": []}
    archive_extra: dict[str, list[str]] = {"exclude": [], "include": []}

    # 1. Parse phases
    raw_phases = raw.get("phases", {})
    if isinstance(raw_phases, dict):
        for name, spec in raw_phases.items():
            name_str = str(name)
            if isinstance(spec, (list, tuple)) and len(spec) >= 2:
                host, smk = str(spec[0]), str(spec[1])
            elif isinstance(spec, dict):
                host = str(spec.get("host", "cmslpc"))
                smk = str(spec.get("snakefile", ""))
                if "expands" in spec:
                    exp = spec["expands"]
                    expansions[name_str] = [str(x) for x in exp] if isinstance(exp, list) else [str(exp)]
            else:
                continue

            # Resolve snakefile path relative to base_dir or ROOT if needed
            if smk and not (ROOT / smk).exists() and base_dir:
                cand = base_dir / smk
                if (ROOT / cand).exists():
                    smk = str(cand)
                elif cand.exists():
                    try:
                        smk = str(cand.relative_to(ROOT))
                    except ValueError:
                        smk = str(cand)

            phases[name_str] = (host, smk)

    # 2. Parse top-level expansions (if any)
    raw_exp = raw.get("expansions", {})
    if isinstance(raw_exp, dict):
        for k, v in raw_exp.items():
            expansions[str(k)] = [str(x) for x in v] if isinstance(v, list) else [str(v)]

    # 3. Parse workflows
    raw_wfs = raw.get("workflows", {})
    if isinstance(raw_wfs, dict):
        for w_name, w_spec in raw_wfs.items():
            if isinstance(w_spec, dict) and "phases" in w_spec:
                phs = w_spec["phases"]
                workflows[str(w_name)] = [str(x) for x in phs] if isinstance(phs, list) else [str(phs)]
            elif isinstance(w_spec, list):
                workflows[str(w_name)] = [str(x) for x in w_spec]

    # 4. Parse dashboards
    if "dashboards" in raw and isinstance(raw["dashboards"], list):
        dashboards = [d for d in raw["dashboards"] if isinstance(d, dict)]

    # 5. Parse stages
    if "stages" in raw and isinstance(raw["stages"], list):
        stages = [s for s in raw["stages"] if isinstance(s, dict)]

    # 6. Parse publish / archive extra rules
    if "publish" in raw and isinstance(raw["publish"], dict):
        publish_extra["exclude"] = list(raw["publish"].get("exclude") or [])
        publish_extra["include"] = list(raw["publish"].get("include") or [])
    if "archive" in raw and isinstance(raw["archive"], dict):
        archive_extra["exclude"] = list(raw["archive"].get("exclude") or [])
        archive_extra["include"] = list(raw["archive"].get("include") or [])

    return {
        "phases": phases,
        "expansions": expansions,
        "workflows": workflows,
        "dashboards": dashboards,
        "stages": stages,
        "publish": publish_extra,
        "archive": archive_extra,
    }


def load_workflow_registry(
    config_src: Path | str | None = None,
    workflow_file: Path | str | None = None,
) -> tuple[dict[str, tuple[str, str]], dict[str, list[str]], dict[str, list[str]]]:
    """Load workflow phases, expansions, dashboards, and stages from YAML.

    Priority:
    1. workflow_file argument (if provided)
    2. 'workflow_file' key in config_src (if present)
    3. Standard repository workflow files (e.g. coffea4bees/workflows/workflows.yml)
    4. Inline 'phases:' or 'workflows:' blocks in config_src
    5. Fallback built-in dictionary
    """
    global DASHBOARDS, STAGES, PUBLISH_EXTRA, ARCHIVE_EXTRA

    all_phases = dict(FALLBACK_PHASES)
    all_expansions = dict(FALLBACK_PHASE_EXPANSIONS)
    all_workflows = dict(FALLBACK_WORKFLOWS)
    all_dashboards = list(FALLBACK_DASHBOARDS)
    all_stages = list(FALLBACK_STAGES)
    all_publish_extra = {"exclude": list(FALLBACK_PUBLISH_EXTRA.get("exclude", [])), "include": list(FALLBACK_PUBLISH_EXTRA.get("include", []))}
    all_archive_extra = {"exclude": list(FALLBACK_ARCHIVE_EXTRA.get("exclude", [])), "include": list(FALLBACK_ARCHIVE_EXTRA.get("include", []))}

    candidates: list[Path] = []
    if workflow_file:
        candidates.append(Path(workflow_file).expanduser())

    raw_cfg = {}
    if config_src:
        cpath = Path(config_src)
        if cpath.exists():
            try:
                import yaml
                raw_cfg = yaml.safe_load(cpath.read_text()) or {}
                if isinstance(raw_cfg, dict) and "workflow_file" in raw_cfg:
                    candidates.append(Path(raw_cfg["workflow_file"]).expanduser())
            except Exception:
                pass

    candidates.extend([
        ROOT / DEFAULT_WORKFLOW_REGISTRY,
        ROOT / "coffea4bees/workflows/workflows.yaml",
        ROOT / "workflows/workflows.yml",
        ROOT / "workflows/workflows.yaml",
    ])

    found_file = None
    for cand in candidates:
        if cand.is_file():
            found_file = cand
            break
        elif (ROOT / cand).is_file():
            found_file = ROOT / cand
            break

    if found_file:
        parsed = _parse_workflow_dict(
            _read_yaml_file(found_file, required=bool(workflow_file)),
            base_dir=found_file.parent,
        )
        if parsed.get("phases"):
            all_phases = parsed["phases"]
        all_expansions.update(parsed.get("expansions", {}))
        all_workflows.update(parsed.get("workflows", {}))
        if parsed.get("dashboards"):
            all_dashboards = parsed["dashboards"]
        if parsed.get("stages"):
            all_stages = parsed["stages"]
        if parsed.get("publish"):
            for e in parsed["publish"].get("exclude", []):
                if e not in all_publish_extra["exclude"]:
                    all_publish_extra["exclude"].append(e)
            for i in parsed["publish"].get("include", []):
                if i not in all_publish_extra["include"]:
                    all_publish_extra["include"].append(i)
        if parsed.get("archive"):
            for e in parsed["archive"].get("exclude", []):
                if e not in all_archive_extra["exclude"]:
                    all_archive_extra["exclude"].append(e)
            for i in parsed["archive"].get("include", []):
                if i not in all_archive_extra["include"]:
                    all_archive_extra["include"].append(i)

    # If config_src defines inline custom phases or workflows, merge them
    if isinstance(raw_cfg, dict):
        if "phases" in raw_cfg and isinstance(raw_cfg["phases"], dict):
            cfg_p = _parse_workflow_dict({"phases": raw_cfg["phases"]})
            all_phases.update(cfg_p["phases"])
            all_expansions.update(cfg_p["expansions"])
            all_workflows.update(cfg_p["workflows"])
        if "workflows" in raw_cfg and isinstance(raw_cfg["workflows"], dict):
            cfg_w = _parse_workflow_dict({"workflows": raw_cfg["workflows"]})
            all_workflows.update(cfg_w["workflows"])
        if "dashboards" in raw_cfg and isinstance(raw_cfg["dashboards"], list):
            all_dashboards.extend(raw_cfg["dashboards"])

    DASHBOARDS = all_dashboards
    STAGES = all_stages
    PUBLISH_EXTRA = all_publish_extra
    ARCHIVE_EXTRA = all_archive_extra

    return all_phases, all_expansions, all_workflows


# Initialize module-level registries from repository
PHASES, PHASE_EXPANSIONS, WORKFLOWS = load_workflow_registry()

# Pages under docs/prod that are written by hand and committed, so the stale-page sweep in
# write_index() must leave them alone.  "index" is generated but always wanted; the rest are
# prose that lives next to the catalogue because colleagues reach it from the same nav.
HANDWRITTEN_PAGES = {"index", "using_roast"}

# A grid proxy on shared home.  /tmp is node-local on LPC and the login gateway is
# round-robin, so the proxy you just created is usually not on the node a given roast
# was pinned to; this copy is readable from all of them.
SHARED_PROXY = "$HOME/.roast/x509_proxy"

DOCS_SITE_FALLBACK = "https://barista.docs.cern.ch"


def docs_site() -> str:
    """Where the cupping notes are served, read from mkdocs.yml so there is one source of truth."""
    try:
        for line in (ROOT / "docs" / "mkdocs.yml").read_text().splitlines():
            if line.startswith("site_url:"):
                return line.split(":", 1)[1].strip().rstrip("/")
    except OSError:
        pass
    return DOCS_SITE_FALLBACK


def docs_page_url(rid: str) -> str:
    """The published cupping note for a roast.  Derived, not stored: mkdocs serves every page
    under docs/ at its own path, so the id is the address."""
    return f"{docs_site()}/prod/{rid}/"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        die(f"no config at {CONFIG_PATH}; run `{TOOL} init` and edit it")
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    for k in ("hosts", "cernbox"):
        if k not in cfg:
            die(f"config missing '{k}'")
    return cfg


K8S_HOSTS = ("nautilus", "gcp")
# Login pools behind a round-robin alias, with a shared filesystem and a central HTCondor: only
# the driver and its tmux window are node-bound, so a roast records the node it landed on.
GATEWAY_HOSTS = ("cmslpc", "lxplus")
# Hosts whose batch system is HTCondor (status shows the queue of the dask workers)
CONDOR_HOSTS = ("cmslpc", "lxplus")
# Hosts that can do the bookkeeping for a roast (EOS listings and deletions, grid proxy), in order
# of preference. cmslpc first: that is where it has always been done.
SERVICE_HOSTS = ("cmslpc", "lxplus")
# tmux server (socket name) the roast sessions of a host live in; default: the user's own server.
# lxplus kills everything in a login session when it ends (KillUserProcesses), the user's tmux
# server included, so roast keeps its own server there, started outside the login session.
TMUX_SOCKETS = {"lxplus": "roast"}


def _tmux(host: str = "") -> str:
    """The tmux command for the roast sessions on `host`."""
    sock = TMUX_SOCKETS.get(host)
    return f"tmux -L {sock}" if sock else "tmux"


def _host_is_set(cfg: dict, host: str) -> bool:
    """True if `host` is in the roast config with a real ssh target (not the <user> template)."""
    hc = (cfg.get("hosts") or {}).get(host) or {}
    return bool(hc.get("ssh")) and "<" not in hc["ssh"]


def _host_is_template(hc: dict) -> bool:
    """True for a host entry `roast init` wrote but nobody filled in (still <user>): a setup that
    only uses lxplus keeps the cmslpc and falcon templates, and must not try to reach them."""
    return any("<" in str(hc.get(k, "")) for k in ("ssh", "user"))


def service_host(cfg: dict, r: dict | None = None) -> str:
    """The host that answers for a roast's EOS areas and grid proxy.

    A host the roast is checked out on if there is one (its proxy/x509_proxy is the credential),
    else the first one configured. cmslpc is the fallback, as it was before lxplus existed.
    """
    checked_out = (r or {}).get("hosts") or {}
    for host in SERVICE_HOSTS:
        if host in checked_out:
            return host
    for host in SERVICE_HOSTS:
        if _host_is_set(cfg, host):
            return host
    return SERVICE_HOSTS[0]


def host_cfg(cfg: dict, host: str) -> dict:
    if host == "nautilus" and "nautilus" not in cfg.get("hosts", {}):
        user = getpass.getuser()
        return {
            "namespace": "cms-cmu",
            "user": user,
            "prod_root": f"/workspace/users/{user}/prod",
            "reference": f"/workspace/users/{user}/barista",
            "cores": 16,
        }
    if host == "gcp" and "gcp" not in cfg.get("hosts", {}):
        user = getpass.getuser()
        return {
            "context": "gke_access-phy260193-607959_us-central1-b_barista-gke",
            "namespace": "cms-cmu",
            "user": user,
            "prod_root": f"/workspace/users/{user}/prod",
            "reference": f"/workspace/users/{user}/barista",
            "profile": "software/snakemake/profiles/gcp",
            "image": "us-central1-docker.pkg.dev/access-phy260193-607959/barista/barista:classifier_latest",
            "enable_cvmfs": False,
            "eval_mem_gb": 36,
            "cores": 16,
        }
    if host == "bridges2" and "bridges2" not in cfg.get("hosts", {}):
        user = getpass.getuser()
        return {
            "ssh": f"{user}@bridges2.psc.edu",
            "prod_root": f"/ocean/projects/phy260026p/{user}/HH4b/prod",
            "reference": f"/ocean/projects/phy260026p/{user}/HH4b/barista",
            "cores": 16,
        }
    if host == "delta" and "delta" not in cfg.get("hosts", {}):
        user = getpass.getuser()
        return {
            "ssh": f"{user}@delta",
            "prod_root": f"/projects/bjsv/{user}/workingArea/HH4b/prod",
            "reference": f"/projects/bjsv/{user}/workingArea/HH4b/barista",
            "cores": 16,
        }
    try:
        return cfg["hosts"][host]
    except KeyError:
        hint = f"; add it with `{TOOL} init --lxplus-user <you> --force` or by hand" if host == "lxplus" else ""
        die(f"host '{host}' not in {CONFIG_PATH}{hint}")


def k8s_cmd(*args, context: str = "") -> list[str]:
    """Return kubectl command vector, using pixi if kubectl is not on host PATH."""
    if "KUBECONFIG" not in os.environ and (Path.home() / ".kube" / "config").exists():
        os.environ["KUBECONFIG"] = str(Path.home() / ".kube" / "config")
    base = ["kubectl"] if shutil.which("kubectl") else ["pixi", "run", "kubectl"]
    if context:
        base.extend(["--context", context])
    return [*base, *args]


def _k8s_job_name(r: dict, step: dict) -> str:
    """RFC 1123 compliant Kubernetes Job name."""
    h = hashlib.sha256(r["id"].encode()).hexdigest()[:6]
    raw = f"roast-{r['label'][:35]}-{h}-{step['name'][:10]}".lower()
    return re.sub(r"[^a-z0-9-]", "-", raw).strip("-")[:63]


def resolve_ssh(hc: dict) -> str:
    """Live ssh target for a host.  Optional 'host_file' (e.g. ~/.cmslpc-claude-host, maintained by
    cmslpc-failover) overrides the hostname so a dead pinned node can be swapped without editing config."""
    target = hc["ssh"]
    hf = hc.get("host_file")
    if hf and Path(hf).expanduser().exists():
        node = Path(hf).expanduser().read_text().strip()
        if node:
            user, _, hostname = target.rpartition("@")
            if "." not in node and "." in hostname:
                node = node + hostname[hostname.index("."):]
            target = f"{user}@{node}" if user else node
    return target


def roast_ssh(cfg: dict, r: dict, host: str) -> str:
    """The node to talk to for this roast.

    Only the driver process and its tmux window are node-bound; the filesystem is shared
    across LPC interactive nodes and HTCondor runs central schedds.  So the configured
    target may be the round-robin gateway, and `checkout` records whichever node it landed
    on.  Everything afterwards follows that record, because that is where the run lives.
    """
    node = (r.get("hosts", {}).get(host) or {}).get("ssh")
    return node or resolve_ssh(host_cfg(cfg, host))


def ssh_run(target: str, script: str, check=True, capture=True) -> subprocess.CompletedProcess:
    """Run a bash script on a host via stdin (no quoting games).

    When the target resolves to this node, run it directly instead.  The ssh loopback
    would otherwise demand a key in ~/.ssh/authorized_keys and an unlocked agent merely
    to open a shell on the machine we are already running on -- and every caller below
    (checkout, submit, status, clean) would fail without them.  That is why `roast
    checkout --host falcon` never worked when driven from falcon itself.
    """
    if _is_local(target):
        return sh(["bash", "-s"], check=check, capture=capture, input=script)
    return sh(["ssh", *ssh_opts(target), target, "bash -s"], check=check, capture=capture, input=script)


def _is_local(target: str) -> bool:
    """True when the SSH target is this node — avoids the SSH round-trip and its auth requirements."""
    host = target.split("@")[-1]
    try:
        local = socket.getfqdn()
        return host == local or host.split(".")[0] == local.split(".")[0]
    except Exception:
        return False


def _remote_path(target: str, path: str) -> str:
    """Address `path` on `target` for scp/rsync/git.

    A bare, ~-expanded local path when the target is this node: the `user@host:/path`
    form routes scp, rsync and git through the ssh transport, which on a loopback needs
    credentials that a purely local copy has no business requiring.
    """
    return os.path.expanduser(path) if _is_local(target) else f"{target}:{path}"


def _rsync_transport(target: str) -> list[str]:
    """`-e ssh ...` for a remote target, nothing for a local one (rsync ignores it there)."""
    return [] if _is_local(target) else ["-e", "ssh " + " ".join(ssh_opts(target))]


def _run(target: str, script: str, check=True, capture=True) -> subprocess.CompletedProcess:
    """Run a bash script locally if target is this node, otherwise via SSH.

    Kept for its existing callers; ssh_run now makes the same choice itself.
    """
    return ssh_run(target, script, check=check, capture=capture)


def scp_to(target: str, srcs: list[Path], dst: str) -> None:
    # -p: keep mtimes. The captured config.yml is an input of the workflows' create_*_config rules;
    # re-shipping it with a fresh mtime on every submit/resume made snakemake regenerate those
    # configs and rerun every processor job downstream of them.
    # On clusters without scp (e.g. PSC Bridges-2), stream a tar archive over ssh.
    if _is_local(target):
        dst_dir = Path(os.path.expanduser(dst))
        dst_dir.mkdir(parents=True, exist_ok=True)
        for s in srcs:
            shutil.copy2(s, dst_dir / s.name)  # copy2 keeps mtime, as scp -p does
        return
    if "bridges2" in target or "psc.edu" in target:
        import io
        import tarfile
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for s in srcs:
                tar.add(str(s), arcname=s.name)
        cmd = ["ssh", *ssh_opts(target), target, f"mkdir -p {rq(dst)} && tar -xf - -C {rq(dst)}"]
        subprocess.run(cmd, input=buf.getvalue(), check=True)
        return
    sh(["scp", "-q", "-p", *ssh_opts(target), *map(str, srcs), _remote_path(target, dst)])


def rq(path: str) -> str:
    """Quote a remote path for bash, letting a leading ~/ expand to $HOME."""
    if path.startswith("~/"):
        rest = path[2:].replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
        return f'"$HOME/{rest}"'
    return shlex.quote(path)


def git(args: str, cwd: Path) -> str:
    return sh(f"git {args}", cwd=cwd).stdout.strip()


def gitlab_web(origin: str) -> str:
    """ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git -> https://gitlab.cern.ch/cms-cmu/barista"""
    m = re.match(r"(?:ssh://)?(?:git@)?([^:/]+)(?::\d+)?[:/](.+?)(?:\.git)?$", origin)
    if not m:
        return origin
    return f"https://{m.group(1)}/{m.group(2)}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_layering_mod():
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import config_layering
    return config_layering


def _merge_config(base: dict, over: dict) -> dict:
    """Delegate dict + module-keyed list merge to `src/tools/config_layering.py`."""
    return _config_layering_mod().merge_config(base, over)


def _load_layered_config(path: Path, seen: tuple = ()) -> tuple[dict, list[dict]]:
    """Load a workflow config and the tree of `base:` configs under it (top-level and nested).
    Returns the merged dict and the bases, innermost first, as [{source, sha256}]."""
    cl = _config_layering_mod()
    try:
        merged, chain = cl.resolve_layered_config(path, ROOT, seen=seen)
    except ImportError as e:
        die(f"{path}: PyYAML is required to load layered configs ({e})")
    except (FileNotFoundError, ValueError) as e:
        die(str(e))
    return merged, [{"source": b["source"], "sha256": b["sha256"]} for b in chain]


def _norm_url(url: str) -> str:
    """Compare EOS URLs by path: `root://host//store/x` and `root://host/store/x/` are one place."""
    return re.sub(r"(?<!:)/{2,}", "/", url.split("@@", 1)[0]).rstrip("/")


def eos_area(cfg: dict, analysis: str) -> str:
    """The configured EOS area (eos.path) of an analysis, as an absolute path without a trailing
    slash; "" if it is unset or still a template.

    One place for the substitution: `roast init` writes the path with an {analysis} placeholder,
    and the workflow ({eos_prod}), the archive, an upstream's namespace and `rm` must all mean
    the same directory. (Used raw, archive and rm addressed a directory literally named
    "{analysis}_prod".)
    """
    eos = cfg.get("eos") or {}
    path = eos.get("path") or ""
    if not path or "<" in path:
        return ""
    path = "/" + path.strip("/")
    if "{analysis}" in path:
        path = path.replace("{analysis}", analysis)
    elif analysis == "ttHbb" and "HH4b" in path:
        path = path.replace("HH4b", "ttHbb")
    elif analysis == "HH4b_lowpt" and "HH4b_prod" in path:
        path = path.replace("HH4b_prod", "HH4b_lowpt_prod")
    return path


def _roast_eos(cfg: dict, up: dict) -> str:
    """Where a roast's products live on EOS: its archive once archived, else the per-roast
    namespace (eos.path/<id>) that its jobs write into while it runs."""
    if up.get("archive", {}).get("eos"):
        return up["archive"]["eos"]
    eos = cfg.get("eos") or {}
    area = eos_area(cfg, up.get("analysis") or detect_analysis(up))
    if not area:
        die(f"upstream roast {up['id']} is not archived and eos.path is unset in {CONFIG_PATH}")
    return f"{eos.get('url', 'root://cmseos.fnal.gov')}/{area}/{up['id']}"


# {roast:<id>} -> that roast's EOS area; {roast:<id>:<key>} -> a value from its captured config
# (key `id`: the roast id itself). <id> may also be an alias from a mapping-form upstream_roasts.
# Same syntax as coffea4bees/workflows/helpers/common.smk, which resolves it at run time.
UPSTREAM_REF = re.compile(r"\{roast:([^}:]+)(?::([^}]+))?\}")


def upstream_aliases(upstream) -> dict:
    """`upstream_roasts` as {name: roast id}: a mapping gives short aliases, a str / list names
    the roasts by their own ids."""
    if isinstance(upstream, dict):
        return {str(k): str(v) for k, v in upstream.items()}
    ids = [upstream] if isinstance(upstream, str) else list(upstream or [])
    return {str(i): str(i) for i in ids}


def upstream_config_value(rid: str, key: str) -> str:
    """Top-level `key` of roast `rid`'s captured config, with its {roast_id} filled in."""
    if key == "id":
        return rid
    import yaml     # as in _load_layered_config: roast is otherwise stdlib
    captured = roast_dir(rid) / "config.yml"
    if not captured.exists():
        raise ValueError(f"{{roast:{rid}:{key}}}: no captured config {captured}")
    value = (yaml.safe_load(captured.read_text()) or {}).get(key)
    if not isinstance(value, str):
        raise ValueError(f"{{roast:{rid}:{key}}}: {captured} has no top-level string {key!r}")
    return value.replace("{roast_id}", rid)


def check_inputs(cfg: dict, wf: dict, analysis: str | None = None) -> dict | None:
    """Validate a workflow config's `inputs:` block: the products it reads from other roasts.

        inputs:
          upstream_roasts: [nominal_run3_...]      # str or list -- or {alias: id}
          FvT: root://.../HH4b_prod/nominal_run3_.../friend/FvT_nominal/result.json@@analysis.0.merged
          JCM: "{roast:<id or alias>}/{roast:<id or alias>:output_path}computeJCM/..."

    Every other value under `inputs` (nested allowed) must be a URL inside the EOS area of one of
    the named roasts, or null (an input of a `base:` config that this one drops). Otherwise a dependent roast can quietly read a hand-run product or another
    production's, and nothing downstream would notice. Returns the record kept in roast.json.
    """
    block = wf.get("inputs")
    if block is None:
        return None
    if not isinstance(block, dict):
        die("config `inputs:` must be a mapping")
    aliases = upstream_aliases(block.get("upstream_roasts"))
    if not aliases:
        die("config `inputs:` needs `upstream_roasts:` naming the roast(s) its URLs come from")
    ups = [load_roast(i) for i in aliases.values()]
    # name in the config -> the full id load_roast found (it also accepts a unique prefix)
    aliases = {name: up["id"] for name, up in zip(aliases, ups)}
    for up in ups:
        if not up.get("archive", {}).get("ok"):
            info(f"WARNING: upstream roast {up['id']} is not archived; its products may still change")
    areas = {up["id"]: _norm_url(_roast_eos(cfg, up)) for up in ups}
    # configs name the production area as {eos_prod} / {web_prod} (resolved at submit time):
    # expand them the same way before checking where an input lives
    placeholders = {f"{{{k}}}": v for k, v in user_paths(cfg, analysis=analysis).items()}

    refs, bad = {}, []
    def walk(node, key):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{key}.{k}" if key else k)
            return
        if node is None:
            # `key: null` in a layered config drops an input its base chain sets (`base:` merges
            # dicts recursively, so a key cannot be removed otherwise): nothing is read
            return
        if not isinstance(node, str):
            bad.append(f"{key}: not a URL ({node!r})")
            return
        if "{roast_id}" in node:
            bad.append(f"{key}: {{roast_id}} refers to this roast, not an upstream one")
            return
        resolved = node
        for ph, value in placeholders.items():
            resolved = resolved.replace(ph, value)
        # {roast:<id>} names an upstream roast's own area (the workflow resolves it through that
        # roast's manifest, helpers/common.smk); {roast:<id>:<key>} a top-level value of its
        # captured config, e.g. output_path. The id must be one of upstream_roasts.
        unknown = [name for name, _ in UPSTREAM_REF.findall(resolved)
                   if aliases.get(name, name) not in areas]
        if unknown:
            bad.append(f"{key}: {{roast:{unknown[0]}}} is not in upstream_roasts")
            return
        def sub(m):
            rid = aliases.get(m.group(1), m.group(1))
            return upstream_config_value(rid, m.group(2)) if m.group(2) else areas[rid]
        try:
            resolved = UPSTREAM_REF.sub(sub, resolved)
        except ValueError as e:
            bad.append(f"{key}: {e}")
            return
        url = _norm_url(resolved)
        owner = next((i for i, a in areas.items() if url == a or url.startswith(a + "/")), None)
        if owner is None:
            bad.append(f"{key}: {node} is not under any upstream roast ({', '.join(areas.values())})")
        else:
            refs[key] = {"url": node, "roast": owner}
    walk({k: v for k, v in block.items() if k != "upstream_roasts"}, "")
    if bad:
        die("config `inputs:` problems:\n  " + "\n  ".join(bad))
    return {"upstream": [{"id": up["id"], "barista": up["barista"]["sha"], "coffea4bees": up["coffea4bees"]["sha"],
                          "eos": _roast_eos(cfg, up), "archived": bool(up.get("archive", {}).get("ok"))}
                         for up in ups],
            "refs": refs}


def check_friend_wiring(steps: list[dict], wf: dict) -> None:
    """Preflight check: if a roast runs training/evaluation (Phase C/D) AND the analysis processor (Phase F),
    verify that analysis_config.config.friends overrides point to {roast_id} (or upstream {roast:...}).
    Otherwise Phase F silently falls back to static metadata friend trees, ignoring the newly trained models."""
    step_names = {s["name"] for s in steps}
    if "F" not in step_names:
        return
    if "C" not in step_names and "D" not in step_names:
        return

    ac = wf.get("analysis_config")
    if not isinstance(ac, dict):
        return
    ac_cfg = ac.get("config")
    if not isinstance(ac_cfg, dict):
        return
    friends = ac_cfg.get("friends") or {}

    bad = []
    if "C" in step_names and ac_cfg.get("apply_FvT"):
        fvt = str(friends.get("FvT") or "")
        if not ("{roast_id}" in fvt or "{roast:" in fvt):
            bad.append(
                "Phase C (FvT training) is in the roast and Phase F has apply_FvT: true, "
                "but `analysis_config.config.friends.FvT` does not reference {roast_id}.\n"
                f"    Current FvT friend: {friends.get('FvT', '<missing (falls back to friends_*.yml)>')}\n"
                "    Required: '{eos_prod}/{roast_id}/friend/FvT_.../result.json@@analysis.0.merged'"
            )
    if "D" in step_names and (ac_cfg.get("run_SvB") or ac_cfg.get("SvB_MA")):
        svb_ma = str(friends.get("SvB_MA") or "")
        svb = str(friends.get("SvB") or "")
        if not ("{roast_id}" in svb_ma or "{roast:" in svb_ma or "{roast_id}" in svb or "{roast:" in svb):
            bad.append(
                "Phase D (SvB evaluation) is in the roast and Phase F has run_SvB/SvB_MA enabled, "
                "but `analysis_config.config.friends.SvB_MA` does not reference {roast_id}.\n"
                f"    Current SvB_MA friend: {friends.get('SvB_MA', '<missing (falls back to friends_*.yml)>')}\n"
                "    Required: '{eos_prod}/{roast_id}/friend/SvB_MA_.../result.json@@analysis.0.merged'"
            )
    if bad:
        die("preflight friend tree check failed:\n  " + "\n  ".join(bad) +
            "\n  Phase F would silently use stale or external friend trees instead of this roast's outputs.")


def capture_config(src: Path, dest: Path) -> list[dict]:
    """Write the config a roast runs from.  A plain config is copied verbatim.  One with
    `base:` (top-level or nested, string or list) is merged recursively over its bases and
    the self-contained result is captured, so the roast never depends on base files changing
    later.  Returns the resolved bases."""
    if not re.search(r"^\s*base\s*:", src.read_text(), re.M):
        shutil.copy2(src, dest)
        return []
    try:
        import yaml
    except ImportError:
        die(f"{src} has a `base:` key; capturing a layered config needs PyYAML")
    merged, chain = _load_layered_config(src)
    if not chain:
        shutil.copy2(src, dest)
        return []
    header = (f"# Captured by `roast new`: {src} merged over "
              + " <- ".join(b["source"] for b in reversed(chain))
              + ".\n# Comments are not carried over; read the sources for them.\n")
    with open(dest, "w") as f:
        f.write(header)
        yaml.safe_dump(merged, f, sort_keys=False, default_flow_style=False, width=1000)
    return chain


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def roast_dir(rid: str) -> Path:
    return ROASTS / rid


def load_roast(rid: str) -> dict:
    p = roast_dir(rid) / "roast.json"
    if not p.exists():
        # allow unique prefix match
        matches = [d for d in ROASTS.glob(f"{rid}*") if (d / "roast.json").exists()] if ROASTS.exists() else []
        if len(matches) == 1:
            p = matches[0] / "roast.json"
        elif len(matches) > 1:
            die(f"ambiguous id '{rid}': " + ", ".join(m.name for m in matches))
        else:
            die(f"no roast '{rid}' (looked in {ROASTS})")
    with open(p) as f:
        return json.load(f)


def save_roast(r: dict) -> None:
    d = roast_dir(r["id"])
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "roast.json", "w") as f:
        json.dump(r, f, indent=2)
        f.write("\n")


def log_event(r: dict, event: str, **kw) -> None:
    r.setdefault("history", []).append({"ts": now(), "event": event, **kw})


def all_roasts() -> list[dict]:
    if not ROASTS.exists():
        return []
    out = []
    for p in sorted(ROASTS.glob("*/roast.json")):
        with open(p) as f:
            out.append(json.load(f))
    return out


def find_step(r: dict, name: str) -> dict:
    for s in r["steps"]:
        if s["name"] == name:
            return s
    cfg_src = roast_dir(r["id"]) / "config.yml" if (roast_dir(r["id"]) / "config.yml").exists() else None
    wf_phases, _, _ = load_workflow_registry(config_src=cfg_src, workflow_file=r.get("workflow_file"))
    if name in wf_phases:
        host, smk = wf_phases[name]
        s = {"name": name, "host": host, "snakefile": smk, "targets": "", "extra": ""}
        r["steps"].append(s)
        save_roast(r)
        return s
    die(f"no step '{name}' in roast {r['id']}; steps: " + ", ".join(s["name"] for s in r["steps"]))


def checkout_path(cfg: dict, r: dict, host: str) -> str:
    hc = host_cfg(cfg, host)
    prod_root = hc["prod_root"].rstrip("/")
    ana = r.get("analysis") or detect_analysis(r)
    if "{analysis}" in prod_root:
        prod_root = prod_root.replace("{analysis}", ana)
    elif ana != "HH4b" and "/HH4b/" in prod_root:
        prod_root = prod_root.replace("/HH4b/", f"/{ana}/")
    elif ana != "HH4b" and prod_root.endswith("/HH4b"):
        prod_root = prod_root[:-5] + f"/{ana}"
    return f"{prod_root}/{r['id']}/barista"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_init(args) -> None:
    if CONFIG_PATH.exists() and not args.force:
        die(f"{CONFIG_PATH} exists (use --force to overwrite)")
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.cmslpc_user:
        cfg["hosts"]["cmslpc"]["ssh"] = f"{args.cmslpc_user}@{args.cmslpc_node or 'cmslpc-el9'}.fnal.gov"
        cfg["eos"]["path"] = f"/store/user/{args.cmslpc_user}/{{analysis}}_prod"
    if args.falcon_user:
        cfg["hosts"]["falcon"]["ssh"] = f"{args.falcon_user}@falcon.phys.cmu.edu"
    if getattr(args, "bridges2_user", None):
        u = args.bridges2_user
        cfg["hosts"]["bridges2"]["ssh"] = f"{u}@bridges2.psc.edu"
        cfg["hosts"]["bridges2"]["prod_root"] = f"/ocean/projects/phy260026p/{u}/{{analysis}}/prod"
        cfg["hosts"]["bridges2"]["reference"] = f"/ocean/projects/phy260026p/{u}/{{analysis}}/barista"
    if getattr(args, "delta_user", None) or getattr(args, "delta_project", None):
        u = args.delta_user or "<user>"
        proj = args.delta_project or "bjsv"
        cfg["hosts"]["delta"]["ssh"] = f"{u}@delta"
        cfg["hosts"]["delta"]["prod_root"] = f"/projects/{proj}/{u}/workingArea/{{analysis}}/prod"
        cfg["hosts"]["delta"]["reference"] = f"/projects/{proj}/{u}/workingArea/HH4b/barista"
        if args.delta_project:
            # exported as DELTA_PROJECT for run_container (accounts, binds, rendered snakemake profile)
            cfg["hosts"]["delta"]["project"] = proj
    if getattr(args, "lxplus_user", None):
        u = args.lxplus_user
        work = (getattr(args, "lxplus_work", None) or f"/afs/cern.ch/work/{u[0]}/{u}").rstrip("/")
        # the reference tree is an existing barista clone on AFS/EOS (cloned from, and the home of
        # the interim dask_lxplus); by default the tree roast is run from, if lxplus can see it
        here = str(ROOT)
        ref = (getattr(args, "lxplus_reference", None)
               or (here if here.startswith(("/afs/", "/eos/")) else f"{work}/barista")).rstrip("/")
        hc = cfg["hosts"]["lxplus"]
        hc["ssh"] = f"{u}@{getattr(args, 'lxplus_node', None) or 'lxplus'}.cern.ch"
        hc["prod_root"] = f"{work}/{{analysis}}/prod"
        hc["reference"] = ref
        hc["env"]["BARISTA_LXPLUS_SITE"] = (getattr(args, "lxplus_site", None) or f"{ref}/.lxplus_site").rstrip("/")
    if getattr(args, "eos_url", None):
        cfg["eos"]["url"] = args.eos_url.rstrip("/")
    elif getattr(args, "lxplus_user", None) and not args.cmslpc_user:
        cfg["eos"]["url"] = "root://eoscms.cern.ch"      # an lxplus-only setup archives to CERN EOS
    if getattr(args, "eos_path", None):
        cfg["eos"]["path"] = args.eos_path.rstrip("/")
    elif getattr(args, "lxplus_user", None) and not args.cmslpc_user:
        cfg["eos"]["path"] = "/eos/cms/store/group/<group area>/<user>/{analysis}_prod"
    if args.cern_user:
        u = args.cern_user
        cfg["cernbox"]["eos_path"] = f"/eos/user/{u[0]}/{u}/www/{{analysis}}/prod"
        cfg["cernbox"]["url"] = f"https://{u}.web.cern.ch/{u}/{{analysis}}/prod"
        cfg["cernbox"]["analyses"] = {
            "HH4b": {
                "eos_path": f"/eos/user/{u[0]}/{u}/www/HH4b/prod",
                "url": f"https://{u}.web.cern.ch/{u}/HH4b/prod",
            },
            "ttHbb": {
                "eos_path": f"/eos/user/{u[0]}/{u}/www/ttHbb/prod",
                "url": f"https://{u}.web.cern.ch/{u}/ttHbb/prod",
            },
            "HH4b_lowpt": {
                "eos_path": f"/eos/user/{u[0]}/{u}/www/HH4b_lowpt/prod",
                "url": f"https://{u}.web.cern.ch/{u}/HH4b_lowpt/prod",
            },
        }
    cfg["owner"] = args.owner or getpass.getuser()
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    info(f"wrote {CONFIG_PATH}")
    for key, val in (("cmslpc ssh", cfg["hosts"]["cmslpc"]["ssh"]), ("falcon ssh", cfg["hosts"]["falcon"]["ssh"]),
                     ("lxplus ssh", cfg["hosts"]["lxplus"]["ssh"]),
                     ("EOS archive", f'{cfg["eos"]["url"]}/{cfg["eos"]["path"]}'), ("CERNBox", cfg["cernbox"]["url"])):
        info(f"  {key:12s} {val}")
    if any("<" in json.dumps(cfg[k]) for k in ("hosts", "cernbox", "eos")):
        info("  placeholders in <angle brackets> still need editing (hosts you do not use can stay as they are)")


def detect_analysis(r: dict | None = None, config_path: Path | str | None = None, label: str | None = None) -> str:
    """Detect whether a roast belongs to HH4b, ttHbb, or HH4b_lowpt. Defaults to HH4b."""
    if r and r.get("analysis"):
        return r["analysis"]
    if r:
        web = (r.get("user_paths") or {}).get("web_prod", "") or (r.get("publish") or {}).get("eos", "")
        if "/www/HH4b_lowpt/" in web:
            return "HH4b_lowpt"
        if "/www/HH4b/" in web:
            return "HH4b"
        if "/www/ttHbb/" in web:
            return "ttHbb"

    if r and isinstance(r.get("config"), dict):
        cfg_dict = r["config"]
        if cfg_dict.get("analysis"):
            return cfg_dict["analysis"]
        if cfg_dict.get("channel"):
            return cfg_dict["channel"]

    text_to_check = []
    if label:
        text_to_check.append(str(label).lower())
    if r:
        if r.get("id"):
            text_to_check.append(str(r["id"]).lower())
        if r.get("label"):
            text_to_check.append(str(r["label"]).lower())
        if r.get("config", {}).get("source"):
            text_to_check.append(str(r["config"]["source"]).lower())
    if config_path:
        text_to_check.append(str(config_path).lower())

    joined = " ".join(text_to_check)
    if "lowpt" in joined or "low_pt" in joined:
        return "HH4b_lowpt"
    if "tthbb" in joined or "ttbb" in joined:
        return "ttHbb"
    if any(k in joined for k in ("hh4b", "nominal", "mvd", "declustered", "mixeddata")):
        return "HH4b"

    cfg_file = None
    if config_path and Path(config_path).exists():
        cfg_file = Path(config_path)
    elif r and r.get("id") and (roast_dir(r["id"]) / "config.yml").exists():
        cfg_file = roast_dir(r["id"]) / "config.yml"
    if cfg_file:
        try:
            content = cfg_file.read_text()
            if re.search(r"(?:channel|analysis):\s*['\"]?ttHbb", content, re.I):
                return "ttHbb"
            if re.search(r"(?:channel|analysis):\s*['\"]?HH4b_lowpt", content, re.I) or re.search(r"processor_HH4b_lowpt", content, re.I):
                return "HH4b_lowpt"
            if re.search(r"(processor_HH4b|(?:channel|analysis):\s*['\"]?HH4b|friends_HH4b)", content, re.I):
                return "HH4b"
        except Exception:
            pass

    return "HH4b"


def cernbox_paths(cfg: dict, r: dict | None = None, analysis: str | None = None) -> tuple[str, str]:
    """Return (eos_path, url) for CERNBox.
    Resolves {analysis} placeholders or selects from cfg['cernbox']['analyses'] / replaces path for channel.
    """
    cb = cfg.get("cernbox") or {}
    ana = analysis or (r.get("analysis") if r else None) or detect_analysis(r)
    analyses = cb.get("analyses") or {}
    if ana and ana in analyses:
        eos_path = analyses[ana].get("eos_path", "")
        url = analyses[ana].get("url", "")
    elif cb.get("eos_path"):
        base_eos = cb["eos_path"]
        base_url = cb.get("url", "")
        if "{analysis}" in base_eos:
            eos_path = base_eos.replace("{analysis}", ana)
            url = base_url.replace("{analysis}", ana)
        elif ana == "HH4b" and "/www/ttHbb" in base_eos:
            eos_path = base_eos.replace("/www/ttHbb", "/www/HH4b")
            url = base_url.replace("/ttHbb", "/HH4b")
        elif ana == "ttHbb" and "/www/HH4b" in base_eos:
            eos_path = base_eos.replace("/www/HH4b", "/www/ttHbb")
            url = base_url.replace("/HH4b", "/ttHbb")
        elif ana == "HH4b_lowpt":
            if "/www/ttHbb" in base_eos:
                eos_path = base_eos.replace("/www/ttHbb", "/www/HH4b_lowpt")
                url = base_url.replace("/ttHbb", "/HH4b_lowpt")
            elif "/www/HH4b" in base_eos:
                eos_path = base_eos.replace("/www/HH4b", "/www/HH4b_lowpt")
                url = base_url.replace("/HH4b", "/HH4b_lowpt")
            else:
                eos_path = base_eos
                url = base_url
        else:
            eos_path = base_eos
            url = base_url
    else:
        eos_path = ""
        url = ""
    return eos_path, url


def user_paths(cfg: dict, r: dict | None = None, analysis: str | None = None) -> dict:
    """The per-user production areas, passed to the workflow as {eos_prod} / {web_prod}.

    Derived from what `roast init` already wrote, so a config in git never names a person,
    and a colleague re-running your roast writes into their own area rather than yours.
    xrootd wants root://host//abs/path, hence the doubled slash before an absolute path.
    """
    out = {}
    ana = analysis or (r.get("analysis") if r else None) or detect_analysis(r)
    eos = cfg.get("eos") or {}
    area = eos_area(cfg, ana)
    if area:
        host = eos.get("url", "root://cmseos.fnal.gov").rstrip("/")
        out["eos_prod"] = f"{host}/{area}"
    web, _ = cernbox_paths(cfg, r, ana)
    if web and "<" not in web:
        out["web_prod"] = f"root://eosuser.cern.ch//{web.strip('/')}"
    return out
    eos = cfg.get("eos") or {}
    if eos.get("path") and "<" not in eos["path"]:
        host = eos.get("url", "root://cmseos.fnal.gov").rstrip("/")
        out["eos_prod"] = f"{host}//{eos['path'].strip('/')}"
    web, _ = cernbox_paths(cfg, r, analysis)
    if web and "<" not in web:
        out["web_prod"] = f"root://eosuser.cern.ch//{web.strip('/')}"
    return out


def cmd_validate(args) -> None:
    try:
        from tools.validate_config import validate_config, format_report, find_repo_root, DEFAULT_CI_CONFIGS
    except ImportError:
        try:
            from validate_config import validate_config, format_report, find_repo_root, DEFAULT_CI_CONFIGS
        except ImportError:
            import importlib.util
            _vpath = ROOT / "coffea4bees/workflows/scripts/validate_config.py"
            if not _vpath.exists():
                _vpath = ROOT / "src/tools/validate_config.py"
            if _vpath.exists():
                _spec = importlib.util.spec_from_file_location("validate_config", _vpath)
                _mod = importlib.util.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
                validate_config = _mod.validate_config
                format_report = _mod.format_report
                find_repo_root = _mod.find_repo_root
                DEFAULT_CI_CONFIGS = _mod.DEFAULT_CI_CONFIGS
            else:
                die("Could not locate validate_config module.")

    repo_root = find_repo_root()
    targets: list[Path] = []
    if getattr(args, "all", False):
        config_dir = repo_root / "coffea4bees/workflows/config"
        if not config_dir.is_dir():
            config_dir = repo_root / "workflows/config"
        if config_dir.is_dir():
            targets.extend(sorted(config_dir.glob("*.yml")))
            targets.extend(sorted(config_dir.glob("*.yaml")))
    elif getattr(args, "config", None):
        p = Path(args.config).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.exists():
            die(f"config file not found: {p}")
        targets.append(p)
    else:
        for c in DEFAULT_CI_CONFIGS:
            cand1 = repo_root / c
            cand2 = repo_root / c.replace("coffea4bees/", "")
            if cand1.is_file():
                targets.append(cand1)
            elif cand2.is_file():
                targets.append(cand2)

    if not targets:
        die("No configuration files found to validate.")

    has_errors = False
    for t in targets:
        rep = validate_config(t, repo_root=repo_root)
        print(format_report(rep))
        if not rep.is_valid(strict=getattr(args, "strict", False)):
            has_errors = True

    if has_errors:
        sys.exit(1)


def _phase_host(args, ph: str, host: str) -> str:
    """Where a phase runs: its host in the workflow registry, unless a `roast new` flag moves it."""
    all_on = getattr(args, "all_on", None)
    if all_on and host in ("cmslpc", "falcon"):
        return all_on
    if getattr(args, "lxplus", False) and host in ("cmslpc", "falcon"):
        # CERN lxplus runs the whole chain: processors on HTCondor through dask_lxplus, and the
        # classifier rules of phases C/D as HTCondor jobs, trainings on GPUs (run_container picks the
        # lxplus / lxplus_gpu snakemake profile per Snakefile)
        host = "lxplus"
    elif getattr(args, "delta", False) and host == "falcon":
        host = "delta"
    elif getattr(args, "bridges2", False) and host == "falcon":
        host = "bridges2"
    elif getattr(args, "nautilus", False) and host == "falcon":
        host = "nautilus"
    elif getattr(args, "gcp", False) and host == "falcon":
        host = "gcp"
    elif getattr(args, "cmslpc", False) and host == "falcon":
        if ph in CMSLPC_GPU_PHASES_REFUSED:
            die(f"--cmslpc: phase {ph} has GPU rules besides train/evaluate ({CMSLPC_GPU_PHASES_REFUSED[ph]}); "
                f"leave it on falcon (give --step falcon:<snakefile> for it, or drop --cmslpc)")
        host = "cmslpc"
    return host


def cmd_new(args) -> None:
    cfg = load_config()
    if getattr(args, "all_on", None):
        clash = [f for f in ("lxplus", "cmslpc", "bridges2", "delta", "nautilus", "gcp") if getattr(args, f, False)]
        if clash:
            die(f"--all-on puts every phase on {args.all_on}; it cannot be combined with --{clash[0]}")
    if getattr(args, "lxplus", False):
        clash = [f for f in ("cmslpc", "bridges2", "delta", "nautilus", "gcp") if getattr(args, f, False)]
        if clash:
            die(f"--lxplus puts every phase on lxplus; it cannot be combined with --{clash[0]}")
    if getattr(args, "cmslpc", False):
        # no GPU on cmslpc: the C/D trainings and evaluations go to ORCHARD
        args.train_on = args.train_on or "orchard"
        args.eval_on = getattr(args, "eval_on", None) or "orchard"
    config_src = Path(args.config)
    if not config_src.exists():
        die(f"config file {config_src} not found")

    barista_sha = args.barista or git("rev-parse HEAD", ROOT)
    c4b_dir = ROOT / "coffea4bees"
    c4b_sha = args.coffea4bees or git("rev-parse HEAD", c4b_dir)
    barista_origin = git("remote get-url origin", ROOT)
    c4b_origin = git("remote get-url origin", c4b_dir)

    dirty = git("status --porcelain --untracked-files=no", ROOT) or git("status --porcelain --untracked-files=no", c4b_dir)
    if dirty and not args.barista and not args.coffea4bees:
        info("WARNING: working tree has uncommitted tracked changes; the roast records HEAD, not your edits")

    # Load workflow definitions from workflow YAML / config
    wf_phases, wf_expansions, wf_workflows = load_workflow_registry(
        config_src=config_src,
        workflow_file=getattr(args, "workflow_file", None),
    )

    steps = []
    chosen_phases = []
    if getattr(args, "workflow", None):
        wf_name = args.workflow
        if wf_name not in wf_workflows:
            die(f"unknown workflow '{wf_name}'; known workflows: {', '.join(sorted(wf_workflows))}")
        chosen_phases = list(wf_workflows[wf_name])
    elif args.phases:
        chosen_phases = args.phases.replace(" ", "").split(",")

    if not chosen_phases and not (args.step or []):
        try:
            import yaml
            raw_cfg = _load_layered_config(config_src)[0] if re.search(r"^(inputs|base):", config_src.read_text(), re.M) else {}
            if not raw_cfg:
                raw_cfg = yaml.safe_load(config_src.read_text()) or {}
        except Exception:
            raw_cfg = {}
        if isinstance(raw_cfg, dict):
            if "workflow" in raw_cfg:
                cfg_wf = raw_cfg["workflow"]
                if isinstance(cfg_wf, str) and cfg_wf in wf_workflows:
                    chosen_phases = list(wf_workflows[cfg_wf])
                elif isinstance(cfg_wf, list):
                    chosen_phases = list(cfg_wf)
            elif "phases" in raw_cfg and isinstance(raw_cfg["phases"], list):
                chosen_phases = list(raw_cfg["phases"])
            elif "upstream_pre_fvt" in raw_cfg:
                chosen_phases = list(wf_workflows.get("bkg_syst", ["BKG_C", "BKG_F"]))

    expanded_phases = []
    for ph in chosen_phases:
        ph_key = ph.upper() if (ph.upper() in wf_phases or ph.upper() in wf_expansions) else ph
        if ph_key in wf_expansions:
            expanded_phases.extend(wf_expansions[ph_key])
        else:
            expanded_phases.append(ph_key)

    for ph in expanded_phases:
        if ph not in wf_phases:
            die(f"unknown phase '{ph}'; known: {','.join(sorted(wf_phases))}")
        host, smk = wf_phases[ph]
        host = _phase_host(args, ph, host)
        steps.append({"name": ph, "host": host, "snakefile": smk, "targets": "", "extra": ""})
    for spec in args.step or []:
        # host:snakefile[:targets]
        parts = spec.split(":", 2)
        if len(parts) < 2:
            die(f"--step wants host:snakefile[:targets], got '{spec}'")
        host, smk = parts[0], parts[1]
        targets = parts[2] if len(parts) > 2 else ""
        name = Path(smk).stem.replace("Snakefile_", "")
        steps.append({"name": name, "host": host, "snakefile": smk, "targets": targets, "extra": ""})
    if not steps:
        die("nothing to run: give --workflow, --phases, and/or --step")
    for s in steps:
        host_cfg(cfg, s["host"])
        if not (ROOT / s["snakefile"]).exists():
            info(f"WARNING: {s['snakefile']} not found in this tree (may exist at the pinned sha)")

    label = args.label or re.sub(r"[^A-Za-z0-9_.-]", "_", config_src.stem)
    analysis = getattr(args, "analysis", None) or detect_analysis(config_path=config_src, label=label)
    rid = f"{label}_{dt.datetime.now():%Y%m%d}_{barista_sha[:7]}-{c4b_sha[:7]}"
    if args.id:
        rid = args.id
    if roast_dir(rid).exists():
        die(f"roast {rid} already exists")

    # Products read from other roasts, checked before anything is written
    inputs = None
    merged_wf = None
    if re.search(r"^(inputs|base):", config_src.read_text(), re.M):    # a base may carry the inputs
        try:
            import yaml  # noqa: F401  (only configs with `inputs:` or `base:` need it)
        except ImportError:
            die(f"{config_src} has an `inputs:` or `base:` block; reading it needs PyYAML")
        merged_wf = _load_layered_config(config_src)[0]
        inputs = check_inputs(cfg, merged_wf, analysis=analysis)
    else:
        try:
            import yaml
            merged_wf = yaml.safe_load(config_src.read_text()) or {}
        except Exception:
            merged_wf = {}
    if isinstance(merged_wf, dict):
        check_friend_wiring(steps, merged_wf)

    # 0. Validate configuration file before capturing
    validation_summary = None
    if not getattr(args, "no_validate", False):
        try:
            from tools.validate_config import validate_config_file, format_report
        except ImportError:
            try:
                from validate_config import validate_config_file, format_report
            except ImportError:
                import importlib.util
                _vpath = ROOT / "coffea4bees/workflows/scripts/validate_config.py"
                if not _vpath.exists():
                    _vpath = ROOT / "src/tools/validate_config.py"
                if _vpath.exists():
                    _spec = importlib.util.spec_from_file_location("validate_config", _vpath)
                    _mod = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    validate_config_file = _mod.validate_config_file
                    format_report = _mod.format_report
                else:
                    validate_config_file = None

        if validate_config_file:
            v_rep = validate_config_file(config_src)
            if not v_rep.is_valid(strict=getattr(args, "strict", False)):
                print(format_report(v_rep))
                die(f"configuration validation failed for {config_src} ({len(v_rep.errors)} error(s)); aborting roast creation.")
            elif v_rep.warnings or v_rep.infos:
                print(format_report(v_rep))
            validation_summary = {
                "valid": v_rep.is_valid(),
                "errors": len(v_rep.errors),
                "warnings": len(v_rep.warnings),
                "infos": len(v_rep.infos),
            }

    d = roast_dir(rid)
    d.mkdir(parents=True)
    # Verbatim, or merged over its `base:` chain; {roast_id} is resolved at run time via --config roast_id
    config_bases = capture_config(config_src, d / "config.yml")
    corenet_ref = _read_corenet_ref()

    r = {
        "id": rid,
        "label": label,
        "analysis": analysis,
        "created": now(),
        "owner": cfg.get("owner", getpass.getuser()),
        "barista": {"sha": barista_sha, "origin": barista_origin, "web": gitlab_web(barista_origin)},
        "coffea4bees": {"sha": c4b_sha, "origin": c4b_origin, "web": gitlab_web(c4b_origin)},
        **({"corenet_ref": corenet_ref} if corenet_ref else {}),
        "config": {"source": str(config_src), "captured": "config.yml", "sha256": sha256_file(d / "config.yml"),
                   **({"base": config_bases} if config_bases else {}),
                   **({"validation": validation_summary} if validation_summary else {})},
        **({"inputs": inputs} if inputs else {}),
        "user_paths": user_paths(cfg, analysis=analysis),
        "steps": steps,
        **({"workflow": args.workflow} if getattr(args, "workflow", None) else {}),
        **({"train_on": args.train_on} if getattr(args, "train_on", None) else {}),
        **({"eval_on": args.eval_on} if getattr(args, "eval_on", None) else {}),
        **({"workflow_file": str(args.workflow_file)} if getattr(args, "workflow_file", None) else {}),
        "hosts": {},
        "publish": {},
        "history": [],
        "notes": args.notes or "",
        "category": (args.category or (merged_wf.get("category") if isinstance(merged_wf, dict) else "") or "").strip(),
    }
    log_event(r, "new")
    save_roast(r)
    print(rid)
    info(f"manifest: {d / 'roast.json'}")
    info(f"next: {TOOL} checkout {rid}")


def _read_corenet_ref(root: Path = ROOT) -> str:
    """Return the pinned CoReNet ref (local CoReNet HEAD if cloned, else software/corenet_ref.txt)."""
    local_git = root / "CoReNet" / ".git"
    if local_git.exists():
        res = subprocess.run(["git", "-C", str(root / "CoReNet"), "rev-parse", "HEAD"], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    ref_file = root / "software" / "corenet_ref.txt"
    if ref_file.is_file():
        return ref_file.read_text().strip()
    return ""


def _corenet_prefetch_snippet(ref: str, ref_tree: str = "") -> str:
    """Shell snippet to populate .corenet/<ref>/src/corenet on a checkout."""
    if not ref:
        return ""
    q_ref = shlex.quote(ref)
    copy_from_ref = ""
    if ref_tree:
        q_src = shlex.quote(f"{ref_tree}/.corenet/{ref}")
        copy_from_ref = f"elif [ -d {q_src}/src/corenet ]; then mkdir -p .corenet && cp -a {q_src} .corenet/{q_ref}; "
    return (
        f"if [ ! -d .corenet/{q_ref}/src/corenet ]; then "
        f"if false; then :; {copy_from_ref}"
        f"else mkdir -p .corenet/{q_ref}.tmp.$$ && "
        f"curl -fsSL https://github.com/cms-cmu/CoReNet/archive/{q_ref}.tar.gz "
        f"| tar -xz --strip-components=1 -C .corenet/{q_ref}.tmp.$$ && "
        f"mv -f .corenet/{q_ref}.tmp.$$ .corenet/{q_ref} || rm -rf .corenet/{q_ref}.tmp.$$; fi; fi"
    )


def _checkout_script(hc: dict, r: dict, ckpt: str) -> str:
    ref = hc["reference"]
    cn_line = _corenet_prefetch_snippet(r.get("corenet_ref", ""), ref)
    cn_block = f"\n        {cn_line}" if cn_line else ""
    return textwrap.dedent(f"""\
        set -euo pipefail
        CK={rq(ckpt)}
        mkdir -p "$(dirname "$CK")"
        if [ ! -d "$CK/.git" ]; then
            git clone -q --no-checkout {rq(ref)} "$CK"
        fi
        echo "NODE|$(hostname -f)"
        cd "$CK"
        git remote set-url origin {shlex.quote(r['barista']['origin'])}
        if [ ! -d coffea4bees/.git ]; then
            git clone -q --no-checkout {rq(ref + '/coffea4bees')} coffea4bees
        fi
        (cd coffea4bees && git remote set-url origin {shlex.quote(r['coffea4bees']['origin'])})
        if [ -s {rq(ref + '/proxy/x509_proxy')} ] && [ ! -s proxy/x509_proxy ]; then
            mkdir -p proxy && cp -p {rq(ref + '/proxy/x509_proxy')} proxy/x509_proxy 2>/dev/null || true
        fi{cn_block}
        echo "prepared $CK"
    """)


def _finish_checkout_script(r: dict, ckpt: str) -> str:
    return textwrap.dedent(f"""\
        set -euo pipefail
        cd {rq(ckpt)}
        git checkout -q --detach {r['barista']['sha']}
        (cd coffea4bees && git checkout -q --detach {r['coffea4bees']['sha']})
        mkdir -p logs roasts/{r['id']}
        echo "barista     $(git rev-parse --short HEAD)  $(git log -1 --format=%s | cut -c1-60)"
        echo "coffea4bees $(cd coffea4bees && git rev-parse --short HEAD)  $(cd coffea4bees && git log -1 --format=%s | cut -c1-60)"
    """)


def _ensure_storage_helper(ns: str, ctx: str = "", host: str = "nautilus") -> None:
    """Make sure the storage-helper pod (our only way onto shared cluster storage) is Running.

    It is a bare Pod and clusters may evict/kill idle Pods. Without it the code sync used to fail
    with only a warning and the Job then ran old code, so recreate it from the manifest and wait.
    """
    phase = sh(k8s_cmd("get", "pod", "storage-helper", "-n", ns, "-o", "jsonpath={.status.phase}", context=ctx), check=False)
    if phase.returncode == 0 and phase.stdout.strip() == "Running":
        return
    info(f"[{host}] storage-helper is {phase.stdout.strip() or 'missing'}; recreating it")
    sh(k8s_cmd("delete", "pod", "storage-helper", "-n", ns, "--ignore-not-found", "--wait=true", context=ctx), check=False)
    res = sh(k8s_cmd("apply", "-n", ns, "-f", str(ROOT / "software/kubernetes/storage_helper.yaml"), context=ctx), check=False)
    if res.returncode != 0:
        die(f"failed to create storage-helper: {res.stderr.strip()}")
    res = sh(k8s_cmd("wait", "--for=condition=Ready", "pod/storage-helper", "-n", ns, "--timeout=600s", context=ctx), check=False)
    if res.returncode != 0:
        die(f"storage-helper did not become Ready: {res.stderr.strip() or res.stdout.strip()}")


def _proxy_hours_left(pem: bytes) -> float:
    """Hours until the first certificate in a grid proxy expires (-1 if unreadable)."""
    if not pem.strip():
        return -1
    res = subprocess.run(["openssl", "x509", "-noout", "-enddate"], input=pem, capture_output=True)
    m = re.search(rb"notAfter=(.+)", res.stdout)
    if res.returncode != 0 or not m:
        return -1
    end = dt.datetime.strptime(" ".join(m.group(1).decode().split()), "%b %d %H:%M:%S %Y %Z")
    return (end.replace(tzinfo=dt.timezone.utc) - dt.datetime.now(dt.timezone.utc)).total_seconds() / 3600


def _push_nautilus_proxy(cfg: dict, ns: str, paths: list[str], min_hours: float = 2, ctx: str = "", host: str = "nautilus") -> None:
    """Make sure the grid proxy the Job will use is valid for at least `min_hours`.

    Checkouts hard-link the reference tree's proxy/, which nothing refreshes, so a proxy that
    expires mid-step makes every pod's EOS read fail. If the one on cluster storage is short, take
    the shared LPC copy (`roast proxy` keeps ~/.roast/x509_proxy fresh) and write it to `paths`.
    """
    cur = sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "cat", paths[0], context=ctx), check=False)
    left = _proxy_hours_left(cur.stdout.encode())
    if left >= min_hours:
        info(f"[{host}] grid proxy OK ({left:.0f} h left)")
        return
    lpc = resolve_ssh(host_cfg(cfg, "cmslpc"))
    new = subprocess.run(["ssh", *ssh_opts(lpc), lpc, f"cat {SHARED_PROXY}"], capture_output=True)
    if new.returncode != 0:
        die(f"grid proxy on {host} has {left:.0f} h left and reading {SHARED_PROXY} from {lpc} failed "
            f"(kinit?): {new.stderr.decode(errors='replace').strip()}")
    new_left = _proxy_hours_left(new.stdout)
    if new_left < min_hours:
        die(f"grid proxy on {host} has {left:.0f} h left and the LPC copy {SHARED_PROXY} {new_left:.0f} h; "
            f"run `{TOOL} proxy` first")
    with tempfile.NamedTemporaryFile(prefix="x509_", delete=False) as f:
        f.write(new.stdout)
    try:
        os.chmod(f.name, 0o600)
        for p in paths:
            # rm first: the checkout's proxy is a hard link into the reference tree
            sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c",
                       f"mkdir -p {shlex.quote(os.path.dirname(p))} && rm -f {shlex.quote(p)}", context=ctx), check=False)
            res = sh(k8s_cmd("cp", f.name, f"{ns}/storage-helper:{p}", context=ctx), check=False)
            if res.returncode != 0:
                die(f"failed to copy the grid proxy to {p}: {res.stderr.strip()}")
            sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c",
                       f"chown 0:0 {shlex.quote(p)} && chmod 600 {shlex.quote(p)}", context=ctx), check=False)
    finally:
        os.unlink(f.name)
    info(f"[{host}] grid proxy refreshed from LPC ({new_left:.0f} h left)")


def _checkout_nautilus(cfg: dict, r: dict, ckpt: str, host: str = "nautilus", render_only: bool = False) -> None:
    hc = host_cfg(cfg, host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    user = hc.get("user", getpass.getuser())
    ref = hc.get("reference", f"/workspace/users/{user}/barista")

    info(f"[{host}] preparing {ckpt}" + (" (render-only)" if render_only else ""))

    cn_ref = r.get("corenet_ref", "")
    cn_setup = f" && cd {ckpt} && {_corenet_prefetch_snippet(cn_ref, ref)}" if cn_ref else ""
    setup_cmd = f"mkdir -p {ckpt}/roasts/{r['id']} {ckpt}/logs /workspace/users/{user}/.kube{cn_setup}"
    copy_script = f"""
    for item in proxy run_container runner.py pixi.toml pixi.lock .corenet; do
        if [ -e "{ref}/$item" ] && [ ! -e "{ckpt}/$item" ]; then
            cp -al "{ref}/$item" "{ckpt}/$item" 2>/dev/null || cp -r "{ref}/$item" "{ckpt}/$item"
        fi
    done
    """

    if render_only:
        r.setdefault("hosts", {})[host] = {"checkout": ckpt, "checked_out": now()}
        log_event(r, "checkout", host=host)
        save_roast(r)
        info(f"[{host}] recorded hosts.{host} in roast.json (render-only, no local kubectl run)")
        info(f"[{host}] namespace={ns}  pod=storage-helper  checkout={ckpt}  reference={ref}")
        info(f"[{host}] storage-helper setup command: {setup_cmd}")
        info(f"[{host}] storage-helper hardlink command: "
             f"for item in proxy run_container runner.py pixi.toml pixi.lock; do "
             f"[ -e {ref}/$item ] && [ ! -e {ckpt}/$item ] && (cp -al {ref}/$item {ckpt}/$item 2>/dev/null || cp -r {ref}/$item {ckpt}/$item); done")
        info(f"[{host}] stage roasts/{r['id']}/ (and upstream roast dirs), sync barista@{r['barista']['sha'][:12]} + coffea4bees@{r['coffea4bees']['sha'][:12]}, and ensure {ckpt}/proxy/x509_proxy via storage-helper")
        return

    # Verify connection to Kubernetes namespace
    check_ns = sh(k8s_cmd("get", "ns", ns, context=ctx), check=False)
    if check_ns.returncode != 0:
        die(f"cannot reach {host} namespace '{ns}': {check_ns.stderr.strip()}")
    _ensure_storage_helper(ns, ctx=ctx, host=host)

    # 1. Create directory structure on shared storage via storage-helper
    sh_run = sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c", setup_cmd, context=ctx), check=False)
    if sh_run.returncode != 0:
        die(f"failed to create directories on {host} storage: {sh_run.stderr.strip()}")

    # 2. Hardlink reference tree on shared storage (instantaneous cp -al for non-code dirs/files)
    sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c", copy_script, context=ctx), check=False)

    # 3. Ship roast files (config.yml, roast.json) via kubectl cp
    rdir = roast_dir(r["id"])
    for f in sorted(p for p in rdir.iterdir() if p.is_file()):
        sh(k8s_cmd("cp", str(f), f"{ns}/storage-helper:{ckpt}/roasts/{r['id']}/{f.name}", context=ctx), check=False)
    # Also ship upstream roasts if present locally
    for up in r.get("inputs", {}).get("upstream", []):
        up_id = up.get("id")
        up_dir = roast_dir(up_id)
        if up_dir.is_dir():
            sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "mkdir", "-p", f"{ckpt}/roasts/{up_id}", context=ctx), check=False)
            for f in sorted(p for p in up_dir.iterdir() if p.is_file()):
                sh(k8s_cmd("cp", str(f), f"{ns}/storage-helper:{ckpt}/roasts/{up_id}/{f.name}", context=ctx), check=False)

    # 4. Stage user's local kubeconfig to CephFS on Nautilus if not already present
    if host == "nautilus":
        check_kube = sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "test", "-f", f"/workspace/users/{user}/.kube/config", context=ctx), check=False)
        if check_kube.returncode != 0:
            local_kube = Path.home() / ".kube" / "config"
            if local_kube.is_file():
                sh(k8s_cmd("cp", str(local_kube), f"{ns}/storage-helper:/workspace/users/{user}/.kube/config", context=ctx), check=False)
                sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "chmod", "600", f"/workspace/users/{user}/.kube/config", context=ctx), check=False)

    r.setdefault("hosts", {})[host] = {"checkout": ckpt, "checked_out": now()}
    log_event(r, "checkout", host=host)
    save_roast(r)
    _sync_nautilus_code(cfg, r, ckpt, host=host)
    info(f"[{host}] prepared {ckpt}")


def _sync_nautilus_code(cfg: dict, r: dict, ckpt: str, host: str = "nautilus") -> None:
    """Stream clean code from the roast's pinned commit SHAs directly to cluster shared storage.

    Avoids running Git on shared storage while ensuring deleted files (ghosts) are purged and
    both barista and coffea4bees match the exact committed state for this roast.
    """
    hc = host_cfg(cfg, host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    info(f"[{host}] syncing code to {ckpt}...")

    # Quick atomic rename of existing code directories to avoid rm -rf stalls
    ts = int(time.time())
    for d in [f"{ckpt}/software", f"{ckpt}/src", f"{ckpt}/bin"]:
        sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c",
                   f"if [ -d '{d}' ]; then mv '{d}' '{d}.trash_{ts}' && (rm -rf '{d}.trash_{ts}' >/dev/null 2>&1 &); fi", context=ctx), check=False)
    c4b_dir = ROOT / "coffea4bees"
    if c4b_dir.is_dir() and "coffea4bees" in r:
        sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c",
                   f"if [ -d '{ckpt}/coffea4bees' ]; then mv '{ckpt}/coffea4bees' '{ckpt}/coffea4bees.trash_{ts}' && (rm -rf '{ckpt}/coffea4bees.trash_{ts}' >/dev/null 2>&1 &); fi", context=ctx), check=False)

    # 2. Stream barista code at pinned sha (entire repo excluding roasts metadata and heavy data)
    barista_sha = r.get("barista", {}).get("sha", "HEAD")
    p_barista = subprocess.Popen(
        ["git", "archive", "--format=tar.gz", barista_sha, "--", ":!roasts", ":!src/data", ":!docs"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
    )
    p_tar1 = subprocess.Popen(
        k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "tar", "-xzf", "-", "-C", ckpt, context=ctx),
        stdin=p_barista.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p_barista.stdout.close()
    _, stderr1 = p_tar1.communicate(timeout=900)
    p_barista.wait()
    if p_tar1.returncode != 0:
        err = stderr1.decode("utf-8", errors="replace").strip() if stderr1 else ""
        die(f"[{host}] barista code sync failed ({p_tar1.returncode}): {err}")

    # 3. Stream coffea4bees code at pinned sha (excluding heavy non-code assets not needed for remote execution)
    if c4b_dir.is_dir() and "coffea4bees" in r:
        c4b_sha = r["coffea4bees"]["sha"]
        sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "mkdir", "-p", f"{ckpt}/coffea4bees", context=ctx), check=False)
        p_c4b = subprocess.Popen(
            [
                "git", "archive", "--format=tar.gz", c4b_sha, "--",
                ":!jet_clustering",
                ":!archive",
                ":!metadata/weights",
                ":!metadata/friends",
                ":!analysis/trigger_emulator/data",
                ":!hemisphere_mixing",
            ],
            cwd=c4b_dir,
            stdout=subprocess.PIPE,
        )
        p_tar2 = subprocess.Popen(
            k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "tar", "-xzf", "-", "-C", f"{ckpt}/coffea4bees", context=ctx),
            stdin=p_c4b.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_c4b.stdout.close()
        _, stderr2 = p_tar2.communicate(timeout=900)
        p_c4b.wait()
        if p_tar2.returncode != 0:
            err = stderr2.decode("utf-8", errors="replace").strip() if stderr2 else ""
            die(f"[{host}] coffea4bees code sync failed ({p_tar2.returncode}): {err}")

    info(f"[{host}] synced code to {ckpt}")


def _git_ssh_args(target: str) -> list[str]:
    """`git -c core.sshCommand=...` arguments so that a push to a CERN host uses the same ssh options
    as roast's own connections (Kerberos with a delegated ticket, host key of a node never seen
    before); nothing for the other hosts, which keep the user's ssh configuration."""
    if not target.split("@")[-1].endswith("cern.ch"):
        return []
    return ["-c", "core.sshCommand=" + " ".join(["ssh", *map(shlex.quote, ssh_opts(target))])]


def _lxplus_port_script(ckpt: str, port: int = 8786) -> str:
    """Bash that reports whether a roast can run its dask scheduler on this lxplus node, as
    `PORT|<node>|<open|blocked|taken|own|unknown>`.

    The shared dask scheduler of a roast listens on the node the roast is pinned to, on the one
    port CERN opens to the batch networks. Two things go wrong per node: some nodes block the
    port for the batch networks anyway (the workers time out and every processor step stalls),
    and on a shared login node the port may already be held by somebody else's scheduler.
    `run_container lxplus-check` asks from a batch job (1-3 min) and caches open/blocked per node
    in /tmp; a port in use is not cached, it changes. `own`: in use by a dask daemon of this user,
    which a roast would join.
    """
    return textwrap.dedent(f"""\
        cd {rq(ckpt)} || exit 97
        NODE=$(hostname -s)
        F="/tmp/$USER/lxplus_portcheck_${{NODE}}_{int(port)}"
        if [ "$(cat "$F" 2>/dev/null)" != "blocked" ]; then
            OUT=$(./run_container lxplus-check {int(port)} 2>&1 || true)
            if printf '%s' "$OUT" | grep -q "already in use"; then
                if pgrep -u "$USER" -f "start-cluster-daemon" >/dev/null 2>&1; then echo "PORT|$NODE|own"; else echo "PORT|$NODE|taken"; fi
                exit 0
            fi
        fi
        echo "PORT|$NODE|$(cat "$F" 2>/dev/null || echo unknown)"
    """)


def _lxplus_port_verdict(target: str, ckpt: str) -> tuple[str, str]:
    """(node, verdict) of _lxplus_port_script on `target`."""
    res = ssh_run(target, _lxplus_port_script(ckpt), check=False)
    state = next((l.split("|") for l in res.stdout.splitlines() if l.startswith("PORT|")), None)
    if not state or len(state) < 3:
        return target.split("@")[-1].split(".")[0], "unknown"
    return state[1], state[2].strip()


def _gateway_nodes(gateway: str) -> list[str]:
    """Names of the nodes behind a round-robin login alias, in random order.

    From the DNS: the alias (lxplus.cern.ch) resolves to a set of nodes at a time. Asking the
    alias over ssh instead keeps answering with one node, because the resolver caches its pick.
    Each address is turned back into a name: Kerberos needs the host name, not the address.
    """
    import random
    alias = gateway.split("@")[-1]
    try:
        ips = sorted({ai[4][0] for ai in socket.getaddrinfo(alias, 22, socket.AF_INET, socket.SOCK_STREAM)})
    except OSError:
        return []
    names = []
    for ip in ips:
        try:
            names.append(socket.gethostbyaddr(ip)[0])
        except OSError:
            continue
    random.shuffle(names)
    return names


LXPLUS_PORT_PROBLEMS = {
    "blocked": "blocks the dask scheduler port for HTCondor workers",
    "taken": "has the dask scheduler port in use by another user's process",
}


def _lxplus_usable_node(gateway: str, target: str, ckpt: str, tries: int = 6) -> str:
    """The ssh target of an lxplus node this roast can be pinned to: `target` (the node the
    checkout landed on) if a dask scheduler works there, else another node from the gateway.

    The roast area is on a shared filesystem, so moving to another node costs nothing: only the
    driver and its tmux window are node-bound. A configured single node (no gateway to ask) that
    does not work is an error.
    """
    info(f"[lxplus] checking that a dask scheduler on {target.split('@')[-1]} is reachable from HTCondor "
         f"(a probe job, 1-3 min)")
    user = target.split("@", 1)[0] if "@" in target else ""
    seen = set()
    for attempt in range(tries):
        node, verdict = _lxplus_port_verdict(target, ckpt)
        seen.add(target.split("@")[-1].split(".")[0])
        if verdict not in LXPLUS_PORT_PROBLEMS:
            if verdict == "open":
                info(f"[lxplus] dask scheduler port reachable on {node}")
            elif verdict == "own":
                info(f"[lxplus] a dask scheduler of yours is already running on {node}: this roast will use it")
            else:
                info(f"[lxplus] could not verify the dask scheduler port on {node} (no answer from the probe "
                     f"job); `./run_container lxplus-check` there tells")
            return target
        info(f"[lxplus] {node} {LXPLUS_PORT_PROBLEMS[verdict]}")
        # another node of the pool, not yet tried
        others = [n for n in _gateway_nodes(gateway) if n.split(".")[0] not in seen]
        target = (f"{user}@{others[0]}" if user else others[0]) if others else ""
        if not target:
            break
        info(f"[lxplus] trying {target.split('@')[-1]}")
    die(f"no usable lxplus node found for this roast ({', '.join(sorted(seen))} cannot host its dask scheduler). "
        f"Pin one that works: set \"ssh\": \"<user>@<lxplusNNN>.cern.ch\" for lxplus in {CONFIG_PATH} "
        f"(`./run_container lxplus-check` on a node tells), then run `{TOOL} checkout` again; "
        f"--no-port-check skips this test")


def _leave_node_script(r: dict, host: str) -> str:
    """Bash for the node a roast is being moved away from: exit 3 if one of its drivers is still
    alive there (the roast must not move under a running step: the double-submit guard looks at
    one node), otherwise close the roast's tmux session there."""
    tmux = _tmux(host)
    session = _tmux_session(r)
    return textwrap.dedent(f"""\
        if pgrep -u "$USER" -f {shlex.quote(f"snakemake.*roasts/{r['id']}/config.yml")} >/dev/null 2>&1; then
            echo "a snakemake driver of this roast is still running on $(hostname)" >&2
            exit 3
        fi
        {tmux} kill-session -t {shlex.quote(session)} 2>/dev/null || true
    """)


def _leave_node(r: dict, host: str, old: str, new: str) -> None:
    """Re-pin a roast from node `old` to node `new` (a later checkout landed elsewhere)."""
    res = ssh_run(old, _leave_node_script(r, host), check=False)
    if res.returncode == 3:
        die(f"this roast has a step running on {old.split('@')[-1]}: it stays pinned there. "
            f"Wait for the step (or stop it: `{TOOL} attach {r['id']}`) before checking out again")
    # 255: the old node is gone, and with it anything that ran there
    info(f"[{host}] moving this roast from {old.split('@')[-1]} to {new.split('@')[-1]}")
    log_event(r, "repin", host=host, node=new.split("@")[-1])


def cmd_checkout(args) -> None:
    cfg = load_config()
    r = load_roast(args.id)
    hosts = [args.host] if args.host else sorted({s["host"] for s in r["steps"]})
    for host in hosts:
        ckpt = checkout_path(cfg, r, host)
        if host in K8S_HOSTS:
            _checkout_nautilus(cfg, r, ckpt, host=host, render_only=bool(getattr(args, "render_only", False)))
            continue
        hc = host_cfg(cfg, host)
        target = resolve_ssh(hc)
        info(f"[{host}] preparing {ckpt}")
        res = ssh_run(target, _checkout_script(hc, r, ckpt))
        node = next((l[5:].strip() for l in res.stdout.splitlines() if l.startswith("NODE|")), "")
        print("\n".join(l for l in res.stdout.splitlines() if not l.startswith("NODE|")).strip())
        if host in GATEWAY_HOSTS and node and "@" in target:
            user = target.split("@", 1)[0]
            if f"{user}@{node}" != target:
                info(f"[{host}] the gateway placed this roast on {node}")
            target = f"{user}@{node}"
        # Ship the exact objects from here: works even if the remote's reference
        # tree never saw these commits and cannot reach GitLab non-interactively.
        info(f"[{host}] pushing pinned commits")
        git_ssh = [] if _is_local(target) else _git_ssh_args(target)
        sh(["git", *git_ssh, "push", "-q", _remote_path(target, ckpt),
            f"{r['barista']['sha']}:refs/roasts/{r['id']}"], cwd=ROOT)
        sh(["git", *git_ssh, "push", "-q", _remote_path(target, f"{ckpt}/coffea4bees"),
            f"{r['coffea4bees']['sha']}:refs/roasts/{r['id']}"],
           cwd=ROOT / "coffea4bees")
        res = ssh_run(target, _finish_checkout_script(r, ckpt))
        print(res.stdout.strip())
        if host == "lxplus" and not getattr(args, "no_port_check", False):
            target = _lxplus_usable_node(resolve_ssh(hc), target, ckpt)
        old = (r["hosts"].get(host) or {}).get("ssh")
        if host in GATEWAY_HOSTS and old and old != target:
            _leave_node(r, host, old, target)
        files = sorted(p for p in roast_dir(r["id"]).iterdir() if p.is_file())
        scp_to(target, files, f"{ckpt}/roasts/{r['id']}/")
        for up in r.get("inputs", {}).get("upstream", []):
            up_id = up.get("id")
            up_dir = roast_dir(up_id)
            if up_dir.is_dir():
                ssh_run(target, f"mkdir -p {rq(f'{ckpt}/roasts/{up_id}')}")
                up_files = sorted(p for p in up_dir.iterdir() if p.is_file())
                if up_files:
                    scp_to(target, up_files, f"{ckpt}/roasts/{up_id}/")
        r["hosts"][host] = {"checkout": ckpt, "ssh": target, "checked_out": now()}
        log_event(r, "checkout", host=host)
        save_roast(r)
    info(f"next: {TOOL} submit {r['id']} --step {r['steps'][0]['name']}")





def _window_name(r: dict, step: dict) -> str:
    """tmux window for a step.  Must identify the roast, not just its label and date:
    submit closes a window of this name when no driver of *this* roast is alive, so two
    roasts sharing a name would let one kill the other's running step."""
    # The FULL label: a [:14] prefix made mvd_run3_30x_c5 / _c5b / _c6 (same shas, same step)
    # collide, and submitting one closed the other's running window (2026-09-28).
    return f"{r['label']}_{r['id'].rsplit('_', 1)[-1]}_{step['name']}"


def _tmux_session(r: dict | None = None) -> str:
    """tmux session name for a roast.

    Each roast runs in its own isolated tmux session ('roast_<id>') so that
    multiple roasts running concurrently or resumed independently on the same
    host do not clobber each other's sessions.
    """
    if not r or "id" not in r:
        return TMUX_SESSION
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", r["id"])
    return f"roast_{clean}"


# orchard: CMU ORCHARD via gcloud (software/orchard); delta: NCSA Delta via an EOS spool and a pull
# agent on a Delta login node (software/delta, docs/software/delta.md)
TRAIN_HOSTS = ("orchard", "delta")
# GPU phases that cannot move to cmslpc even with training and evaluation on ORCHARD (none since
# coffea4bees' evaluate_synthetic_orchard; a phase with another GPU rule of its own goes here)
CMSLPC_GPU_PHASES_REFUSED: dict[str, str] = {}


def train_host_setting(r: dict) -> str:
    """` train_host=<host>` / ` eval_host=<host>` for the snakemake --config of a roast whose classifier
    trainings / evaluations run elsewhere (`roast new --train-on orchard --eval-on orchard`):
    src/classifier/workflow/Snakefile then swaps its `train` / `evaluate` rules for ones that run there,
    and the rest of the step stays on its own host."""
    out = ""
    for key, setting in (("train_on", "train_host"), ("eval_on", "eval_host")):
        t = r.get(key) or ""
        if t in TRAIN_HOSTS:
            out += f" {setting}={shlex.quote(t)}"
    return out


def _host_env_line(hc: dict) -> str:
    """One line of bash exporting the "env" of a host's config (e.g. lxplus: caches off the AFS
    home, the interim dask_lxplus). Values are double-quoted, so $USER and $HOME expand on the
    host; directories of the cache variables are created. One line: see _xrd_auth on dedent."""
    env = hc.get("env") or {}
    parts = []
    for key in sorted(env):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            die(f"bad environment variable name '{key}' in the host config")
        val = str(env[key]).replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
        parts.append(f'export {key}="{val}"')
        if key.endswith(("_CACHE_HOME", "_CACHE_DIR")):
            parts.append(f'mkdir -p "${key}" 2>/dev/null || true')
    return "; ".join(parts)


def _run_script(cfg: dict, r: dict, step: dict, ckpt: str, cores: int, extra: str, resume: bool,
                targets: str = "") -> str:
    """The bash script that runs one step inside its tmux window."""
    name = step["name"]
    smk = step["snakefile"]
    configfile = f"roasts/{r['id']}/config.yml"
    # -p/--printshellcmds: every rule's resolved shell command lands in logs/<step>.log, so a job can be re-run by hand
    # --config roast_id: resolves {roast_id} placeholders in the config (helpers/common.smk), e.g. run-scoped EOS paths
    # --jobs as well as --cores: hosts whose run_container injects a remote-executor snakemake profile
    # (falcon: software/snakemake/profiles/falcon, executor slurm) refuse to run without --jobs N.
    # On cmslpc, omit --jobs so lpc_combine's profile (jobs: 30 + local_slots=4) is not capped at 4.
    jobs_flag = "" if step["host"] == "cmslpc" else f" --jobs {cores}"
    tgts = " ".join(t for t in (step.get("targets") or "", targets or "") if t)
    # --config carries what the captured YAML deliberately does not know: which run this is
    # (from the manifest) and whose production area to write into (from ~/.config/roast/config.json).
    # More name=value pairs are safe here; a bare target is not, hence tgts above.
    settings = "".join(f" {k}={shlex.quote(v)}" for k, v in sorted(user_paths(cfg, r).items()))
    settings += train_host_setting(r)
    base = (f"./run_container snakemake -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} "
            f"--cores {cores}{jobs_flag} --printshellcmds --config roast_id={r['id']}{settings}")
    if step.get("extra"):
        base += f" {step['extra']}"
    if extra:
        base += f" {extra}"
    unlock = f"{base} --unlock || true\n" if resume else ""
    if resume:
        base += " --rerun-incomplete"
    hcfg = host_cfg(cfg, step["host"])
    ref = hcfg.get("reference", "")
    # NCSA Delta: which ACCESS project run_container charges and binds (default bjsv)
    project_env = f"export DELTA_PROJECT={shlex.quote(hcfg['project'])}" if hcfg.get("project") else ""
    host_env = _host_env_line(hcfg)
    ref_proxy = f"{ref}/proxy/x509_proxy" if ref else ""
    proxy_srcs = ['"${X509_USER_PROXY:-}"', '"$HOME/.roast/x509_proxy"']
    if ref_proxy:
        proxy_srcs.append(rq(ref_proxy))
    proxy_srcs.append('"/tmp/x509up_u$(id -u)"')
    proxy_list = " ".join(proxy_srcs)
    return textwrap.dedent(f"""\
        #!/usr/bin/env bash
        # roast {r['id']} step {name} -- generated {now()}
        # Everything lives in main() so bash parses the whole file before executing: a later
        # regeneration of this script cannot derail a run that is already in progress.
        main() {{
        cd {rq(ckpt)} || exit 97
        {project_env}
        {host_env}
        LOG=logs/{name}.log
        EXIT=logs/{name}.exit
        rm -f "$EXIT"
        echo "=== roast {r['id']} step {name} start $(date) on $(hostname) ===" | tee -a "$LOG"
        echo "=== barista $(git rev-parse --short HEAD) coffea4bees $(cd coffea4bees && git rev-parse --short HEAD) ===" | tee -a "$LOG"
        # Grid proxy: run_container binds ./proxy/x509_proxy into the container; seed it from the
        # user's standard proxy (voms-proxy-init writes /tmp/x509up_u<uid>) or the shared copy
        # `roast proxy` leaves in ~/.roast (LPC /tmp is node-local), whichever is newer than the
        # checkout's. run_container `touch`es a missing proxy, so an empty file counts as none.
        mkdir -p proxy
        for _p in {proxy_list}; do
            if [ -n "$_p" ] && [ -s "$_p" ] && voms-proxy-info -exists -valid 0:05 -file "$_p" >/dev/null 2>&1; then
                cp -f "$_p" proxy/x509_proxy && echo "=== proxy copied from $_p ===" | tee -a "$LOG"
                break
            fi
        done
        [ -s proxy/x509_proxy ] && export X509_USER_PROXY="${{PWD}}/proxy/x509_proxy"
        if [ -s proxy/kubeconfig ]; then
            export KUBECONFIG="${{PWD}}/proxy/kubeconfig"
        elif [ -s "$HOME/.kube/config" ]; then
            export KUBECONFIG="$HOME/.kube/config"
        fi
        command -v voms-proxy-info >/dev/null && voms-proxy-info --file proxy/x509_proxy --timeleft 2>/dev/null | sed 's/^/=== proxy seconds left: /' | tee -a "$LOG"
        {unlock.strip()}
        # 1. Capture visual rulegraph before execution
        echo "=== generating rulegraph SVG ===" | tee -a "$LOG"
        ./run_container snakemake --rulegraph -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} --config roast_id={r['id']}{settings} 2>/dev/null | sed -n '/^digraph /,$p' | dot -Tsvg > "logs/{name}_rulegraph.svg" 2>/dev/null || true
        # 2. Run workflow
        {base} 2>&1 | tee -a "$LOG"
        RC=${{PIPESTATUS[0]}}
        echo "=== roast {r['id']} step {name} exit $RC $(date) ===" | tee -a "$LOG"
        echo "$RC" > "$EXIT"
        if [ "$RC" = "0" ]; then
            # 3. Capture snakemake execution summary on success
            echo "=== generating snakemake execution summary ===" | tee -a "$LOG"
            ./run_container snakemake --summary -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} --config roast_id={r['id']}{settings} > "logs/{name}_summary.txt" 2>/dev/null || true
        fi
        if [ "$RC" != "0" ]; then
            echo "step {name} FAILED (rc=$RC). Shell kept open for inspection; exit to close."
            exec bash
        fi
        sleep 5
        }}
        main "$@"
    """)


def _nautilus_bootstrap_block(r: dict, ckpt: str, ref: str) -> str:
    """Build shell lines that self-bootstrap a Nautilus/GCP orchestrator Job on CephFS.

    Ensures the checkout dir exists, hardlinks non-code assets (proxy, pixi, etc.) from `ref`,
    fetches pinned barista/coffea4bees GitLab HTTPS archives if code is missing, and unpacks
    the roast's config.yml + roast.json (+ upstream roast.json) directly from an embedded
    gzipped tar bundle. Allows `roast submit --render-only` + MCP `kubectl_apply` to work
    without requiring `storage-helper` or `kubectl cp`.
    """
    import base64
    import io
    import tarfile

    rid = r["id"]
    rdir = roast_dir(rid)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname in ("config.yml", "roast.json"):
            fpath = rdir / fname
            if fpath.is_file():
                tf.add(str(fpath), arcname=f"roasts/{rid}/{fname}")
        for up in r.get("inputs", {}).get("upstream", []):
            up_id = up.get("id")
            if up_id:
                up_json = roast_dir(up_id) / "roast.json"
                if up_json.is_file():
                    tf.add(str(up_json), arcname=f"roasts/{up_id}/roast.json")
    bundle_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    barista_sha = r.get("barista", {}).get("sha", "")
    barista_web = (r.get("barista", {}).get("web") or "https://gitlab.cern.ch/cms-cmu/barista").rstrip("/")
    c4b_sha = r.get("coffea4bees", {}).get("sha", "")
    c4b_web = (r.get("coffea4bees", {}).get("web") or "https://gitlab.cern.ch/cms-cmu/coffea4bees").rstrip("/")

    indent = "                  "
    lines = [
        f"{indent}mkdir -p {shlex.quote(ckpt)}/logs {shlex.quote(ckpt)}/roasts/{shlex.quote(rid)}",
        f"{indent}cd {shlex.quote(ckpt)}",
        f"{indent}for item in proxy run_container runner.py pixi.toml pixi.lock; do",
        f"{indent}    if [ -e {shlex.quote(ref)}/\"$item\" ] && [ ! -e {shlex.quote(ckpt)}/\"$item\" ]; then",
        f"{indent}        cp -al {shlex.quote(ref)}/\"$item\" {shlex.quote(ckpt)}/\"$item\" 2>/dev/null || cp -r {shlex.quote(ref)}/\"$item\" {shlex.quote(ckpt)}/\"$item\"",
        f"{indent}    fi",
        f"{indent}done",
        f"{indent}if [ ! -s {shlex.quote(ckpt)}/proxy/x509_proxy ] && [ -s {shlex.quote(ref)}/proxy/x509_proxy ]; then",
        f"{indent}    mkdir -p {shlex.quote(ckpt)}/proxy && cp -f {shlex.quote(ref)}/proxy/x509_proxy {shlex.quote(ckpt)}/proxy/x509_proxy",
        f"{indent}fi",
    ]

    if barista_sha and barista_sha != "HEAD":
        b_url = f"{barista_web}/-/archive/{barista_sha}/barista-{barista_sha}.tar.gz"
        lines.extend([
            f"{indent}if [ ! -d {shlex.quote(ckpt)}/src ]; then",
            f"{indent}    echo \"[bootstrap] fetching barista {barista_sha[:7]} from {b_url}\"",
            f"{indent}    python3 -c 'import io, os, sys, tarfile, urllib.request; "
            f"req = urllib.request.Request(sys.argv[1], headers={{\"PRIVATE-TOKEN\": os.environ[\"GITLAB_TOKEN\"]}} if os.environ.get(\"GITLAB_TOKEN\") else {{}}); "
            f"data = urllib.request.urlopen(req, timeout=120).read(); "
            f"skip = (\"roasts/\", \"docs/\"); "
            f"tf = tarfile.open(fileobj=io.BytesIO(data), mode=\"r:gz\"); "
            f"members = []; "
            f"["
            f"(setattr(m, \"name\", m.name.split(\"/\", 1)[1]), members.append(m)) "
            f"for m in tf.getmembers() "
            f"if \"/\" in m.name and m.name.split(\"/\", 1)[1] and not m.name.split(\"/\", 1)[1].startswith(skip)"
            f"]; "
            f"tf.extractall(sys.argv[2], members=members)' {shlex.quote(b_url)} {shlex.quote(ckpt)}",
            f"{indent}fi",
        ])

    if c4b_sha and c4b_sha != "HEAD":
        c_url = f"{c4b_web}/-/archive/{c4b_sha}/coffea4bees-{c4b_sha}.tar.gz"
        lines.extend([
            f"{indent}if [ ! -d {shlex.quote(ckpt)}/coffea4bees/workflows ]; then",
            f"{indent}    echo \"[bootstrap] fetching coffea4bees {c4b_sha[:7]} from {c_url}\"",
            f"{indent}    mkdir -p {shlex.quote(ckpt)}/coffea4bees",
            f"{indent}    python3 -c 'import io, os, sys, tarfile, urllib.request; "
            f"req = urllib.request.Request(sys.argv[1], headers={{\"PRIVATE-TOKEN\": os.environ[\"GITLAB_TOKEN\"]}} if os.environ.get(\"GITLAB_TOKEN\") else {{}}); "
            f"data = urllib.request.urlopen(req, timeout=120).read(); "
            f"skip = (\"jet_clustering/\", \"archive/\", \"analysis/trigger_emulator/data/\", \"hemisphere_mixing/\"); "
            f"tf = tarfile.open(fileobj=io.BytesIO(data), mode=\"r:gz\"); "
            f"members = []; "
            f"["
            f"(setattr(m, \"name\", m.name.split(\"/\", 1)[1]), members.append(m)) "
            f"for m in tf.getmembers() "
            f"if \"/\" in m.name and m.name.split(\"/\", 1)[1] and not m.name.split(\"/\", 1)[1].startswith(skip)"
            f"]; "
            f"tf.extractall(sys.argv[2], members=members)' {shlex.quote(c_url)} {shlex.quote(ckpt)}/coffea4bees",
            f"{indent}fi",
        ])

    lines.extend([
        f"{indent}if [ -f {shlex.quote(ckpt)}/software/corenet_ref.txt ]; then",
        f"{indent}    _cn_ref=$(tr -d '[:space:]' < {shlex.quote(ckpt)}/software/corenet_ref.txt)",
        f"{indent}    if [ -n \"$_cn_ref\" ] && [ ! -d {shlex.quote(ckpt)}/.corenet/\"$_cn_ref\"/src/corenet ]; then",
        f"{indent}        if [ -d {shlex.quote(ref)}/.corenet/\"$_cn_ref\"/src/corenet ]; then",
        f"{indent}            echo \"[bootstrap] copying CoReNet $_cn_ref from reference checkout\"",
        f"{indent}            mkdir -p {shlex.quote(ckpt)}/.corenet && cp -a {shlex.quote(ref)}/.corenet/\"$_cn_ref\" {shlex.quote(ckpt)}/.corenet/\"$_cn_ref\"",
        f"{indent}        else",
        f"{indent}            echo \"[bootstrap] fetching CoReNet $_cn_ref from GitHub\"",
        f"{indent}            _cn_tmp={shlex.quote(ckpt)}/.corenet/\"$_cn_ref\".tmp.$$",
        f"{indent}            mkdir -p \"$_cn_tmp\"",
        f"{indent}            python3 -c 'import io, sys, tarfile, urllib.request; "
        f"data = urllib.request.urlopen(sys.argv[1], timeout=120).read(); "
        f"tf = tarfile.open(fileobj=io.BytesIO(data), mode=\"r:gz\"); "
        f"members = []; "
        f"["
        f"(setattr(m, \"name\", m.name.split(\"/\", 1)[1]), members.append(m)) "
        f"for m in tf.getmembers() "
        f"if \"/\" in m.name and m.name.split(\"/\", 1)[1]"
        f"]; "
        f"tf.extractall(sys.argv[2], members=members)' \"https://github.com/cms-cmu/CoReNet/archive/${{_cn_ref}}.tar.gz\" \"$_cn_tmp\" "
        f"&& mv -f \"$_cn_tmp\" {shlex.quote(ckpt)}/.corenet/\"$_cn_ref\" "
        f"|| rm -rf \"$_cn_tmp\"",
        f"{indent}        fi",
        f"{indent}    fi",
        f"{indent}fi",
    ])

    lines.append(
        f"{indent}python3 -c 'import base64, io, sys, tarfile; "
        f"tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.argv[1])), mode=\"r:gz\").extractall(sys.argv[2])' "
        f"{shlex.quote(bundle_b64)} {shlex.quote(ckpt)}"
    )
    return "\n".join(lines)


def _parse_subsample_spec(spec: str) -> list[int]:
    """Parse a subsample slice spec like '0-7', '8-15', '0,2,4', '0-3,8-11' into sorted ints."""
    indices: set[int] = set()
    tokens = [t.strip() for t in re.split(r"[\s,]+", str(spec or "").strip()) if t.strip()]
    if not tokens:
        raise ValueError(f"Empty --subsamples spec: {spec!r}")
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError(f"Invalid --subsamples range {tok!r} in {spec!r}")
            lo, hi = int(parts[0]), int(parts[1])
            if hi < lo:
                raise ValueError(f"Descending --subsamples range {tok!r} in {spec!r}")
            indices.update(range(lo, hi + 1))
        elif tok.isdigit():
            indices.add(int(tok))
        else:
            raise ValueError(f"Invalid --subsamples token {tok!r} in {spec!r}")
    return sorted(indices)


def _subsample_slug(indices: list[int]) -> str:
    """Short RFC-1123-safe slug for a subsample index list, e.g. [0..7] -> '0-7'."""
    if not indices:
        return "empty"
    if indices == list(range(indices[0], indices[-1] + 1)):
        return f"{indices[0]}-{indices[-1]}"
    return "s" + hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()[:6]


def _submit_nautilus(cfg: dict, r: dict, step: dict, ckpt: str, cores: int, args, resume: bool, targets: str = "", host: str = "", shard_tag: str = "", shard_indices: list[int] | None = None) -> None:
    host = host or step["host"]
    hc = host_cfg(cfg, host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    profile = hc.get("profile", f"software/snakemake/profiles/{host}")
    user = hc.get("user", getpass.getuser())
    base_jname = _k8s_job_name(r, step)
    if shard_tag:
        clean_shard = re.sub(r"[^a-z0-9-]", "-", shard_tag.lower()).strip("-")
        jname = f"{base_jname[:max(1, 62 - len(clean_shard))]}-{clean_shard}"[:63].strip("-")
    else:
        jname = base_jname
    ref = hc.get("reference", f"/workspace/users/{user}/barista")
    render_only = bool(getattr(args, "render_only", False))
    if not render_only:
        _ensure_storage_helper(ns, ctx=ctx, host=host)
        _push_nautilus_proxy(cfg, ns, [f"{ckpt}/proxy/x509_proxy", f"{ref}/proxy/x509_proxy"], ctx=ctx, host=host)

        # 1. Guard against double-submit
        jres = sh(k8s_cmd("get", "job", jname, "-n", ns, "-o", "json", context=ctx), check=False)
        if jres.returncode == 0:
            try:
                jinfo = json.loads(jres.stdout)
                if jinfo.get("status", {}).get("active", 0) > 0:
                    die(f"a Kubernetes Job '{jname}' for this roast is still running on {host}; refusing to double-submit")
            except Exception:
                pass
            sh(k8s_cmd("delete", "job", jname, "-n", ns, "--ignore-not-found", context=ctx), check=False)
            info(f"[{host}] removed previous job {jname}")

    name = step["name"]
    smk = step["snakefile"]
    configfile = f"roasts/{r['id']}/config.yml"
    tgts = " ".join(t for t in (step.get("targets") or "", targets or "") if t)
    settings = "".join(f" {k}={shlex.quote(v)}" for k, v in sorted(user_paths(cfg, r).items()))
    base = (f"snakemake -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} "
            f"--profile {shlex.quote(profile)} --jobs {cores} --printshellcmds --config roast_id={r['id']}{settings}")
    if step.get("extra"):
        base += f" {step['extra']}"
    if args.extra:
        extra_str = args.extra.strip()
        if "--config " in base and extra_str.startswith("--config "):
            extra_str = extra_str[len("--config "):]
        base += f" {extra_str}"
    if resume:
        base += " --rerun-incomplete"

    unlock = f"snakemake -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} --profile {shlex.quote(profile)} --unlock || true\n" if resume else ""

    extra_env_lines = [f"                  export NAUTILUS_NAMESPACE={shlex.quote(ns)}"]
    if name not in ("C", "D", "BKG_C"):
        extra_env_lines.append("                  export NAUTILUS_ALL=true")
    if hc.get("image"):
        extra_env_lines.append(f"                  export NAUTILUS_IMAGE={shlex.quote(str(hc['image']))}")
    if hc.get("analysis_image"):
        extra_env_lines.append(f"                  export NAUTILUS_ANALYSIS_IMAGE={shlex.quote(str(hc['analysis_image']))}")
    if hc.get("combine_image"):
        extra_env_lines.append(f"                  export NAUTILUS_COMBINE_IMAGE={shlex.quote(str(hc['combine_image']))}")
    if hc.get("cpu_workers"):
        extra_env_lines.append(f"                  export NAUTILUS_CPU_WORKERS={int(hc['cpu_workers'])}")
    if hc.get("cpu_mem_gb"):
        extra_env_lines.append(f"                  export NAUTILUS_CPU_MEM_GB={int(hc['cpu_mem_gb'])}")
    if "enable_cvmfs" in hc:
        extra_env_lines.append(f"                  export NAUTILUS_ENABLE_CVMFS={'true' if hc['enable_cvmfs'] else 'false'}")
    eval_cpu = cfg.get("eval_threads") or cfg.get("eval_cpu") or hc.get("eval_cpu")
    if eval_cpu:
        extra_env_lines.append(f"                  export NAUTILUS_EVAL_CPU={int(eval_cpu)}")
    eval_mem_gb = cfg.get("eval_mem_gb")
    if eval_mem_gb is None and cfg.get("eval_mem") is not None:
        eval_mem_gb = max(4, (int(cfg["eval_mem"]) + 1023) // 1024)
    if eval_mem_gb is None:
        eval_mem_gb = hc.get("eval_mem_gb")
    if eval_mem_gb:
        extra_env_lines.append(f"                  export NAUTILUS_EVAL_MEM_GB={int(eval_mem_gb)}")
    gpu_pool = str(cfg.get("gpu_pool") or hc.get("gpu_pool") or "").strip()
    if gpu_pool:
        extra_env_lines.append(f"                  export GCP_GPU_POOL={shlex.quote(gpu_pool)}")
    if host == "gcp":
        extra_env_lines.append("                  export NAUTILUS_JOB_TTL=86400")
    extra_env_block = "\n".join(extra_env_lines)

    # RFC 1123 / Kubernetes label value must be at most 63 chars
    roast_label = r["id"] if len(r["id"]) <= 63 else f"{r['id'][:50]}-{hashlib.sha256(r['id'].encode()).hexdigest()[:12]}"

    affinity_yaml = ""
    if host == "nautilus":
        affinity_yaml = """\
              affinity:
                nodeAffinity:
                  requiredDuringSchedulingIgnoredDuringExecution:
                    nodeSelectorTerms:
                    - matchExpressions:
                      - key: kubernetes.io/hostname
                        operator: NotIn
                        values:
                        - tu.gp-engine.greatplains.net
                        - k8s-chase-ci-03.calit2.optiputer.net
"""

    elif host == "gcp":
        affinity_yaml = """\
              nodeSelector:
                cloud.google.com/gke-nodepool: default-pool
"""

    orch_image = (
        hc.get("orchestrator_image")
        or ("docker.io/snakemake/snakemake:v9.27.0" if host == "gcp" else hc.get("image"))
        or "docker.io/snakemake/snakemake:v9.27.0"
    )
    if orch_image != "docker.io/snakemake/snakemake:v9.27.0":
        orch_setup = (
            "                  source /entrypoint.sh 2>/dev/null || true\n"
            "                  if ! command -v snakemake >/dev/null 2>&1 || ! python3 -c \"import snakemake_executor_plugin_cluster_generic\" >/dev/null 2>&1; then\n"
            "                      pip install --no-cache-dir --quiet snakemake==9.27.0 snakemake-executor-plugin-cluster-generic\n"
            "                  fi"
        )
    else:
        orch_setup = "                  pip install --no-cache-dir --quiet snakemake-executor-plugin-cluster-generic fsspec fsspec-xrootd"

    bootstrap_block = _nautilus_bootstrap_block(r, ckpt, ref)
    req_cpu = "1" if host == "gcp" else "2"
    ttl_yaml = "          ttlSecondsAfterFinished: 86400\n" if host == "gcp" else ""

    # 2. Build Job manifest
    manifest = textwrap.dedent(f"""\
        apiVersion: batch/v1
        kind: Job
        metadata:
          name: {jname}
          namespace: {ns}
          labels:
            roast: "{roast_label}"
            step: "{name}"
            app: "roast-runner"
        spec:
          backoffLimit: 3
{ttl_yaml}          template:
            metadata:
              labels:
                roast: "{roast_label}"
                step: "{name}"
            spec:
              restartPolicy: Never
              serviceAccountName: roast-runner
{affinity_yaml}              containers:
              - name: orchestrator
                image: {orch_image}
                imagePullPolicy: Always
                env:
                - name: GITLAB_TOKEN
                  valueFrom:
                    secretKeyRef:
                      name: gitlab-archive-token
                      key: token
                      optional: true
                workingDir: /workspace
                command: ["bash", "-c"]
                args:
                - |
                  set -e
                  echo "=== roast {r['id']} step {name} start $(date) on {host} ==="
{bootstrap_block}
{orch_setup}
                  mkdir -p /etc/grid-security && ln -sfn /workspace/shared/certificates /etc/grid-security/certificates
                  export X509_CERT_DIR=/etc/grid-security/certificates
                  if [ -s "$PWD/proxy/x509_proxy" ]; then
                      install -m 600 "$PWD/proxy/x509_proxy" /tmp/x509_proxy
                      export X509_USER_PROXY=/tmp/x509_proxy
                  else
                      export X509_USER_PROXY="$PWD/proxy/x509_proxy"
                  fi
                  export PATH=/workspace/shared/bin:$PATH
                  export NAUTILUS_WORKDIR={ckpt}
{extra_env_block}
                  export CLASSIFIER_CONFIG_PATHS=coffea4bees
                  export ROAST_ID="{r['id']}"
                  export ROAST_STEP="{name}"
                  cd {ckpt}
                  if [ -d "$PWD/CoReNet/src/corenet" ]; then
                      export PYTHONPATH="$PWD/CoReNet/src:${{PYTHONPATH:-}}"
                  elif [ -f "$PWD/software/corenet_ref.txt" ]; then
                      _cn_ref=$(tr -d '[:space:]' < "$PWD/software/corenet_ref.txt")
                      if [ -n "$_cn_ref" ] && [ -d "$PWD/.corenet/${{_cn_ref}}/src/corenet" ]; then
                          export PYTHONPATH="$PWD/.corenet/${{_cn_ref}}/src:${{PYTHONPATH:-}}"
                      fi
                  fi
                  mkdir -p logs
                  LOG=logs/{name}.log
                  EXIT=logs/{name}.exit
                  rm -f "$EXIT"
                  rm -rf .snakemake/locks/* 2>/dev/null || true
                  mkdir -p .snakemake/locks
                  {unlock}
                  snakemake --rulegraph -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} --profile {shlex.quote(profile)} 2>/dev/null | sed -n '/^digraph /,$p' | dot -Tsvg > "logs/{name}_rulegraph.svg" 2>/dev/null || true
                  {base} 2>&1 | tee "$LOG"
                  RC=${{PIPESTATUS[0]}}
                  echo "$RC" > "$EXIT"
                  if [ "$RC" = "0" ]; then
                      snakemake --summary -s {shlex.quote(smk)} {tgts + ' ' if tgts else ''}--configfile {configfile} --profile {shlex.quote(profile)} > "logs/{name}_summary.txt" 2>/dev/null || true
                  fi
                  echo "=== roast {r['id']} step {name} exit $RC $(date) ===" | tee -a "$LOG"
                  exit $RC
                resources:
                  limits:
                    cpu: "2"
                    memory: "4Gi"
                  requests:
                    cpu: "{req_cpu}"
                    memory: "4Gi"
                volumeMounts:
                - mountPath: /workspace
                  name: ceph-storage
              volumes:
              - name: ceph-storage
                persistentVolumeClaim:
                  claimName: cms-cmu-storage
    """)

    manifest_name = f"job_{name}_{shard_tag}.yaml" if shard_tag else f"job_{name}.yaml"
    manifest_path = roast_dir(r["id"]) / manifest_name
    manifest_path.write_text(manifest)

    cfg_sha = sha256_file(roast_dir(r["id"]) / "config.yml")
    cfg_changed = cfg_sha != r["config"]["sha256"]
    if cfg_changed:
        r["config"]["sha256"] = cfg_sha
        log_event(r, "config-edited", sha256=cfg_sha[:12])

    if not render_only:
        # Sync code at pinned roast SHAs to cluster shared storage if not already present
        has_code = sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "test", "-d", f"{ckpt}/coffea4bees", context=ctx), check=False)
        if has_code.returncode != 0:
            _sync_nautilus_code(cfg, r, ckpt, host=host)

        # 3. Apply manifest
        res = sh(k8s_cmd("apply", "--validate=false", "-f", str(manifest_path), context=ctx), check=False)
        if res.returncode != 0:
            die(f"failed to submit Kubernetes Job to {host}: {res.stderr.strip()}")
        print(res.stdout.strip())

        # 4. Sync updated config.yml to shared storage if changed
        if cfg_changed:
            sh(k8s_cmd("cp", str(roast_dir(r["id"]) / "config.yml"),
                       f"{ns}/storage-helper:{ckpt}/roasts/{r['id']}/config.yml", context=ctx), check=False)

    run_rec = {
        "ts": now(), "cores": cores, "extra": args.extra or "",
        "targets": targets or "", "dry_run": bool(args.dry_run),
        "test": bool(args.test), "resume": resume,
        "job_name": jname, "namespace": ns, "host": host, "config_sha256": cfg_sha[:12],
    }
    if shard_tag:
        run_rec["shard"] = shard_tag
    if shard_indices is not None:
        run_rec["subsamples"] = shard_indices
        step.setdefault("shards", {})[shard_tag] = run_rec
    step.setdefault("runs", []).append(run_rec)
    log_event(r, "resume" if resume else "submit", step=name, host=host)
    save_roast(r)
    if render_only:
        info(f"[{host}] rendered Kubernetes Job manifest (render-only): {manifest_path}")
        info(f"[{host}] job={jname}  namespace={ns}  (apply via kubernetes MCP kubectl_apply)")
    else:
        info(f"[{host}] launched Kubernetes Job {jname}")
        info(f"attach: {TOOL} attach {r['id']} --step {name}    |    {TOOL} status {r['id']}")


def _krb_refresh_script(warn_hours: int = 12) -> str:
    """Bash that points every tmux session on an LPC node at the freshest Kerberos ticket.

    A tmux session keeps the KRB5CCNAME of the ssh login that created it, and LPC tickets are not
    renewable, so a long-lived roast session (and the dask daemon in it) ends up on an expired
    cache: condor submission then fails with SECMAN:2011 and the step stalls. Copy the newest
    valid /tmp/krb5cc_<uid>* over each older session cache (running processes keep their path)
    and warn when even the newest ticket expires soon.
    """
    return textwrap.dedent(f"""\
        best=""
        for c in /tmp/krb5cc_$(id -u)*; do
            [ -f "$c" ] && [ -O "$c" ] && klist -s -c "FILE:$c" 2>/dev/null || continue
            if [ -z "$best" ] || [ "$c" -nt "$best" ]; then best="$c"; fi
        done
        if [ -z "$best" ]; then
            echo "WARNING: no valid Kerberos ticket on $(hostname); condor submission will fail -- kinit there first"
        else
            for s in $(tmux list-sessions -F '#S' 2>/dev/null); do
                cur=$(tmux show-environment -t "$s" KRB5CCNAME 2>/dev/null | sed -n 's/^KRB5CCNAME=\\(FILE:\\)\\{{0,1\\}}//p')
                if [ -z "$cur" ]; then
                    tmux set-environment -t "$s" KRB5CCNAME "FILE:$best"
                elif [ "$cur" != "$best" ] && {{ [ ! -e "$cur" ] || {{ [ -O "$cur" ] && [ "$best" -nt "$cur" ]; }}; }}; then
                    cp -p "$best" "$cur" && echo "kerberos: refreshed tmux session $s cache $cur"
                fi
            done
            left=$(( $(date -d "$(klist -c "FILE:$best" 2>/dev/null | awk '/krbtgt\\//{{print $3" "$4; exit}}')" +%s 2>/dev/null || echo 0) - $(date +%s) ))
            echo "kerberos: newest ticket $best, $(( left / 3600 ))h left"
            if [ "$left" -lt {warn_hours * 3600} ]; then
                echo "WARNING: the Kerberos ticket on $(hostname) expires in under {warn_hours}h and is not renewable; kinit there before a long step"
            fi
        fi
    """)


def _lxplus_tmux_server_script(session: str) -> str:
    """Bash that makes sure the roast tmux server of an lxplus node is running, with `session`.

    lxplus ends every process of a login session when the session closes (KillUserProcesses=yes),
    and drops the session's AFS token. So the server is started once, outside the login session:
    in a systemd user scope (kept alive by linger) and in its own PAG holding its own AFS token.
    Every roast window on the node is then a child of that server and outlives the ssh that
    opened it. The node's Kerberos cache (/run/user/<uid>/krb5cc) is shared by all logins.
    """
    tmux = _tmux("lxplus")
    start = f"{tmux} new-session -d -s {shlex.quote(session)} -n hub"
    return textwrap.dedent(f"""\
        if ! {tmux} list-sessions >/dev/null 2>&1; then
            if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != "yes" ]; then
                loginctl enable-linger "$USER" 2>/dev/null || echo "WARNING: could not enable linger for $USER on $(hostname): the roast would die at logout (run: loginctl enable-linger)"
            fi
            if command -v pagsh >/dev/null 2>&1 && command -v systemd-run >/dev/null 2>&1; then
                KRB5CCNAME="${{KRB5CCNAME:-FILE:/run/user/$(id -u)/krb5cc}}" pagsh -c {shlex.quote(f'aklog 2>/dev/null; exec systemd-run --user --scope --quiet --unit "roast-tmux-$(date +%s)" -- {start}')}
                echo "started the roast tmux server on $(hostname) (own PAG and systemd scope)"
            else
                echo "WARNING: no pagsh/systemd-run on $(hostname): starting tmux in the login session, it will not survive a logout"
                {start}
            fi
        fi
        {tmux} has-session -t {shlex.quote(session)} 2>/dev/null || {start}
    """)


def _lxplus_refresh_script(warn_hours: int = 12) -> str:
    """Bash that renews the AFS token of the roast tmux server on an lxplus node, and reports the
    Kerberos ticket it lives on.

    The ticket cache of a node is one file for all the logins of a user, and every roast command
    delegates the caller's ticket when it connects: so a `roast status` from a machine with a
    fresh ticket is what keeps a long step alive. The AFS token is per PAG and does not follow:
    aklog has to run inside the server's PAG, which `tmux run-shell` does.
    """
    tmux = _tmux("lxplus")
    return textwrap.dedent(f"""\
        if klist -s 2>/dev/null; then
            {tmux} run-shell -b 'aklog >/dev/null 2>&1' 2>/dev/null || true
            left=$(( $(date -d "$(klist 2>/dev/null | awk '/krbtgt\\//{{print $3" "$4; exit}}')" +%s 2>/dev/null || echo 0) - $(date +%s) ))
            echo "kerberos: ticket on $(hostname -s), $(( left / 3600 ))h left"
            if [ "$left" -lt {warn_hours * 3600} ]; then
                echo "WARNING: the Kerberos ticket on $(hostname) expires in under {warn_hours}h: run a {TOOL} command (status) from a machine with a fresh ticket, or kinit there, before it does"
            fi
        else
            echo "WARNING: no valid Kerberos ticket on $(hostname): AFS, EOS and condor submission will fail -- kinit there (or ssh in with a delegated ticket)"
        fi
    """)


def _submit(args, resume: bool) -> None:
    cfg = load_config()
    r = load_roast(args.id)
    target_step = args.step

    subsamples_spec = getattr(args, "subsamples", None)
    shard_indices: list[int] | None = None
    shard_tag = ""
    if subsamples_spec:
        try:
            shard_indices = _parse_subsample_spec(subsamples_spec)
        except ValueError as e:
            die(str(e))

    # If user requests step C or BKG_C, check if GPU training is already exit 0 and C4 needs to run
    if target_step in ("C", "BKG_C") and not getattr(args, "render_only", False) and not shard_indices:
        c_step = next((s for s in r.get("steps", []) if s["name"] == target_step), None)
        c4_name = "C4" if target_step == "C" else "BKG_C4"
        c4_step = next((s for s in r.get("steps", []) if s["name"] == c4_name), None)
        if c_step and c4_step:
            c_host = c_step.get("host", "")
            c_done = False
            c_runs = [run for run in c_step.get("runs", []) if not run.get("dry_run")]
            if c_runs:
                if c_host in K8S_HOSTS:
                    hc_n = host_cfg(cfg, c_host)
                    ns = hc_n.get("namespace", "cms-cmu")
                    ctx = hc_n.get("context", "")
                    jname = c_runs[-1].get("job_name") or _k8s_job_name(r, c_step)
                    res = sh(k8s_cmd("get", "job", jname, "-n", ns, "-o", "jsonpath={.status.succeeded}", context=ctx), check=False)
                    if res.returncode == 0 and res.stdout.strip() == "1":
                        c_done = True
                elif c_host in r.get("hosts", {}):
                    ckpt_c = r["hosts"][c_host]["checkout"]
                    c_ssh = r["hosts"][c_host].get("ssh") or c_host
                    res = sh(["ssh", *ssh_opts(c_ssh), c_ssh,
                             f"test -f {shlex.quote(ckpt_c)}/logs/{target_step}.exit && cat {shlex.quote(ckpt_c)}/logs/{target_step}.exit"], check=False)
                    if res.returncode == 0 and res.stdout.strip() == "0":
                        c_done = True

            if c_done:
                c4_done = False
                c4_host = c4_step.get("host", "cmslpc")     # cmslpc by default, lxplus for an lxplus roast
                if c4_host in r.get("hosts", {}):
                    ckpt_c4 = r["hosts"][c4_host]["checkout"]
                    c4_ssh = r["hosts"][c4_host].get("ssh") or c4_host
                    res = sh(["ssh", *ssh_opts(c4_ssh), c4_ssh,
                             f"test -f {shlex.quote(ckpt_c4)}/logs/{c4_name}.exit && cat {shlex.quote(ckpt_c4)}/logs/{c4_name}.exit"], check=False)
                    if res.returncode == 0 and res.stdout.strip() == "0":
                        c4_done = True
                if not c4_done:
                    info(f"Step {target_step} (GPU training on {c_host}) is already complete (exit 0). Proceeding with {c4_name} (FvT closure on {c4_host})...")
                    target_step = c4_name

    for key, what in (("train_on", "trainings"), ("eval_on", "evaluations")):
        if getattr(args, key, None):
            new = "" if getattr(args, key) == "host" else getattr(args, key)
            if (r.get(key) or "") != new:
                r[key] = new
                log_event(r, key, host=new or "step host")
                save_roast(r)
                where = new or "each step's own host"
                info(f"classifier {what} of {r['id']} now run on {where}")
    step = find_step(r, target_step)
    host = getattr(args, "host", None) or step["host"]
    if shard_indices is not None:
        shard_tag = f"{host}_{_subsample_slug(shard_indices)}"
    hc = host_cfg(cfg, host)
    if (r.get("train_on") or r.get("eval_on")) and host in K8S_HOSTS:
        die(f"--train-on/--eval-on {r.get('train_on') or r.get('eval_on')} need a driver that can reach ORCHARD "
            f"(gcloud) or the Delta spool (EOS); step {step['name']} runs on {host}. Use falcon or cmslpc for "
            f"this step, or `--train-on host --eval-on host`")
    if host == "cmslpc" and step["name"] in ("C", "D", "BKG_C") and not (r.get("train_on") and r.get("eval_on")):
        die(f"step {step['name']} on cmslpc has no GPU of its own: it needs `--train-on orchard --eval-on orchard` "
            f"(or delta)")
    if host not in r["hosts"]:
        die(f"roast not checked out on {host}; run `{TOOL} checkout {r['id']} --host {host}`")
    ckpt = r["hosts"][host]["checkout"]

    if step["name"] == "F":
        cfg_path = roast_dir(r["id"]) / "config.yml"
        if cfg_path.exists():
            try:
                import yaml
                captured_wf = yaml.safe_load(cfg_path.read_text())
                if isinstance(captured_wf, dict):
                    check_friend_wiring(r.get("steps", []), captured_wf)
            except Exception as e:
                pass
    target = roast_ssh(cfg, r, host) if host not in K8S_HOSTS else ""
    cores = args.cores or hc.get("cores", 4)
    extra = args.extra
    targets = getattr(args, "targets", None)
    if resume and extra is None and not args.test and not args.dry_run and step.get("runs"):
        # resume repeats the snakemake args of the last REAL submit: skip dry runs (-n) and test
        # slices, and take the user's extra args only (not the -n / test flags roast appended).
        # (Replaying a `submit -n` here once turned a resume into a 12-second no-op.)
        for run in reversed(step["runs"]):
            if run.get("dry_run") or run.get("test") or "-n" in (run.get("extra") or "").split():
                continue
            extra = run.get("user_extra", run.get("extra", ""))
            cores = args.cores or run.get("cores", cores)
            break
    if resume and targets is None and step.get("runs"):
        # Targets are reused even when --extra is given: a resume that adds e.g. --forcerun must
        # still stop at the sub-step the last real run targeted, not run the whole workflow.
        for run in reversed(step["runs"]):
            if run.get("dry_run") or run.get("test") or "-n" in (run.get("extra") or "").split():
                continue
            targets = run.get("targets", "")
            break
    user_extra = extra or ""
    parts = [extra or ""]
    if shard_indices is not None:
        idx_str = " ".join(str(i) for i in shard_indices)
        parts.append(f'--config subsample_indices="{idx_str}" pilot_gate=false')
    if args.test:
        parts.append("--config test=true")             # workflows' small-slice mode (local execution, few files)
        # Keep test outputs out of the real output_path, otherwise snakemake later sees the
        # test files as up-to-date targets and the full run is "Nothing to be done".
        m = re.search(r'^output_path:\s*["\']?([^"\'\s#]+)', (roast_dir(r["id"]) / "config.yml").read_text(), re.M)
        if m:
            test_path = m.group(1).rstrip("/") + "_test/"
            parts.append(f"output_path={test_path}")
            info(f"test outputs go to {test_path}")
        else:
            info("WARNING: no top-level output_path in the captured config; test outputs share the real output dir")
    if args.dry_run:
        parts.append("-n")                             # snakemake dry run: plan only, nothing produced
    args.extra = " ".join(x for x in parts if x).strip()

    if host in K8S_HOSTS:
        _submit_nautilus(cfg, r, step, ckpt, cores, args, resume, targets or "", host=host, shard_tag=shard_tag, shard_indices=shard_indices)
        return

    if host == "cmslpc":
        local_kube = Path.home() / ".kube" / "config"
        if local_kube.is_file():
            sh(["scp", "-q", "-p", *ssh_opts(target), str(local_kube), f"{target}:{ckpt}/proxy/kubeconfig"], check=False)

    session = _tmux_session(r)
    window = _window_name(r, step)
    driver_pat = f"snakemake.*roasts/{r['id']}/config.yml"
    # Guard FIRST, before touching any file on the host: a live snakemake driver for this roast means
    # "running" (refuse); a window without a driver is a finished or derailed step and is closed.
    tmux = _tmux(host)
    # lxplus: the session lives in roast's own tmux server, started outside the login session
    open_session = (_lxplus_tmux_server_script(session) if host == "lxplus" else
                    f"tmux has-session -t {session} 2>/dev/null || tmux new-session -d -s {session} -n hub\n")
    guard = open_session + textwrap.dedent(f"""\
        if pgrep -u "$USER" -f {shlex.quote(driver_pat)} >/dev/null 2>&1; then
            echo "a snakemake driver for this roast is still running on $(hostname); refusing to double-submit" >&2
            exit 3
        fi
        if {tmux} list-windows -t {session} -F '#W' 2>/dev/null | grep -qx {shlex.quote(window)}; then
            {tmux} kill-window -t {session}:{shlex.quote(window)}
            if [ -f {rq(ckpt)}/logs/{step['name']}.exit ]; then
                echo "closed finished window {window} (exit=$(cat {rq(ckpt)}/logs/{step['name']}.exit))"
            else
                echo "closed stale window {window} (no driver process, no exit file)"
            fi
        fi
        if {tmux} list-windows -t {TMUX_SESSION} -F '#W' 2>/dev/null | grep -qx {shlex.quote(window)}; then
            {tmux} kill-window -t {TMUX_SESSION}:{shlex.quote(window)} 2>/dev/null || true
        fi
    """)
    if host == "cmslpc":
        guard += _krb_refresh_script()
    elif host == "lxplus":
        guard += _lxplus_refresh_script()
    res = ssh_run(target, guard, check=False)
    if res.returncode == 255:
        # The node this roast was placed on is unreachable.  Its filesystem is shared, so
        # go back through the gateway, take whichever node it gives, and re-pin the roast.
        gateway = resolve_ssh(hc)
        probe = ssh_run(gateway, "hostname -f", check=False) if gateway != target else None
        if probe is not None and probe.returncode == 0 and probe.stdout.strip():
            target = f"{target.split('@')[0]}@{probe.stdout.strip()}"
            info(f"[{host}] {r['hosts'][host]['ssh']} is unreachable; moving this roast to {probe.stdout.strip()}")
            r["hosts"][host]["ssh"] = target
            log_event(r, "repin", host=host, node=probe.stdout.strip())
            save_roast(r)
            res = ssh_run(target, guard, check=False)
    if res.returncode != 0:
        die(res.stderr.strip() or res.stdout.strip())
    if res.stdout.strip():
        print(res.stdout.strip())
    script = _run_script(cfg, r, step, ckpt, cores, args.extra, resume, targets or "")
    local = roast_dir(r["id"]) / f"run_{step['name']}.sh"
    local.write_text(script)
    # Re-ship the whole roast dir: the captured config.yml may have been edited since checkout.
    scp_to(target, sorted(p for p in roast_dir(r["id"]).iterdir() if p.is_file()), f"{ckpt}/roasts/{r['id']}/")
    remote = textwrap.dedent(f"""\
        set -e
        SCRIPT={rq(f"{ckpt}/roasts/{r['id']}/run_{step['name']}.sh")}
        chmod +x "$SCRIPT"
        {tmux} new-window -d -t {session} -n {shlex.quote(window)} "bash $SCRIPT"
        echo "launched tmux {session}:{window}"
    """)
    res = ssh_run(target, remote, check=False)
    if res.returncode != 0:
        die(res.stderr.strip() or res.stdout.strip())
    print(res.stdout.strip())
    paths = user_paths(cfg, r)
    if paths and r.get("user_paths") != paths:
        r["user_paths"] = paths          # where this run writes; the captured config stays user-neutral
    cfg_sha = sha256_file(roast_dir(r["id"]) / "config.yml")
    if cfg_sha != r["config"]["sha256"]:
        info("captured config.yml changed since `new`; recording the new sha256")
        r["config"]["sha256"] = cfg_sha
        log_event(r, "config-edited", sha256=cfg_sha[:12])
    run_rec = {"ts": now(), "cores": cores, "extra": args.extra or "", "user_extra": user_extra,
               "targets": targets or "",
               "dry_run": bool(args.dry_run), "test": bool(args.test), "resume": resume,
               "window": window, "ssh": target, "host": host, "config_sha256": cfg_sha[:12]}
    if shard_tag:
        run_rec["shard"] = shard_tag
    if shard_indices is not None:
        run_rec["subsamples"] = shard_indices
        step.setdefault("shards", {})[shard_tag] = run_rec
    step.setdefault("runs", []).append(run_rec)
    log_event(r, "resume" if resume else "submit", step=step["name"], host=host)
    save_roast(r)
    info(f"attach: ssh -t {target} {tmux} attach -t {session}    |    {TOOL} status {r['id']}")


# Lines worth seeing when scanning a step's log for what went wrong. `Traceback` is deliberately
# absent: dask tears its client down noisily at the end of every successful job, so matching it
# buries the real failures under a dozen benign stacks per wave of jobs.
_LOG_ERROR_RE = (r"Error in rule|WorkflowError|LockException|[A-Za-z]*Error:|"
                 r"Missing(Output|Input)Exception|"
                 r"Exiting because a job execution failed|Removing output files of failed job|"
                 r"JOB EXECUTION FAILED|exited with non-zero|unbound variable|"
                 r"Killed|Out of memory|Segmentation fault|Cutflow check MISMATCH|=== roast .* exit ")


def cmd_log(args) -> None:
    """Show, follow or summarise a step's log without taking over the terminal.

    `attach` needs the tmux window to still exist and replaces this process; `status` shows only
    the last line. This is the in-between: read the log of a finished or running step, over ssh.
    """
    cfg = load_config()
    r = load_roast(args.id)
    step = find_step(r, args.step)
    if step["host"] in K8S_HOSTS:
        hc = host_cfg(cfg, step["host"])
        ns = hc.get("namespace", "cms-cmu")
        ctx = hc.get("context", "")
        jname = _k8s_job_name(r, step)
        if args.follow:
            info(f"following {step['host']} job {jname} in namespace {ns} (ctrl-c to stop)")
            cmd = k8s_cmd("logs", f"job/{jname}", "-n", ns, "-f", context=ctx)
            os.execvp(cmd[0], cmd)
        cmd = k8s_cmd("logs", f"job/{jname}", "-n", ns, f"--tail={int(args.lines)}", context=ctx)
        res = sh(cmd, check=False)
        out = (res.stdout or res.stderr or "").strip()
        if out:
            print(out)
        else:
            info(f"no logs found for job {jname} in namespace {ns}")
        return

    target = roast_ssh(cfg, r, step["host"])
    log = f"{checkout_path(cfg, r, step['host'])}/logs/{step['name']}.log"

    # Everything after the last start marker, i.e. the most recent run of this step rather than
    # the whole history of resubmissions appended to the same file.
    since_start = f"tac {rq(log)} | sed '/=== roast .* start /q' | tac"

    if args.follow:
        info(f"following {step['host']}:{log}  (ctrl-c to stop)")
        cmd = f"tail -n {int(args.lines)} -F {rq(log)}"
        if args.errors:
            cmd += f" | grep -E --line-buffered {shlex.quote(_LOG_ERROR_RE)}"
        os.execvp("ssh", ["ssh", "-t", *ssh_opts(target), target, cmd])

    if args.stats:
        # The last "Job stats:" block: the job counts and the reasons snakemake gives for them.
        # This is the only place a dry run's job count appears -- it prints no progress lines, so
        # `status` shows an empty progress column for one.
        script = (f"awk '/^Job stats:/{{n=NR}} {{a[NR]=$0}} "
                  f"END{{if(!n){{print \"no Job stats block in this run\"; exit}} "
                  f"for(i=n;i<=NR;i++) print a[i]}}' <({since_start})")
    elif args.errors:
        script = f"({since_start}) | grep -E {shlex.quote(_LOG_ERROR_RE)} || echo 'no failures in the last run'"
    else:
        script = f"({since_start}) | tail -n {int(args.lines)}"

    res = ssh_run(target, f"set -o pipefail\n{script}\n", check=False)
    out = (res.stdout or "").rstrip()
    if out:
        print(out)
    elif res.returncode != 0:
        die((res.stderr or "").strip() or f"could not read {log} on {step['host']}")
    else:
        info(f"{log} is empty on {step['host']}")


def cmd_attach(args) -> None:
    """Replace this process with `ssh -t <host> tmux attach -t roast`, selecting the step's window."""
    cfg = load_config()
    window, r = None, None
    if args.id:
        r = load_roast(args.id)
        if args.step:
            step = find_step(r, args.step)
            host = step["host"]
            runs = step.get("runs", [])
            window = runs[-1]["window"] if runs else None
        else:
            host = args.host or (r["steps"][0]["host"] if len({s["host"] for s in r["steps"]}) == 1 else None)
            if host is None:
                die("roast spans several hosts; give --step or --host")
            # newest submitted step on that host
            for s in reversed(r["steps"]):
                if s["host"] == host and s.get("runs"):
                    window = s["runs"][-1]["window"]
                    break
    elif args.host:
        host = args.host
    else:
        die("give a roast id, or --host")

    if host in K8S_HOSTS:
        hc = host_cfg(cfg, host)
        ns = hc.get("namespace", "cms-cmu")
        ctx = hc.get("context", "")
        target_step = None
        if args.id and args.step:
            target_step = find_step(r, args.step)
        elif r:
            for s in reversed(r["steps"]):
                if s["host"] == host and s.get("runs"):
                    target_step = s
                    break
            if not target_step:
                target_step = next((s for s in r["steps"] if s["host"] == host), None)
        if not target_step:
            die(f"no {host} step found to attach")
        jname = _k8s_job_name(r, target_step)
        info(f"attaching to {host} job {jname} in namespace {ns}")
        cmd = k8s_cmd("logs", f"job/{jname}", "-n", ns, "-f", context=ctx)
        os.execvp(cmd[0], cmd)

    target = roast_ssh(cfg, r, host) if r else resolve_ssh(host_cfg(cfg, host))
    session = _tmux_session(r)
    tm = _tmux(host)
    if window:
        tmux = f"{tm} attach -t {session} \\; select-window -t {shlex.quote(window)} 2>/dev/null || {tm} attach -t {TMUX_SESSION} \\; select-window -t {shlex.quote(window)}"
    else:
        tmux = f"{tm} attach -t {session} 2>/dev/null || {tm} attach -t {TMUX_SESSION}"
    info(f"ssh -t {target} {tmux}")
    os.execvp("ssh", ["ssh", "-t", *ssh_opts(target), target, tmux])


def _proxy_install_script(paths: list[str], seconds_left: int = 0) -> str:
    """Bash that installs the grid proxy arriving on stdin at each of `paths` (bash words).

    A copy that outlives the incoming proxy (`seconds_left`) is kept: someone made a fresher one
    on that host, and the weekly push must not shorten it.

    A path under a directory that does not exist is skipped rather than created: a missing
    reference tree means the host is not set up, and a stray proxy/ there would only mislead.
    rm before cp: a checkout's proxy/x509_proxy can be a hard link into the reference tree.
    """
    return f"""
        set -e; umask 077
        t=$(mktemp); trap 'rm -f "$t"' EXIT; cat > "$t"
        [ -s "$t" ] || {{ echo "empty proxy on stdin" >&2; exit 4; }}
        n=0
        for p in {" ".join(paths)}; do
            d=$(dirname "$p")
            [ -d "$(dirname "$d")" ] || {{ echo "skipped $p (no $(dirname "$d"))"; continue; }}
            if [ {int(seconds_left)} -gt 0 ] && [ -s "$p" ] && openssl x509 -noout -checkend {int(seconds_left)} -in "$p" >/dev/null 2>&1; then
                echo "kept $p (longer-lived than the incoming proxy)"; n=$((n+1)); continue
            fi
            mkdir -p "$d" && rm -f "$p" && cp "$t" "$p" && chmod 600 "$p" && echo "wrote $p" && n=$((n+1))
        done
        [ "$n" -gt 0 ]
    """


def _proxy_transport(host: str, hc: dict) -> tuple[list[str] | None, list[str]]:
    """(command prefix that runs one bash script argument on `host`, proxy paths there).

    Three kinds of host: ssh (cmslpc, falcon, bridges2, ...), a Google Cloud VM reached with
    `gcloud compute ssh` through IAP (CMU ORCHARD: {"gcloud": {"instance", "zone", "project"}}),
    and Nautilus, where the proxy lives on CephFS and is written through the storage-helper pod.
    Every ssh-like host gets ~/.roast/x509_proxy (what the launchers and EOS commands look for)
    and <reference>/proxy/x509_proxy (what run_container binds); Nautilus has no home.
    """
    ref = hc.get("reference")
    ref_proxy = [rq(f"{ref.rstrip('/')}/proxy/x509_proxy")] if ref else []
    if "gcloud" in hc:
        g = hc["gcloud"]
        cmd = ["gcloud", "compute", "ssh", g["instance"], "--tunnel-through-iap", "--quiet"]
        for k in ("zone", "project"):
            if g.get(k):
                cmd += [f"--{k}", g[k]]
        return [*cmd, "--command"], ['"$HOME/.roast/x509_proxy"', *ref_proxy]
    if "ssh" in hc:
        target = resolve_ssh(hc)
        return ["ssh", *ssh_opts(target), target], ['"$HOME/.roast/x509_proxy"', *ref_proxy]
    if host in K8S_HOSTS or "namespace" in hc:
        return [*k8s_cmd("exec", "-i", "storage-helper", "-n", hc.get("namespace", "cms-cmu"), "--", "sh", "-c", context=hc.get("context", "")), None], ref_proxy
    return None, []


def _proxy_run(prefix: list, script: str, input: bytes | None = None) -> subprocess.CompletedProcess:
    """Run a bash script through a transport from _proxy_transport, bytes in and out."""
    if prefix[-1] is None:      # kubectl exec: the script is its own argv entry, no remote shell to quote for
        cmd = [*prefix[:-1], script]
    else:                       # ssh and gcloud hand one string to the remote login shell
        cmd = [*prefix, f"bash -c {shlex.quote(script)}"]
    try:
        return subprocess.run(cmd, input=input, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(cmd, 255, b"", str(e).encode())


def _proxy_push(cfg: dict, source: str, only: list[str] | None = None) -> int:
    """Copy the shared proxy on `source` to every configured host (on `source` itself that fills
    <reference>/proxy). Returns the number of hosts that did not get it; an unreachable host is
    reported, not fatal -- the others still do."""
    src_prefix, _ = _proxy_transport(source, host_cfg(cfg, source))
    got = _proxy_run(src_prefix, f"cat {SHARED_PROXY}")
    left = _proxy_hours_left(got.stdout)
    if got.returncode != 0 or left <= 0:
        die(f"no valid proxy at {SHARED_PROXY} on {source} "
            f"({got.stderr.decode(errors='replace').strip() or 'expired or absent'}); run `{TOOL} proxy` first")
    hosts = [h for h in cfg["hosts"] if not only or h in only]
    for h in only or []:
        if h not in cfg["hosts"]:
            die(f"host '{h}' not in {CONFIG_PATH}")
    failed = 0
    print(f"grid proxy from {source}: {left:.0f} h left")
    for host in hosts:
        if _host_is_template(cfg["hosts"][host]):
            if only:
                print(f"  {host:10s} skipped (not set up in {CONFIG_PATH}: still the <user> template)")
            continue
        prefix, paths = _proxy_transport(host, cfg["hosts"][host])
        if prefix is None or not paths:
            print(f"  {host:10s} skipped (no ssh, gcloud or namespace in its config)")
            continue
        res = _proxy_run(prefix, _proxy_install_script(paths, int(left * 3600)), input=got.stdout)
        out = res.stdout.decode(errors="replace").strip().splitlines()
        if res.returncode == 0:
            print(f"  {host:10s} ok      " + "; ".join(out))
        else:
            failed += 1
            err = (res.stderr.decode(errors="replace").strip().splitlines() or out or ["no output"])[-1]
            print(f"  {host:10s} FAILED  {err}")
    return failed


def _proxy_check_others(cfg: dict, source: str) -> None:
    """Time left on the copies `roast proxy` distributes."""
    for host, hc in cfg["hosts"].items():
        if host == source or _host_is_template(hc):
            continue
        prefix, paths = _proxy_transport(host, hc)
        if prefix is None or not paths:
            continue
        print(f"{host}:")
        for p in paths:
            res = _proxy_run(prefix, f"cat {p} 2>/dev/null")
            left = _proxy_hours_left(res.stdout)
            state = f"{left:.0f} h left" if left > 0 else ("expired or absent" if res.returncode in (0, 1) else "unreachable")
            print(f"  {state:18s} {p}")


def cmd_proxy(args) -> None:
    """Create (interactively) or check the grid proxy, and copy it to the other hosts.

    voms-proxy-init writes /tmp/x509up_u<uid>, which every roast launcher copies into its
    checkout's proxy/x509_proxy.  On LPC /tmp is node-local while the gateway is round-robin, so
    the proxy you just made is often on a different node from the roast you want to use it for.
    A copy therefore goes to ~/.roast/x509_proxy, which is on shared home and readable from
    whichever node a roast was pinned to.

    That copy is then pushed to every other host in the config (falcon, bridges2, Nautilus,
    ORCHARD, ...): most of them have no VOMS client or no certificate, and a GPU training that
    reads EOS with a week-old proxy fails hours in.  --push only copies; --no-push only creates.
    """
    cfg = load_config()
    args.host = args.host or service_host(cfg)      # cmslpc, or lxplus when that is what is set up
    target = resolve_ssh(host_cfg(cfg, args.host))
    only = [h for h in (args.to or "").split(",") if h] or None
    if args.check:
        res = ssh_run(target, f"echo -n 'node '; hostname -s; "
                              f"echo -n 'local '; voms-proxy-info --timeleft 2>/dev/null || echo none; "
                              f"echo -n 'shared '; voms-proxy-info --timeleft -file {SHARED_PROXY} 2>/dev/null || echo none",
                      check=False)
        where = {}
        for line in res.stdout.split("\n"):
            k, _, v = line.strip().partition(" ")
            if k:
                where[k] = v.strip()
        print(f"{args.host} ({where.get('node', '?')}):")
        for k in ("local", "shared"):
            left = where.get(k, "none")
            pretty = f"{int(left)//3600} h left" if left.isdigit() and int(left) > 0 else "expired or absent"
            print(f"  {k:7s} {pretty}" + (f"   ({SHARED_PROXY}, readable from every node)" if k == "shared" else "   (/tmp, this node only)"))
        _proxy_check_others(cfg, args.host)
        return
    if not args.push:
        cmd = (f"voms-proxy-init -rfc -voms cms --valid {shlex.quote(args.valid)}"
               f" && mkdir -p ~/.roast && cp -f /tmp/x509up_u$(id -u) {SHARED_PROXY}"
               f" && chmod 600 {SHARED_PROXY} && echo 'copied to {SHARED_PROXY} for the other nodes'")
        info(f"ssh -t {target} {cmd}")
        # not BatchMode/multiplexed-only: the terminal goes to ssh for the certificate passphrase
        rc = subprocess.run(["ssh", "-t", *ssh_opts(target), target, cmd]).returncode
        if rc != 0:
            die(f"voms-proxy-init on {args.host} failed (exit {rc}); nothing copied", rc)
        if args.no_push:
            return
    if _proxy_push(cfg, args.host, only):
        die(f"some hosts did not get the proxy; fix the access and rerun `{TOOL} proxy --push`")


def cmd_pull(args) -> None:
    """rsync a roast's outputs from a host into <barista>/output/roasts/<id>/<path> on this machine."""
    cfg = load_config()
    r = load_roast(args.id)
    hosts = [args.host] if args.host else list(r["hosts"])
    for host in hosts:
        ckpt = r["hosts"][host]["checkout"]
        rel = args.path.strip("/")
        dst = ROOT / "output" / "roasts" / r["id"] / rel
        dst.mkdir(parents=True, exist_ok=True)
        if host in K8S_HOSTS:
            hc = host_cfg(cfg, host)
            ns = hc.get("namespace", "cms-cmu")
            ctx = hc.get("context", "")
            info(f"[{host}] pulling {rel} -> {dst}/")
            if not args.dry_run:
                p1 = subprocess.Popen(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "tar", "-cf", "-", "-C", ckpt, rel, context=ctx), stdout=subprocess.PIPE)
                p2 = subprocess.Popen(["tar", "-xf", "-", "-C", str(ROOT / "output" / "roasts" / r["id"])], stdin=p1.stdout)
                p1.stdout.close()
                p2.communicate()
                if p2.returncode != 0:
                    die(f"pull from {host} failed ({p2.returncode})")
                log_event(r, "pull", host=host, path=rel)
                save_roast(r)
            continue
        target = roast_ssh(cfg, r, host)
        src = _remote_path(target, f"{ckpt}/{rel}/")
        cmd = ["rsync", "-a", "--progress", "--exclude=*_test", "--exclude=*_test/"]
        if not args.include_test:
            pass
        else:
            cmd = ["rsync", "-a", "--progress"]
        for g in args.exclude or []:
            cmd.append(f"--exclude={g}")
        if args.only:
            # keep only matching files (directories still traversed)
            for g in args.only:
                cmd.append(f"--include={g}")
            cmd += ["--include=*/", "--exclude=*"]
        if args.dry_run:
            cmd += ["-n", "-v"]
        cmd += [*_rsync_transport(target), src, str(dst) + "/"]
        info(f"[{host}] {' '.join(shlex.quote(c) for c in cmd[1:-2])} ...")
        info(f"[{host}] {src} -> {dst}/")
        res = subprocess.run(cmd, text=True)
        if res.returncode != 0:
            die(f"rsync from {host} failed ({res.returncode})")
        if not args.dry_run:
            log_event(r, "pull", host=host, path=rel)
            save_roast(r)
    if not args.dry_run:
        info(f"pulled into {ROOT / 'output' / 'roasts' / r['id']}")


def proxy_candidates() -> list[str]:
    """Where a grid proxy may be, best first, as bash words.

    The roast's own copy (scripts that need it run from the checkout), then this node's /tmp,
    then the shared-home copy.  A path that does not exist costs nothing to skip.
    """
    return [
        '"$PWD/proxy/x509_proxy"',
        '"$PWD/../proxy/x509_proxy"',
        '"${X509_USER_PROXY:-/tmp/x509up_u$(id -u)}"',
        '"$HOME/x509up_u$(id -u)"',
        '"$HOME/.roast/x509_proxy"',
    ]


def _xrd_auth(eos_url: str, *proxies: str) -> str:
    """One line of bash choosing the xrootd credential for eos_url: a kerberos ticket if present,
    else the first of `proxies` (bash words) that still has time left.

    Validity, not existence.  LPC /tmp is node-local and the login alias is round-robin, so the
    proxy sitting beside a roast is routinely weeks stale, and an expired proxy does not fail
    as a credential error -- CERN EOS answers "[3010] unauthorized identity used", which reads
    like the data being missing and cost an afternoon twice.

    For CERN EOS only a @CERN.CH ticket counts: cmslpc logins carry a @FNAL.GOV one, which eosuser
    rejects the same way. Then use the proxy and hide that ticket with KRB5CCNAME -- pinning
    XrdSecPROTOCOL=gsi instead fails on eosuser ("No protocols left to try").

    Stays on ONE line: it is interpolated into dedent()ed templates, and a multi-line insert
    whose continuation lines carry no indentation would stop dedent finding a common prefix.
    """
    cern = "cern.ch" in eos_url
    realm = "CERN\\.CH" if cern else "[A-Z.]*"
    hide = "; export KRB5CCNAME=FILE:/dev/null" if cern else ""
    cands = " ".join(proxies) or '"${X509_USER_PROXY:-/tmp/x509up_u$(id -u)}"'
    return (f'PROXY=""; for c in {cands}; do if [ -s "$c" ] && '
            f'voms-proxy-info -exists -valid 0:05 -file "$c" >/dev/null 2>&1; then PROXY="$c"; break; fi; done; '
            f'if klist -s 2>/dev/null && klist 2>/dev/null | grep -q "Default principal: .*@{realm}$"; then :; '
            f'elif [ -s "$PROXY" ]; then export X509_USER_PROXY="$PROXY"{hide}; fi')


def _eos_rm_tree_script(eos_url: str, path: str, *proxies: str) -> str:
    """xrdfs has no recursive delete: list once, remove files in parallel,
    then remove directories level-by-level (deepest depth layer first) in parallel.
    Only a "no such file" stat counts as absent; any other stat failure (auth) is an error, not a
    silent success."""
    return textwrap.dedent(f"""\
        set -u
        {_xrd_auth(eos_url, *(proxies or proxy_candidates()))}
        EOS={eos_url}; P={shlex.quote(path)}
        if ! ST=$(xrdfs $EOS stat "$P" 2>&1); then
            if printf '%s' "$ST" | grep -qiE "no such file|\\[3011\\]"; then echo "  (not present) $EOS/$P"; exit 0; fi
            echo "  ERROR: cannot stat $EOS/$P: $ST" >&2; exit 1
        fi
        TMPLST=$(mktemp)
        trap 'rm -f "$TMPLST"' EXIT
        xrdfs $EOS ls -l -R "$P" 2>/dev/null > "$TMPLST"
        awk '$1 !~ /^d/ {{ print $NF }}' "$TMPLST" | tr '\\n' '\\0' | xargs -0 -r -P 64 -n 1 xrdfs $EOS rm >/dev/null 2>&1
        DEPTHS=$(awk '$1 ~ /^d/ {{ path=$NF; n=split(path, arr, "/"); print n }}' "$TMPLST" | sort -urn)
        for d in $DEPTHS; do
            awk -v dep="$d" '$1 ~ /^d/ {{ path=$NF; if (split(path, arr, "/") == dep) print path }}' "$TMPLST" | tr '\\n' '\\0' | xargs -0 -r -P 64 -n 1 xrdfs $EOS rmdir >/dev/null 2>&1
        done
        rm -f "$TMPLST"
        trap - EXIT
        xrdfs $EOS rmdir "$P" >/dev/null 2>&1
        xrdfs $EOS stat "$P" >/dev/null 2>&1 && echo "  WARNING: $EOS/$P still exists" || echo "  removed $EOS/$P"
    """)


def _eos_count_script(eos_url: str, path: str, *proxies: str) -> str:
    """Print `COUNT=<n>` for the files under `path`: `missing` if the tree is not there, `error`
    if it cannot be read.

    `clean` deletes the only other copy of a roast's output, so "the copy reported success once"
    is not enough -- this asks the server what is there now, before anything is removed.
    """
    return textwrap.dedent(f"""\
        set -u
        {_xrd_auth(eos_url, *(proxies or proxy_candidates()))}
        EOS={eos_url}; P={shlex.quote(path)}
        if ! ST=$(xrdfs $EOS stat "$P" 2>&1); then
            if printf '%s' "$ST" | grep -qiE "no such file|\\[3011\\]"; then echo "COUNT=missing"; exit 0; fi
            echo "  cannot read $EOS/$P: $ST" >&2; echo "COUNT=error"; exit 0
        fi
        echo "COUNT=$(xrdfs $EOS ls -l -R "$P" 2>/dev/null | awk '$1 !~ /^d/' | wc -l | tr -d ' ')"
    """)


def _eos_counts_script(items: list[tuple[str, str, str]], proxies: list[str]) -> str:
    """Count several EOS trees in one go, as `COUNT|<label>|<n>` lines.

    Each tree runs in its own subshell because the credential differs by server: CERN EOS needs
    the FNAL kerberos ticket hidden, FNAL EOS does not.  One ssh instead of one per tree, which
    on a `clean --all` saves a handshake per roast.
    """
    return "\n".join(f"( {_eos_count_script(url, path, *proxies)} ) | sed 's/^COUNT=/COUNT|{label}|/'"
                     for label, url, path in items)


def _eos_file_counts(cfg: dict, r: dict, items: list[tuple[str, str, str]]) -> dict:
    """{label: (files, why not)} for several EOS trees, in a single ssh to the service host
    (cmslpc, or lxplus for a roast that lives there)."""
    svc = service_host(cfg, r)
    ck = (r.get("hosts", {}).get(svc) or {}).get("checkout")
    proxies = proxy_candidates() + ([rq(f"{ck}/proxy/x509_proxy")] if ck else [])
    path_setup = (f'[ -d {rq(ck)}/.pixi/envs/default/bin ] && PATH="{ck}/.pixi/envs/default/bin:$PATH"\n'
                  if ck else "")
    res = ssh_run(roast_ssh(cfg, r, svc), path_setup + _eos_counts_script(items, proxies), check=False)
    errs = [ln.strip() for ln in res.stderr.splitlines() if "[ERROR]" in ln or "error" in ln.lower()]
    detail = (errs[-1] if errs else (res.stderr.strip().splitlines() or [""])[-1])[:200]
    out = {}
    for line in res.stdout.splitlines():
        if line.startswith("COUNT|"):
            _, label, val = line.split("|", 2)
            val = val.strip()
            out[label] = (int(val), "") if val.isdigit() else \
                         (-1, "no such directory" if val == "missing" else (detail or "unreadable"))
    for label, _, _ in items:
        out.setdefault(label, (-1, detail or f"no answer from {roast_ssh(cfg, r, svc)}"))
    return out


def _eos_file_count(cfg: dict, r: dict, eos_url: str, path: str) -> tuple[int, str]:
    """(files under an EOS path, why not) -- the count is -1 when the tree cannot be read.

    Asked from the service host (cmslpc, or lxplus).  The reason is carried back because "missing" and "you have no CERN
    credential on this node" call for very different responses.
    """
    # the usual places, plus this roast's own copy by absolute path: the script runs from home,
    # not from the checkout, so "$PWD/proxy/x509_proxy" would not find it
    svc = service_host(cfg, r)
    ck = (r.get("hosts", {}).get(svc) or {}).get("checkout")
    proxies = proxy_candidates() + ([rq(f"{ck}/proxy/x509_proxy")] if ck else [])
    res = ssh_run(roast_ssh(cfg, r, svc), _eos_count_script(eos_url, path, *proxies), check=False)
    # xrootd puts the useful sentence on an "[ERROR] ..." line; the rest is the path echoed back
    errs = [ln.strip() for ln in res.stderr.splitlines() if "[ERROR]" in ln or "error" in ln.lower()]
    detail = (errs[-1] if errs else res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "")[:200]
    for line in res.stdout.splitlines():
        if line.startswith("COUNT="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                return int(val), ""
            return -1, "no such directory" if val == "missing" else (detail or "unreadable")
    return -1, detail or f"no answer from {roast_ssh(cfg, r, svc)}"


def _last_copy_ok(r: dict, kind: str):
    """Did the most recent `publish` or `archive` reach every host it was asked to?

    True, False, or None when it was never attempted.  Read from history rather than the
    `publish`/`archive` summary: a `--docs-only` publish writes a cupping note without copying
    anything, and it used to overwrite that summary, which made five already-published roasts
    read as unpublished.  History only ever records copies that actually ran.
    """
    last_by_host = {}
    for h in r.get("history", []):
        if h.get("event") == kind:
            last_by_host[h.get("host")] = h
    if last_by_host:
        return all(bool(h.get("ok")) for h in last_by_host.values())
    summary = r.get(kind) or {}
    return summary.get("ok") if summary else None


def _clean_blockers(r: dict, parsed: dict) -> list[str]:
    """Why a roast's host checkouts may not be deleted yet.

    Each entry is a way the results would not survive the deletion.  Publishing and archiving are
    judged on what the manifest recorded; the steps are judged on what the hosts say now, because
    the manifest only records that a step was submitted, never how it ended.
    """
    out = []
    for kind in ("publish", "archive"):
        state = _last_copy_ok(r, kind)
        if state is None:
            out.append(f"never {'published' if kind == 'publish' else 'archived'}")
        elif not state:
            out.append(f"the last {kind} reported a failure")
    for host, st in sorted(parsed.items()):
        if st.get("error"):
            out.append(f"{host}: {st['error']}")
    for step in r["steps"]:
        st = parsed.get(step["host"])
        # `gone` is a checkout that is already removed: that is the goal, not an objection, and
        # treating it as unfinished would leave a half-cleaned roast impossible to finish
        if st is None or st.get("error") or st.get("gone"):
            continue
        text = dict(st["steps"]).get(step["name"], "not started")
        word = _state_word(text)
        if word != "exit=0":
            out.append(f"step {step['name']} on {step['host']} is {word}, not exit=0")
        elif re.search(r"tmux=[1-9]", re.sub(r"\033\[[0-9;]*m", "", text)):
            out.append(f"step {step['name']} still has a tmux window open on {step['host']} "
                       f"(`{TOOL} attach {r['id']} --step {step['name']}`)")
    return out


def _rm_tree_script(top: str, host: str = "", r: dict | None = None) -> str:
    """Remove a roast's directory on a host.

    A plain `rm -rf` walks a pixi environment's tens of thousands of small files one unlink at a
    time, and on NFS each one is a round trip.  Unlinking in parallel first turns that wait into
    concurrency; the `rm -rf` afterwards clears the directories and anything missed.

    Two things live outside the directory and go with it. With pixi's `detached-environments`
    (the usual setting on AFS, where the roast area is quota-bound) the checkout's .pixi/envs is
    a link to an environment kept elsewhere, over a GB per roast: it is removed too, but only if
    the link points at a directory named `envs` inside a `<name>-<hash>` directory that is not
    the roast itself. And, given `r`, the roast's tmux session on that host is closed (on lxplus
    it sits in roast's own tmux server, where nobody would stumble on it).
    """
    close = (f"{_tmux(host)} kill-session -t {shlex.quote(_tmux_session(r))} 2>/dev/null || true"
             if r and r.get("id") else "true")
    return textwrap.dedent(f"""\
        set -u
        T={rq(top)}
        {close}
        [ -d "$T" ] || {{ echo "  already gone: $T"; exit 0; }}
        for L in "$T"/*/.pixi/envs; do
            [ -L "$L" ] || continue
            E=$(readlink -f "$L" 2>/dev/null) || continue
            D=$(dirname "$E")
            case "$D/" in "$T"/*) continue ;; esac
            if [ "$(basename "$E")" = envs ] && [ -d "$E" ] && basename "$D" | grep -Eq '^.+-[0-9]+$'; then
                find "$D" -type f -print0 2>/dev/null | xargs -0 -r -P 16 -n 512 rm -f 2>/dev/null || true
                rm -rf "$D" && echo "  removed detached pixi environment $D"
            fi
        done
        find "$T" -type f -print0 2>/dev/null | xargs -0 -r -P 16 -n 512 rm -f 2>/dev/null || true
        rm -rf "$T"
        [ -d "$T" ] && {{ echo "  WARNING: $T still exists" >&2; exit 1; }} || echo "  removed $T"
    """)


def _clean_probe(cfg: dict, r: dict) -> dict:
    """Everything `clean` needs to know about one roast, gathered over the network.

    Separated from the reporting so that a `--all` run can probe many roasts at once: the work is
    almost entirely waiting on ssh and EOS.  It reads, it never deletes.
    """
    rid = r["id"]
    parsed = {}
    for host, hinfo in r["hosts"].items():
        if host in K8S_HOSTS:
            parsed[host] = _parse_nautilus_status(cfg, r, [s for s in r["steps"] if s["host"] == host], host=host)
            continue
        target = roast_ssh(cfg, r, host)
        res = ssh_run(target, _status_script(r, hinfo["checkout"],
                                             [s for s in r["steps"] if s["host"] == host], host), check=False)
        if res.returncode != 0:
            parsed[host] = {"error": f"unreachable ({target})" if res.returncode == 255
                            else f"ssh failed: {res.stderr.strip()[:60]}"}
        else:
            st = _parse_status(res.stdout)
            # a checkout that is already gone is not a reason to refuse: that is the goal, and a
            # half-cleaned roast has to be able to finish
            parsed[host] = {"gone": True} if st["nocheckout"] else dict(st, error=None)

    probe = {"blockers": _clean_blockers(r, parsed), "checks": [], "counts": {}, "tops": {}, "unsafe": []}
    if probe["blockers"]:
        return probe                       # no point asking EOS about a roast that is not finished

    # What EOS should still be holding.  An empty tree means the copy that "succeeded" left
    # nothing behind, and deleting the checkout would lose the run.
    if (r.get("archive") or {}).get("eos"):
        # stored as one string, "root://cmseos.fnal.gov//store/user/.../<id>"; xrdfs wants the
        # server and the path apart again
        scheme, server, path = r["archive"]["eos"].split("//", 2)
        probe["checks"].append(("archive", f"{scheme}//{server}", "/" + path))
    if (r.get("publish") or {}).get("eos"):
        probe["checks"].append(("published", "root://eosuser.cern.ch", r["publish"]["eos"]))
    if probe["checks"]:
        probe["counts"] = _eos_file_counts(cfg, r, probe["checks"])

    # The directory removed is the checkout's parent, which roast creates per roast.  Insist that
    # it is named after the roast: a hand-edited manifest whose checkout is "~/barista" would
    # otherwise point the deletion at a home directory.
    for host, h in r["hosts"].items():
        top = h["checkout"].rstrip("/").rsplit("/", 1)[0]
        if not top.endswith("/" + rid):
            probe["unsafe"].append(f"{host} checkout {h['checkout']} is not inside a directory "
                                   f"named {rid}; refusing to remove {top}")
        probe["tops"][host] = top
    return probe


def cmd_clean(args) -> None:
    """Delete the host checkouts of roasts whose results are safely on EOS and CERNBox.

    The record survives: the manifest, the cupping note, the archive and the published area all
    stay, so the roast keeps its row in the catalogue.  Only the scratch goes -- the checkout, its
    pixi environment and its job logs -- and `roast checkout <id>` rebuilds it, because the
    manifest pins both shas.
    """
    cfg = load_config()
    if args.id:
        candidates = [load_roast(args.id)]
    elif args.all:
        candidates = [r for r in all_roasts() if r.get("hosts") and not r.get("cleaned")]
    else:
        die(f"name a roast, or pass --all to clean every eligible one (`{TOOL} ls` to choose)")
    if not candidates:
        info("nothing to clean")
        return

    # Probe every candidate at once.  Each probe is a couple of ssh calls that spend their time
    # waiting, so threads turn a queue of roasts into one round of waiting.  Nothing is printed or
    # deleted here: the report has to come out in the order the roasts were listed.
    todo = [r for r in candidates if not r.get("cleaned")]
    probes = {}
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(todo))) as pool:
            for r, probe in zip(todo, pool.map(lambda x: _clean_probe(cfg, x), todo)):
                probes[r["id"]] = probe

    cleaned = eligible = 0
    for r in candidates:
        rid = r["id"]
        if r.get("cleaned"):
            info(f"{rid}: already cleaned on {r['cleaned']['ts'][:10]}")
            continue
        print(f"\n\033[1m{rid}\033[0m")
        probe = probes[rid]
        if probe["blockers"]:
            for b in probe["blockers"]:
                print(f"  \033[31mcannot clean\033[0m: {b}")
            continue

        short = False
        for what, url, path in probe["checks"]:
            n, why = probe["counts"].get(what, (-1, "not checked"))
            if n > 0:
                print(f"  {what:10s} {n} files at {url}{path}")
            else:
                print(f"  \033[31mcannot clean\033[0m: {what} tree at {url}{path}: "
                      + ("it is empty" if n == 0 else why))
                if re.search(r"3010|unauthorized identity|Permission denied", why):
                    print(f"  {'':10s} that is a credential, not a missing directory: "
                          f"`{TOOL} proxy` on {service_host(cfg, r)}, then try again")
                short = True
        for bad in probe["unsafe"]:
            print(f"  \033[31mcannot clean\033[0m: {bad}")
            short = True
        if short:
            continue
        tops = probe["tops"]
        if not args.yes:
            for host, top in tops.items():
                print(f"  would remove   {host:7s} {top}")
            eligible += 1
            continue
        # Both hosts at once, and the files inside one host in parallel too: deleting a checkout
        # is tens of thousands of unlinks on NFS, where latency rather than bandwidth is the cost.
        ok = True
        def _clean_one(ht):
            h, top = ht
            if h in K8S_HOSTS:
                hc = host_cfg(cfg, h)
                ns = hc.get("namespace", "cms-cmu")
                ctx = hc.get("context", "")
                _ensure_storage_helper(ns, ctx=ctx, host=h)
                return sh(k8s_cmd("exec", "storage-helper", "-n", ns, "--", "rm", "-rf", top, context=ctx), check=False)
            return ssh_run(roast_ssh(cfg, r, h), _rm_tree_script(top, h, r), check=False)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(tops))) as pool:
            for (host, top), res in zip(tops.items(), pool.map(_clean_one, list(tops.items()))):
                print((res.stdout + res.stderr).strip() or f"  removed {host}: {top}")
                ok &= res.returncode == 0
        if not ok:
            info(f"{rid}: some checkouts could not be removed; not marking it cleaned")
            continue
        r["cleaned"] = {"ts": now(), "hosts": sorted(tops)}
        log_event(r, "clean", hosts=sorted(tops))
        save_roast(r)
        write_docs(r)
        cleaned += 1

    sys.stdout.flush()           # info() writes to stderr; without this the note lands first
    if cleaned:
        write_index()
        info(f"cleaned {cleaned} roast{'s' if cleaned != 1 else ''}; "
             f"`{TOOL} checkout <id>` rebuilds one from its pinned shas")
    elif eligible:
        info(f"dry run: {eligible} roast{'s' if eligible != 1 else ''} ready. "
             f"Re-run with --yes to delete the checkouts listed above.")
    else:
        info("nothing is ready to clean")


def cmd_rm(args) -> None:
    """Delete a roast everywhere: local manifest + docs page, host checkouts, EOS archive, CERNBox publish."""
    cfg = load_config()
    r = load_roast(args.id)
    rid = r["id"]
    eos = cfg.get("eos") or {}
    plan = [f"local   {roast_dir(rid)}", f"local   {DOCS_PROD / (rid + '.md')} (+ regenerate index)"]
    for host, h in r.get("hosts", {}).items():
        plan.append(f"{host:7s} {h['checkout'].rsplit('/', 1)[0]}   (whole roast dir on the host)")
    area = eos_area(cfg, r.get("analysis") or detect_analysis(r))
    if r.get("archive", {}).get("eos") or area:
        plan.append(f"eos     {eos.get('url', 'root://cmseos.fnal.gov')}/{area}/{rid}   (archive AND run-scoped outputs such as friend trees)")
    cb_eos, _ = cernbox_paths(cfg, r)
    plan.append(f"cernbox root://eosuser.cern.ch/{cb_eos.rstrip('/')}/{rid}")
    print(f"roast rm {rid} would remove:")
    for line in plan:
        print("  " + line)
    if not args.yes:
        info("dry run. Re-run with --yes to delete. Use --keep-eos / --keep-cernbox / --keep-hosts to spare a location.")
        return
    # refuse while a step is running
    if not args.keep_hosts:
        for host, h in r.get("hosts", {}).items():
            if host in K8S_HOSTS:
                hc = host_cfg(cfg, host)
                ns = hc.get("namespace", "cms-cmu")
                ctx = hc.get("context", "")
                chk = sh(k8s_cmd("get", "pods", "-n", ns, "-l", f"roast={rid}", "--field-selector=status.phase=Running", context=ctx), check=False)
                if chk.returncode == 0 and "Running" in (chk.stdout or ""):
                    die(f"a Kubernetes pod for this roast is still running on {host}; cancel it first")
                continue
            target = roast_ssh(cfg, r, host)
            session = _tmux_session(r)
            tm = _tmux(host)
            chk = ssh_run(target, f"({tm} list-windows -t {session} -F '#W' 2>/dev/null; {tm} list-windows -t {TMUX_SESSION} -F '#W' 2>/dev/null) | grep -c {shlex.quote(r['label'][:16] + '_')} || true", check=False)
            if chk.stdout.strip() not in ("", "0"):
                die(f"a tmux window for this roast is still open on {host}; finish or kill it first (`{TOOL} attach {rid}`)")
    ok = True
    # remote locations first, while we still have the manifest -- and EOS before the host checkouts,
    # whose proxy/x509_proxy is the credential CERN EOS needs from a cmslpc node (see _xrd_auth)
    svc = service_host(cfg, r)      # cmslpc, or lxplus for a roast that lives there
    lpc = resolve_ssh(host_cfg(cfg, svc)) if args.keep_hosts else roast_ssh(cfg, r, svc)
    lpc_ck = (r.get("hosts", {}).get(svc) or {}).get("checkout")
    proxy_args = [rq(f"{lpc_ck}/proxy/x509_proxy")] if lpc_ck else []
    proxy_args.extend(proxy_candidates())
    if not args.keep_eos and area:
        res = ssh_run(lpc, _eos_rm_tree_script(eos.get("url", "root://cmseos.fnal.gov"), f"{area}/{rid}", *proxy_args), check=False)
        print((res.stdout + res.stderr).strip()); ok &= res.returncode == 0
    if not args.keep_cernbox:
        res = ssh_run(lpc, _eos_rm_tree_script("root://eosuser.cern.ch", f"{cb_eos.rstrip('/')}/{rid}", *proxy_args), check=False)
        print((res.stdout + res.stderr).strip()); ok &= res.returncode == 0
    for host, h in r.get("hosts", {}).items():
        if not args.keep_hosts:
            if host in K8S_HOSTS:
                hc = host_cfg(cfg, host)
                ns = hc.get("namespace", "cms-cmu")
                ctx = hc.get("context", "")
                sh(k8s_cmd("delete", "jobs,pods", "-n", ns, "-l", f"roast={rid}", "--ignore-not-found", context=ctx), check=False)
                top = h["checkout"].rsplit("/", 1)[0]
                sh(k8s_cmd("exec", "storage-helper", "-n", ns, "--", "rm", "-rf", top, context=ctx), check=False)
                print(f"  removed {top} on {host}")
                continue
            top = h["checkout"].rsplit("/", 1)[0]
            res = ssh_run(roast_ssh(cfg, r, host), _rm_tree_script(top, host, r), check=False)
            print((res.stdout + res.stderr).strip()); ok &= res.returncode == 0
    if not ok:
        die("some remote deletions failed; local manifest kept so you can retry")
    shutil.rmtree(roast_dir(rid), ignore_errors=True)
    (DOCS_PROD / f"{rid}.md").unlink(missing_ok=True)
    write_index()
    info(f"removed roast {rid}")


# ---------------------------------------------------------------------------
# pourover: inspect a step's merged histograms locally with the config it ran with
# ---------------------------------------------------------------------------

POUROVER_DEFAULT_PYTHON = "~/python-environments/pourover/bin/python"


def _plot_cmds(target: str, ckpt: str, step_name: str) -> list[dict]:
    """The makePlots invocations a step actually ran, in order, deduped.

    They are in the step log because the launcher runs snakemake with --printshellcmds,
    so this is the config that produced the plots, not a guess from the workflow."""
    script = textwrap.dedent(f"""\
        cd {rq(ckpt)} 2>/dev/null || {{ echo "NOCHECKOUT"; exit 0; }}
        grep -hoE "makePlots\\.py [^ ]+ -o [^ ]+ -m [^ ]+" logs/{step_name}.log 2>/dev/null | awk '!seen[$0]++'
    """)
    res = ssh_run(target, script, check=False)
    if res.returncode != 0:
        die(f"ssh failed: {(res.stderr or res.stdout).strip()[:200]}")
    out = []
    for line in res.stdout.splitlines():
        if line.strip() == "NOCHECKOUT":
            die(f"checkout missing at {ckpt}")
        t = line.split()
        if len(t) < 6 or "-m" not in t or "-o" not in t:
            continue
        out.append({"coffea": t[1], "outdir": t[t.index("-o") + 1], "metadata": t[t.index("-m") + 1], "cmd": line})
    return out


def _rsync_from(target: str, ckpt: str, rel_paths: list[str], dest_root: Path) -> None:
    """Pull specific files, preserving their paths under dest_root.  rsync is the cache:
    a file already present with the same size and mtime is not transferred again."""
    dest_root.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "-v", "--files-from=-",
           *_rsync_transport(target), _remote_path(target, f"{ckpt}/"), str(dest_root) + "/"]
    res = subprocess.run(cmd, text=True, input="\n".join(rel_paths) + "\n")
    if res.returncode != 0:
        die(f"rsync failed ({res.returncode})")


def cmd_pourover(args) -> None:
    cfg = load_config()
    r = load_roast(args.id)
    step = find_step(r, args.step)
    host = args.host or step["host"]
    if host not in r["hosts"]:
        die(f"roast not checked out on {host}")
    ckpt = r["hosts"][host]["checkout"]
    target = roast_ssh(cfg, r, host)
    dest_root = ROOT / "output" / "roasts" / r["id"]

    coffea_rel, meta_rel = args.coffea, args.config
    if not (coffea_rel and meta_rel) or args.list:
        cmds = _plot_cmds(target, ckpt, step["name"])
        if not cmds:
            die(f"no makePlots command found in logs/{step['name']}.log on {host}; "
                f"pass --coffea and --config explicitly (paths relative to the checkout)")
        if args.list:
            for i, c in enumerate(cmds, 1):
                print(f"{i}. {c['coffea']}\n   -m {c['metadata']}   (-o {c['outdir']})")
            return
        if args.match:
            cmds = [c for c in cmds if args.match in c["cmd"]] or die(f"no makePlots command matching {args.match!r}")
        if args.which:
            if not 1 <= args.which <= len(cmds):
                die(f"--which {args.which} out of range (1..{len(cmds)}); use --list")
            chosen = cmds[args.which - 1]
        elif len(cmds) > 1 and not args.match:
            info(f"{len(cmds)} makePlots commands in this step; using the last (see --list, --which, --match)")
            chosen = cmds[-1]
        else:
            chosen = cmds[-1]
        coffea_rel = coffea_rel or chosen["coffea"]
        meta_rel = meta_rel or chosen["metadata"]

    want = [coffea_rel] + ([meta_rel] if not Path(meta_rel).is_absolute() else [])
    if args.no_pull:
        info("skipping the pull (--no-pull)")
    else:
        info(f"[{host}] pulling {', '.join(want)} -> {dest_root}")
        _rsync_from(target, ckpt, want, dest_root)

    coffea_local = dest_root / coffea_rel
    if not coffea_local.exists():
        die(f"{coffea_local} not present (pull it without --no-pull)")
    # The metadata that ran is pulled alongside; a local override path is used as given.
    meta_local = dest_root / meta_rel
    if args.config and not (dest_root / args.config).exists():
        meta_local = Path(args.config)
    if not meta_local.exists():
        die(f"plot config {meta_local} not found")

    py = Path(cfg.get("pourover", {}).get("python", POUROVER_DEFAULT_PYTHON)).expanduser()
    script = ROOT / "coffea4bees" / "plots" / "pourOver.py"
    if not script.exists():
        die(f"{script} not found")
    cmd = [str(py) if py.exists() else sys.executable, str(script), str(coffea_local), "-m", str(meta_local),
           "--port", str(args.port), "--output-dir", str(ROOT / "pourover_output" / "roasts" / f"{r['id']}_{step['name']}")]
    if not py.exists():
        info(f"{py} not found; falling back to {sys.executable} (see `pourover.python` in {CONFIG_PATH})")
    cmd += shlex.split(args.extra or "")
    log_event(r, "pourover", step=step["name"], coffea=coffea_rel, metadata=meta_rel)
    save_roast(r)
    info(f"{coffea_local.name}  -m {meta_local.name}   (pourOver serves in the background and prints how to stop it;"
         f" add --extra=--foreground to keep it in this terminal)")
    os.execv(cmd[0], cmd)


def cmd_submit(args) -> None:
    _submit(args, resume=False)


def cmd_resume(args) -> None:
    _submit(args, resume=True)


# lxplus queue of a roast, as CONDOR|<step>|<scheduler or "gpu">|<JobStatus>|<count> lines.
# Two kinds of job belong to a roast there: the dask workers of its processor rules, recognised as
# on cmslpc by the scheduler address in their arguments (the step log names the scheduler it
# started), and the jobs of its classifier rules, on GPU or CPU slots (software/snakemake/scripts/
# lxplus_condor_submit.py), which run from the checkout (Iwd) and whose cluster id is in the step
# log. Anything else in the user's queue (lxplus is also where people run unrelated jobs) is none
# of this roast's business and is left out, where cmslpc reports it as "a roast this checkout
# does not know"; so are completed jobs, which the CERN schedds keep listed for days.
# One line, run from the checkout: it is interpolated into a dedent()ed template.
_LXPLUS_CONDOR_STATUS = (
    r"""condor_q -af:t ClusterId JobStatus Iwd Arguments 2>/dev/null | awk -F'\t' -v ck="$PWD" """
    r"""'{ k=""; if (match($4, /tcp:\/\/[0-9.]+:[0-9]+/)) k=substr($4, RSTART, RLENGTH); """
    r"""else if (index($3, ck) == 1) k="gpu:" $1; if (k != "" && $2 != 4) n[k "\t" $2]++ } """
    r"""END { for (x in n) { split(x, a, "\t"); print a[1] "\t" a[2] "\t" n[x] } }' | """
    r"""while IFS="$(printf '\t')" read -r key st cnt; do """
    r"""case "$key" in gpu:*) pat="HTCondor cluster ${key#gpu:} "; sched=gpu ;; *) pat="$key"; sched="$key" ;; esac; """
    r"""owner=$(grep -l -- "$pat" logs/*.log 2>/dev/null | head -1); owner=${owner##*/}; owner=${owner%%.log}; """
    r"""echo "CONDOR|${owner:-?}|$sched|$st|$cnt"; done || true"""
)


def _status_script(r: dict, ckpt: str, steps: list[dict], host: str) -> str:
    # "<step>:<this roast's window name>" pairs.  The window has to be matched exactly: counting
    # names that merely end in "_<step>" reported another roast's leftover window as this one's,
    # which `clean` then refused to work around.
    step_windows = " ".join(shlex.quote(f"{s['name']}:{_window_name(r, s)}") for s in steps)
    rid = shlex.quote(r["id"])
    # Batch-system view, filtered to this roast: both schedulers record the submitting
    # directory per job (condor Iwd, slurm WorkDir), and that is the roast checkout.
    if host == "lxplus":
        batch = _LXPLUS_CONDOR_STATUS
    elif host in CONDOR_HOSTS:
        batch = "\n".join([
            # Attribute the queue to its step.  Spooling overwrites Iwd, so the submitting
            # directory is gone; what survives is the dask scheduler each worker was told to
            # call, and the step log records the scheduler it started.  Jobs no local log
            # claims are reported too: they belong to a roast this checkout cannot see.
            f'''condor_q -af:t JobStatus Arguments 2>/dev/null | awk -F\'\\t\' \'{{ s="-"; if (match($2, /tcp:\\/\\/[0-9.]+:[0-9]+/)) s=substr($2, RSTART, RLENGTH); n[s "\\t" $1]++ }} END {{ for (k in n) {{ split(k, a, "\\t"); print a[1] "\\t" a[2] "\\t" n[k] }} }}\' | while IFS="$(printf \'\\t\')" read -r sched st cnt; do owner=$(grep -l -- "$sched" logs/*.log 2>/dev/null | head -1); owner=${{owner##*/}}; owner=${{owner%%.log}}; echo "CONDOR|${{owner:-?}}|$sched|$st|$cnt"; done || true''',
        ])
    elif host in ("falcon", "bridges2", "delta"):
        batch = "\n".join([
            # live jobs, each followed by the last line of its own slurm log (training progress, loss, ...)
            f'''squeue -u "$USER" -h -o \'%i|%k|%T|%M|%l|%R|%C|%m|%b|%Z\' 2>/dev/null | awk -F\'|\' -v rid={rid} \'$10 ~ rid {{ print $1 "|" $2 "|" $3 "|" $4 "|" $5 "|" $6 "|" $7 "|" $8 "|" $9 }}\' | while IFS="|" read -r jid rest; do hit=$(grep -H -m1 "SLURM jobid $jid " logs/*.log 2>/dev/null | head -1); step=${{hit%%:*}}; step=${{step##*/}}; step=${{step%%.log}}; [ -n "$hit" ] || step=""; log=$(ls -t slurm_logs/*/$jid.log slurm_logs/$jid.log 2>/dev/null | head -1); rule=$(echo "$rest" | cut -d"|" -f1); [ -n "$rule" ] || rule=$(echo "$hit" | grep -oE "slurm_logs/[^/]+/" | head -1 | cut -d/ -f2); echo "SLURM|$jid|$step|$rule|$(echo "$rest" | cut -d"|" -f2-)|$(tail -n 1 "$log" 2>/dev/null | tr -d "\\r" | tr "|" " ")"; done''',
            # recently finished jobs of this roast (failures are what you want to see)
            f'''sacct -u "$USER" -S now-2days -P -n -o JobID,JobName,State,Elapsed,MaxRSS,WorkDir 2>/dev/null | awk -F\'|\' -v rid={rid} \'$1 !~ /\\./ && $6 ~ rid && $3 !~ /RUNNING|PENDING/ {{ print $1 "|" $2 "|" $3 "|" $4 "|" $5 }}\' | tail -40 | while IFS="|" read -r jid rest; do hit=$(grep -H -m1 "SLURM jobid $jid " logs/*.log 2>/dev/null | head -1); step=${{hit%%:*}}; step=${{step##*/}}; step=${{step%%.log}}; [ -n "$hit" ] || step=""; rule=$(echo "$hit" | grep -oE "slurm_logs/[^/]+/" | head -1 | cut -d/ -f2); if [ -z "$rule" ]; then rule=$(echo "$rest" | cut -d"|" -f1); case "$rule" in ????????-????-????-????-????????????) rule=${{rule%%-*}};; esac; fi; echo "SLURMDONE|$jid|$step|$rule|$(echo "$rest" | cut -d"|" -f2-)"; done''',
            f'''sinfo -h -o "SINFO|%P|%D|%T|%G" 2>/dev/null | head -3''',
        ])
    else:
        batch = "true"
    session = _tmux_session(r)
    tmux = _tmux(host)
    # lxplus: looking at a roast also renews the AFS token of its tmux server from the ticket this
    # very connection delegated (see _lxplus_refresh_script); silent, the output here is parsed
    keepalive = f"{tmux} run-shell -b 'aklog >/dev/null 2>&1' 2>/dev/null || true" if host == "lxplus" else "true"
    return textwrap.dedent(f"""\
        cd {rq(ckpt)} 2>/dev/null || {{ echo "NOCHECKOUT"; exit 0; }}
        {keepalive}
        if pgrep -u "$USER" -f {shlex.quote(f"snakemake.*roasts/{r['id']}/config.yml")} >/dev/null 2>&1; then live=1; else live=0; fi
        WINDOWS=$( ({tmux} list-windows -t {session} -F '#W' 2>/dev/null; {tmux} list-windows -t {TMUX_SESSION} -F '#W' 2>/dev/null) || true )
        for SW in {step_windows}; do
            S=${{SW%%:*}}; W=${{SW#*:}}
            if [ -f logs/$S.exit ]; then st="exit=$(cat logs/$S.exit)";
            elif [ -f logs/$S.log ]; then
                if [ "$live" != "0" ]; then st="running";
                elif tac logs/$S.log | sed '/=== roast .* start /q' | grep -Eq "WorkflowError|Exiting because a job execution failed|Error in rule"; then st="error";
                else st="stalled"; fi
            else st="not started"; fi
            win=$(printf '%s\\n' "$WINDOWS" | grep -cx -- "$W" || true)
            prog=$(tac logs/$S.log 2>/dev/null | sed '/=== roast .* start /q' | grep -a -m1 -oE '[0-9]+ of [0-9]+ steps \\([0-9]+%\\) done')
            last=$(tail -n 1 logs/$S.log 2>/dev/null | tr -d "\\r" | tr "|" " ")
            echo "STEP|$S|$st|tmux=$win|$prog|$last"
        done
        {batch}
    """)


def _jobnum(j: dict) -> int:
    head = j["jid"].split("_")[0].split(".")[0]
    return int(head) if head.isdigit() else 0


CONDOR_STATES = {"1": "idle", "2": "running", "3": "removing", "4": "done",
                 "5": "HELD", "6": "ERROR", "7": "suspended"}


def _condor_row(groups: list[dict]) -> str:
    """One line per dask cluster: how its workers are split across the queue."""
    by_sched = {}
    for g in groups:
        states = by_sched.setdefault(g["sched"], {})
        state = CONDOR_STATES.get(g["state"], g["state"])
        # summed: lxplus reports its rule jobs one cluster at a time, all under the name "gpu"
        states[state] = states.get(state, 0) + int(g["n"] or 0)
    out = []
    for sched, states in sorted(by_sched.items()):
        total = sum(states.values())
        detail = ", ".join(f"{v} {k}" for k, v in sorted(states.items(), key=lambda kv: -kv[1]))
        if sched == "gpu":      # the classifier rules of an lxplus roast, one HTCondor job each (GPU or CPU)
            word = "rule job " if total == 1 else "rule jobs"
        else:
            word = "worker " if total == 1 else "workers"
        body = f"{total:>5d} {word}"
        if states.get("HELD"):
            body = f"\033[31m{body}\033[0m"
        out.append(f"condor  {body}  {detail}" + (f"   {sched}" if sched not in ("-", "gpu") else ""))
    return "\n".join(out)


def _slurm_rows(live: list[dict], done: list[dict]) -> list[str]:
    """One line per rule, showing its latest attempt.

    Snakemake resubmits a failed rule (and people retry jobs by hand), so the scheduler
    keeps several job ids for the same rule.  Listing them all put stale failures next to
    the attempt that replaced them, which reads as if the rule were still broken.  Older
    attempts are folded into a note on the line that superseded them.
    """
    def strip(rule: str) -> str:
        return rule[5:] if rule.startswith("rule_") else rule

    for j in live + done:
        j["rule"] = strip(j["rule"]) or "-"
    latest_live = {j["rule"]: j for j in sorted(live, key=_jobnum)}
    attempts: dict[str, list[dict]] = {}
    for j in sorted(done, key=_jobnum):
        attempts.setdefault(j["rule"], []).append(j)

    def note(rule: str, superseded: list[dict]) -> str:
        failed = [a for a in superseded if a["state"] != "COMPLETED"]
        if not superseded:
            return ""
        if failed:
            return f"   (after {len(failed)} failed attempt{'s' if len(failed) > 1 else ''})"
        return f"   (attempt {len(superseded) + 1})"

    rows = []
    for rule, j in latest_live.items():
        colour = "\033[33m" if j["state"] == "RUNNING" else "\033[31m" if j["state"] not in ("PENDING", "COMPLETED") else ""
        rows.append((_jobnum(j),
                     f"slurm   {j['jid']:>7s} {rule:20s} {colour}{j['state']:9s}\033[0m "
                     f"{j['el']:>8s}/{j['lim']:<8s} {j['node']:12s} cpu={j['cpus']} mem={j['mem']} {j['tres']}"
                     f"{note(rule, attempts.get(rule, []))}".rstrip()))
        if j["tail"].strip():
            rows.append((_jobnum(j) + 0.5, f"                {j['tail'].strip()}"))
    finished = []
    for rule, tries in attempts.items():
        if rule in latest_live:      # a live attempt supersedes every finished one
            continue
        j = tries[-1]
        colour = "\033[32m" if j["state"] == "COMPLETED" else "\033[31m"
        finished.append((_jobnum(j),
                         f"slurm   {j['jid']:>7s} {rule[:20]:20s} {colour}{j['state']:9s}\033[0m {j['el']:>8s}"
                         f"{('  maxrss=' + j['rss']) if j['rss'] else ''}{note(rule, tries[:-1])}".rstrip()))
    rows += sorted(finished)[-6:]
    return [text for _, text in sorted(rows)]


def _parse_status(stdout: str) -> dict:
    """Turn the host script's output into {steps, live, done, extra, nocheckout}.

    `live` and `done` are keyed by step name, so each step's jobs are rendered under it and
    a rule that several steps happen to share (two phases both run `train`) is never merged.
    Jobs the step logs do not account for land under the empty key.
    """
    out = {"steps": [], "live": {}, "done": {}, "condor": {}, "extra": [], "nocheckout": False}
    for line in stdout.splitlines():
        if line.startswith("STEP|"):
            _, name, st, win, prog, last = (line.split("|", 5) + [""] * 6)[:6]
            colour = ("\033[32m" if st == "exit=0" else "\033[31m" if st.startswith("exit=") or st in ("error", "stalled")
                      else "\033[33m" if st == "running" else "")
            out["steps"].append((name, f"{colour}{st:12s}\033[0m {win:7s} {prog:28s} {last[:90]}".rstrip()))
        elif line.startswith("CONDOR|"):
            _, step, sched, code, n = (line.split("|", 4) + [""] * 5)[:5]
            out["condor"].setdefault(step, []).append({"sched": sched, "state": code, "n": n})
        elif line.startswith("SLURM|"):
            f = (line.split("|") + [""] * 12)[:12]
            out["live"].setdefault(f[2], []).append(
                dict(zip(("jid", "rule", "state", "el", "lim", "node", "cpus", "mem", "tres", "tail"),
                         [f[1]] + f[3:11] + [f[11][:100]])))
        elif line.startswith("SLURMDONE|"):
            f = (line.split("|") + [""] * 7)[:7]
            out["done"].setdefault(f[2], []).append(
                dict(zip(("jid", "rule", "state", "el", "rss"), [f[1]] + f[3:])))
        elif line.startswith("SINFO|"):
            _, part, nodes, state, gres = (line.split("|") + [""] * 5)[:5]
            out["extra"].append(f"cluster {part} {nodes} node(s) {state} {gres}")
        elif line == "NOCHECKOUT":
            out["nocheckout"] = True
    return out


STATE_GLYPH = {"exit=0": ("\u2713", "\033[32m"), "running": ("\u25cf", "\033[33m"),
               "error": ("\u2717", "\033[31m"), "stalled": ("?", "\033[31m"),
               "not started": ("\u00b7", ""), "unreachable": ("!", "\033[31m")}


def _state_word(text: str) -> str:
    """The bare state word out of a rendered step line."""
    plain = re.sub(r"\033\[[0-9;]*m", "", text).strip()
    word = plain.split("  ")[0].strip()
    return word if word in STATE_GLYPH else ("exit=n" if word.startswith("exit=") else word)


def _summary_line(r: dict, parsed: dict, width: int) -> str:
    """One line per roast: what each step is, and what is happening right now."""
    glyphs, running = [], []
    for step in r["steps"]:
        host, name = step["host"], step["name"]
        st = parsed.get(host)
        if st is None:
            state = "not started"
        elif st.get("error"):
            state = "unreachable"
        else:
            state = _state_word(dict(st["steps"]).get(name, "not started"))
        mark, colour = STATE_GLYPH.get(state, ("\u2717", "\033[31m"))
        glyphs.append(f"{colour}{name[:8]}{mark}\033[0m")
        if state == "running":
            tail = ""
            live = (st["live"].get(name) or [{}])[0] if st else {}
            if live.get("tail"):
                tail = live["tail"]
            else:
                tail = re.sub(r"\033\[[0-9;]*m", "", dict(st["steps"])[name]).split("  ")[-1]
            # progress bars pad themselves with runs of spaces; squeeze so the budget buys signal
            tail = " ".join(tail.split())
            running.append(f"{name} on {host}: {tail[:46]}" if tail else f"{name} on {host}")
    # While something is running, what it is doing is the news.  Once nothing is, the useful thing
    # is where to read the results, so a finished roast carries its cupping note like a cleaned one.
    note = "  ".join(running) or (f"published  {docs_page_url(r['id'])}"
                                  if r.get("publish", {}).get("url") else "")
    marks = " ".join(glyphs)
    visible = len(re.sub(r"\033\[[0-9;]*m", "", marks))
    return f"  {r['id']:<{width}s}  {marks}{' ' * max(1, 24 - visible)} {note}".rstrip()


def _by_family(roasts: list[dict]) -> list[tuple[str, dict]]:
    """(family, roast) in catalogue order: families alphabetically, newest first within one.

    The same split the cupping notes use for their sub-pages, so a production reads the same way
    in the terminal as on the website.
    """
    families = {}
    for r in roasts:
        families.setdefault(roast_category(r), []).append(r)
    out = []
    for fam in sorted(families):
        out += [(fam, r) for r in sorted(families[fam], key=lambda x: x["created"], reverse=True)]
    return out


def _links(r: dict) -> list[str]:
    """Where a roast can be read once it is published: the cupping note, the results, the archive."""
    out = [f"docs:    {docs_page_url(r['id'])}"]
    if (r.get("publish") or {}).get("url"):
        out.append(f"results: {r['publish']['url']}")
    if (r.get("archive") or {}).get("eos"):
        out.append(f"archive: {r['archive']['eos']}/")
    return out


def _cleaned_summary(r: dict, width: int) -> str:
    """One line for a roast whose checkouts have been removed.

    No host is contacted: `clean` refuses unless every step ended exit=0 and both EOS copies were
    verified, so being cleaned at all is what the glyphs record.
    """
    mark, colour = STATE_GLYPH["exit=0"]
    glyphs = " ".join(f"{colour}{s['name'][:8]}{mark}\033[0m" for s in r["steps"])
    visible = len(re.sub(r"\033\[[0-9;]*m", "", glyphs))
    note = f"cleaned {r['cleaned']['ts'][:10]}  {docs_page_url(r['id'])}"
    return f"  {r['id']:<{width}s}  {glyphs}{' ' * max(1, 24 - visible)} {note}".rstrip()


def _is_step_worker(pod: dict, r: dict, step_name: str, jname: str) -> bool:
    """Is `pod` a worker of this roast's step? By label when it has one (older pods may lack
    `step`), else by the roast hash nautilus_submit.py puts in the pod name."""
    md = pod.get("metadata", {})
    pname = md.get("name", "")
    if jname in pname:                                   # the step's own orchestrator
        return False
    labels = md.get("labels") or {}
    if labels.get("roast"):
        return labels["roast"] == r["id"] and labels.get("step", step_name) == step_name
    h = hashlib.sha256(r["id"].encode()).hexdigest()[:6]
    return pname.startswith(f"smk-{h}-")


def _parse_nautilus_status(cfg: dict, r: dict, steps: list[dict], host: str = "nautilus") -> dict:
    hc = host_cfg(cfg, host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    out = {"steps": [], "live": {}, "done": {}, "condor": {}, "k8s_pods": {}, "extra": [], "nocheckout": False, "error": None}

    # Query all pods in namespace to catch both labeled orchestrator and worker jobs
    res = sh(k8s_cmd("get", "pods", "-n", ns, "-o", "json", context=ctx), check=False)
    all_pods = []
    if res.returncode == 0 and res.stdout.strip():
        try:
            all_pods = json.loads(res.stdout).get("items", [])
        except Exception:
            pass

    for s in steps:
        name = s["name"]
        jname = _k8s_job_name(r, s)
        jres = sh(k8s_cmd("get", "job", jname, "-n", ns, "-o", "json", context=ctx), check=False)
        job_info = {}
        if jres.returncode == 0 and jres.stdout.strip():
            try:
                job_info = json.loads(jres.stdout)
            except Exception:
                pass

        if not job_info:
            st = "not started"
            colour = ""
            prog = ""
        else:
            status_f = job_info.get("status", {})
            if status_f.get("succeeded", 0) > 0:
                st = "exit=0"
                colour = "\033[32m"
            elif status_f.get("active", 0) > 0:
                st = "running"
                colour = "\033[33m"
            elif status_f.get("failed", 0) > 0:
                st = "error"
                colour = "\033[31m"
            else:
                st = "pending"
                colour = ""

            # Child worker pods (nautilus_submit.py): labelled roast=<id>, step=<step>, and named
            # smk-<sha256(id)[:6]>-<rule>-... Other roasts' pods in the shared namespace must not count.
            child_pods = [p for p in all_pods if _is_step_worker(p, r, name, jname)]

            n_done, n_run, n_pend, n_fail = 0, 0, 0, 0
            rows = []
            for p in sorted(child_pods, key=lambda x: x.get("metadata", {}).get("name", "")):
                pname = p.get("metadata", {}).get("name", "")
                phase = p.get("status", {}).get("phase", "Unknown")
                node = p.get("spec", {}).get("nodeName", "-")
                c_status = p.get("status", {}).get("containerStatuses", [{}])[0] if p.get("status", {}).get("containerStatuses") else {}
                state_desc = phase
                if c_status:
                    state = c_status.get("state", {})
                    if "waiting" in state:
                        state_desc = state["waiting"].get("reason", "Waiting")
                    elif "terminated" in state:
                        reason = state["terminated"].get("reason", "Terminated")
                        ec = state["terminated"].get("exitCode", 0)
                        state_desc = f"{reason}({ec})"
                    elif "running" in state:
                        state_desc = "Running"

                is_fail = phase == "Failed" or (any(k in state_desc for k in ["CrashLoop", "Error", "ImagePull", "Terminated", "OOMKilled"]) and not state_desc.startswith("Completed(0)"))
                is_done = phase == "Succeeded" or state_desc == "Completed(0)"
                is_pend = phase == "Pending" or state_desc in ("ContainerCreating", "PodInitializing", "Waiting")
                is_run = phase == "Running" and state_desc == "Running"

                if is_fail:
                    n_fail += 1
                    pcol = "\033[31m"
                elif is_done:
                    n_done += 1
                    pcol = "\033[32m"
                elif is_pend:
                    n_pend += 1
                    pcol = "\033[33m"
                else:
                    n_run += 1
                    pcol = "\033[36m"

                rows.append(f"{host:8s} {pname[:28]:28s} {pcol}{state_desc:14s}\033[0m node={node}")
            out["k8s_pods"][name] = rows

            # Extract any Snakemake step completion from orchestrator log
            smk_prog = ""
            log_res = sh(k8s_cmd("logs", "-n", ns, f"job/{jname}", "--tail=60", context=ctx), check=False)
            if log_res.returncode == 0 and log_res.stdout:
                m = re.findall(r"(\d+ of \d+ steps \(\d+%\) done)", log_res.stdout)
                if m:
                    smk_prog = m[-1]

            summary_parts = []
            if n_run > 0: summary_parts.append(f"{n_run} running")
            if n_pend > 0: summary_parts.append(f"{n_pend} pending")
            if n_fail > 0: summary_parts.append(f"\033[31m{n_fail} failed\033[0m")
            if n_done > 0: summary_parts.append(f"\033[32m{n_done} done\033[0m")

            k8s_summary = f"k8s: {', '.join(summary_parts)}" if summary_parts else "k8s-job"
            if smk_prog:
                prog = f"{smk_prog} ({k8s_summary})"
            else:
                prog = k8s_summary

        out["steps"].append((name, f"{colour}{st:12s}\033[0m {prog}".rstrip()))

    if all_pods:
        out["extra"].append(f"{host} {len(all_pods)} pod(s) in namespace {ns}")

    return out


def _gather_status(cfg: dict, r: dict) -> dict:
    """{host: parsed status} for every host a roast has a checkout on (one ssh/kubectl round per host)."""
    parsed = {}
    for host, hinfo in r["hosts"].items():
        if host in K8S_HOSTS:
            parsed[host] = _parse_nautilus_status(cfg, r, [s for s in r["steps"] if s["host"] == host], host=host)
            continue
        target = roast_ssh(cfg, r, host)
        res = ssh_run(target, _status_script(r, hinfo["checkout"], [s for s in r["steps"] if s["host"] == host], host), check=False)
        if res.returncode == 255:
            node = target.split("@")[-1]
            parsed[host] = {"error": f"{node} unreachable — the driver is gone; "
                                     f"`{TOOL} resume <id> --step <step>` moves this roast to a live node"}
        elif res.returncode != 0:
            parsed[host] = {"error": f"ssh failed ({target}): {res.stderr.strip()[:80]}"}
        else:
            st = _parse_status(res.stdout)
            st["error"] = f"checkout missing at {hinfo['checkout']}" if st["nocheckout"] else None
            parsed[host] = st
    return parsed


def cmd_status(args) -> None:
    cfg = load_config()
    roasts = [load_roast(args.id)] if args.id else [r for r in all_roasts() if r.get("hosts")]
    if args.active:
        roasts = [r for r in roasts if not r.get("cleaned")]
    # Naming a roast means you want its detail; asking for all of them means you want the shape.
    detail = args.detail or (bool(args.id) and not args.summary)
    width = max((len(r["id"]) for r in roasts), default=10)
    # Grouped by the same families as the catalogue's sub-pages, newest first within a family,
    # so the terminal and the website order a production the same way.
    last_family = None
    for family, r in _by_family(roasts):
        if not args.id and family != last_family:
            print(f"\n\033[1m{family}\033[0m")
            last_family = family
        # A cleaned roast has no checkout left to ask about, so it costs no ssh at all.  This is
        # most of what makes `status` fast once a production is finished.
        if r.get("cleaned"):
            if not detail:
                print(_cleaned_summary(r, width))
                continue
            print(f"\n\033[1m{r['id']}\033[0m  barista {r['barista']['sha'][:7]}  coffea4bees {r['coffea4bees']['sha'][:7]}  {r['config']['source']}")
            w = max(4, min(30, max((len(s["name"]) for s in r["steps"]), default=4)))
            for step in r["steps"]:
                print(f"  {step['name']:<{w}s} {step['host']:7s} exit=0 (checkout removed)")
            print(f"  {'':<{w}s} cleaned {r['cleaned']['ts'][:10]} from " + ", ".join(r["cleaned"]["hosts"])
                  + f"; `{TOOL} checkout {r['id']}` rebuilds it")
            for line in _links(r):
                print(f"  {'':<{w}s} {line}")
            continue
        if detail:
            print(f"\n\033[1m{r['id']}\033[0m  barista {r['barista']['sha'][:7]}  coffea4bees {r['coffea4bees']['sha'][:7]}  {r['config']['source']}")
        # One ssh per host, but the report is ordered by step: a roast is a pipeline, and
        # which machine a phase happens to run on matters less than where the pipeline is.
        parsed = _gather_status(cfg, r)
        if not detail:
            print(_summary_line(r, parsed, width))
            continue
        # Width follows the longest step name of THIS roast: a `--step host:Snakefile` name
        # can be long, and truncating it would hide the argument you need to type back.
        w = max(4, min(30, max((len(s["name"]) for s in r["steps"]), default=4)))
        pad = " " * (w + 8)
        for step in r["steps"]:
            name, host = step["name"], step["host"]
            st = parsed.get(host)
            if st is None:
                print(f"  {name:<{w}s} {host:7s} not checked out")
                continue
            if st.get("error"):
                print(f"  {name:<{w}s} {host:7s} {st['error']}")
                continue
            text = dict(st["steps"]).get(name)
            print(f"  {name:<{w}s} {host:7s} {text if text is not None else 'not reported'}")
            if st.get("condor", {}).get(name):
                for row in _condor_row(st["condor"][name]).splitlines():
                    print(f"{pad}{row}")
            for row in _slurm_rows(st["live"].get(name, []), st["done"].get(name, [])):
                print(f"{pad}{row}")
            if st.get("k8s_pods", {}).get(name):
                for row in st["k8s_pods"][name]:
                    print(f"{pad}{row}")
        for host, st in parsed.items():
            if st.get("error"):
                continue
            for text in st["extra"]:
                print(f"  {'':<{w}s} {host:7s} {text}")
        # Jobs submitted from the checkout that no step log accounts for: things run by hand.
        # A live one is worth seeing (it is holding resources); finished ones are just history,
        # so they are counted rather than listed unless asked for.
        for host, st in parsed.items():
            if st.get("error"):
                continue
            for sched_step, groups in sorted(st.get("condor", {}).items()):
                if sched_step in {n for n, _ in st["steps"]}:
                    continue                      # already shown under its step
                print(f"  {'':<{w}s} {host:7s} condor jobs from a roast this checkout does not know:")
                for row in _condor_row(groups).splitlines():
                    print(f"{pad}{row}")
            stray_live, stray_done = st["live"].get("", []), st["done"].get("", [])
            if stray_live or (stray_done and args.all):
                print(f"  {'':<{w}s} {host:7s} not part of any step (submitted by hand from the checkout):")
                for row in _slurm_rows(stray_live, stray_done if args.all else []):
                    print(f"{pad}{row}")
            elif stray_done:
                n = len(stray_done)
                failed = sum(1 for j in stray_done if j["state"] != "COMPLETED")
                # not `detail`: that is the flag controlling this whole block, and rebinding it
                # here turned the rest of a multi-roast `--detail` run back into summary lines
                failed_note = f", {failed} failed" if failed else ""
                print(f"  {'':<{w}s} {host:7s} {n} finished job{'s' if n > 1 else ''} not part of any step{failed_note} (--all to list)")
        if r.get("publish", {}).get("url"):
            for line in _links(r):
                print(f"  {'':<{w}s} {line}")


ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def _roast_snapshot(cfg: dict, r: dict) -> dict:
    """JSON-ready state of one roast for the HTML monitor: the data `status --detail` prints, as fields."""
    snap = {"id": r["id"], "label": r.get("label", r["id"]), "family": roast_category(r),
            "created": r["created"], "config": r["config"]["source"], "steps": [], "errors": [],
            "cleaned": bool(r.get("cleaned")), "docs": (r.get("publish") or {}).get("url", "")}
    if r.get("cleaned"):
        snap["steps"] = [{"name": s["name"], "host": s["host"], "state": "exit=0", "pct": 100, "detail": "checkout removed", "jobs": []}
                         for s in r["steps"]]
        return snap
    parsed = _gather_status(cfg, r)
    for host, st in parsed.items():
        if st.get("error"):
            snap["errors"].append(f"{host}: {st['error']}")
    for step in r["steps"]:
        name, host = step["name"], step["host"]
        st = parsed.get(host)
        if st is None or st.get("error"):
            snap["steps"].append({"name": name, "host": host, "state": "unreachable" if st else "not started",
                                  "pct": None, "detail": "", "jobs": []})
            continue
        text = ANSI_RE.sub("", dict(st["steps"]).get(name, "not started"))
        state = _state_word(text)
        m = re.search(r"(\d+) of (\d+) steps \((\d+)%\) done", text)
        pct = int(m.group(3)) if m else (100 if state == "exit=0" else None)
        detail = " ".join(text.replace(m.group(0), "").split()[1:]) if m else " ".join(text.split()[1:])
        jobs = []
        if st.get("condor", {}).get(name):
            jobs += _condor_row(st["condor"][name]).splitlines()
        jobs += _slurm_rows(st["live"].get(name, []), st["done"].get(name, []))
        jobs += st.get("k8s_pods", {}).get(name, [])
        snap["steps"].append({"name": name, "host": host, "state": state, "pct": pct,
                              "done": int(m.group(1)) if m else None, "total": int(m.group(2)) if m else None,
                              "detail": detail[:160], "jobs": [" ".join(ANSI_RE.sub("", j).split()) for j in jobs]})
    return snap


def _roast_finished(snap: dict) -> bool:
    return bool(snap["steps"]) and all(s["state"] == "exit=0" for s in snap["steps"])


def cmd_monitor(args) -> None:
    """Serve a self-refreshing HTML dashboard of roast progress (stdlib http.server, bound to localhost)."""
    import http.server
    import threading
    import time

    cfg = load_config()
    page = Path(__file__).with_name("roast_monitor.html")
    if not page.exists():
        die(f"{page} is missing")
    snaps: dict[str, dict] = {}                  # id -> snapshot (+ "polled": epoch seconds)
    lock = threading.Lock()
    force = threading.Event()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)

    def wanted() -> list[dict]:
        if args.ids:
            return [load_roast(i) for i in args.ids]
        return [r for r in all_roasts() if r.get("hosts") and not r.get("cleaned")]

    def poll(r: dict) -> None:
        try:
            snap = _roast_snapshot(cfg, r)
        except Exception as e:                   # one bad roast must not blank the page
            snap = {"id": r["id"], "label": r.get("label", r["id"]), "family": roast_category(r), "created": r["created"],
                    "config": r["config"]["source"], "steps": [], "errors": [f"monitor: {e}"], "cleaned": False, "docs": ""}
        snap["polled"] = time.time()
        with lock:
            snaps[r["id"]] = snap

    def loop() -> None:
        while True:
            try:
                todo = []
                for r in wanted():
                    old = snaps.get(r["id"])
                    # a roast whose every step is exit=0 cannot change; the refresh button re-polls it anyway
                    if old and _roast_finished(old) and not force.is_set():
                        continue
                    todo.append(r)
                force.clear()
                list(pool.map(poll, todo))
            except Exception as e:
                print(f"monitor loop: {e}", file=sys.stderr)
            force.wait(args.interval)

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/api/status":
                with lock:
                    data = {"now": time.time(), "interval": args.interval,
                            "roasts": sorted(snaps.values(), key=lambda x: x["created"], reverse=True)}
                self._send(200, json.dumps(data).encode(), "application/json")
            elif self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/api/refresh":
                force.set()
                self._send(200, b"{}", "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *a):
            pass

    threading.Thread(target=loop, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    info(f"roast monitor on {url}  (polls every {args.interval}s; Ctrl-C to stop)")
    if not args.no_open:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def copy_settings(kind: str, cfg: dict, r: dict, include_test: bool = False, with_pdfs: bool = False) -> dict:
    """kind = 'publish' | 'archive'.  Defaults <- user config[kind] <- roast.json[kind + '_rules'] + workflow registry extras."""
    base = PUBLISH_DEFAULTS if kind == "publish" else ARCHIVE_DEFAULTS
    ps = dict(base)
    extra = PUBLISH_EXTRA if kind == "publish" else ARCHIVE_EXTRA
    cfg_extra = cfg.get(f"{kind}_extra") or {}
    for src in (cfg.get(kind) or {}, r.get(kind + "_rules") or {}):
        ps.update({k: v for k, v in src.items() if k in base})
    for ex in (extra.get("exclude", []), cfg_extra.get("exclude", [])):
        ps["exclude"] = list(ps["exclude"]) + [e for e in ex if e not in ps["exclude"]]
    for inc in (extra.get("include", []), cfg_extra.get("include", [])):
        ps["include"] = list(ps["include"]) + [i for i in inc if i not in ps["include"]]
    if include_test:
        ps["exclude"] = [e for e in ps["exclude"] if "_test" not in e]
    if kind == "publish" and not with_pdfs:
        ps["include"] = [e for e in ps["include"] if e not in ("*.pdf", "*.svg")]
    return ps


def _copy_script(r: dict, ckpt: str, eos_url: str, dst_dir: str, ps: dict, jobs: int = 32,
                 dry_run: bool = False, with_logs: bool = True, htaccess: bool = False) -> str:
    """Bash for the host: select files under output/ (+ logs/, roasts/<id>/), skip ones already at the
    destination with the same size, xrdcp the rest in parallel.  dst_dir is an absolute EOS path."""
    eos_root = dst_dir.rsplit("/", 1)[0]
    exts = " -o ".join(f"-name {shlex.quote(g)}" for g in ps["include"]) or "-false"
    prune = " ".join(f"-path {shlex.quote(g)} -prune -o" for g in ps["exclude"])
    size = f"-size -{int(ps['max_mb'])}M" if int(ps.get("max_mb") or 0) > 0 else ""
    extra_dirs = f"find logs roasts/{r['id']} -type f;" if with_logs else ""
    dry = "cat \"$LIST\"; echo; echo \"$(wc -l < \"$LIST\") files would be copied (dry run)\"; exit 0" if dry_run else ""
    cern = "cern.ch" in eos_url
    realm = "CERN\\.CH" if cern else "[A-Z.]*"
    ht = textwrap.dedent(f"""\
        # CERN EOS websites return 403 on directories without an index; enable Apache listings once at the root.
        HT=$(mktemp); printf 'Options +Indexes\\n' > "$HT"
        if ! xrdfs $EOS ls -l {eos_root}/.htaccess >/dev/null 2>&1; then
            xrdcp -f -s "$HT" "$EOS/{eos_root}/.htaccess" && echo "directory listings enabled via {eos_root}/.htaccess"
        fi
        rm -f "$HT"
        """) if htaccess else ""
    return textwrap.dedent(f"""\
        set -uo pipefail
        cd {rq(ckpt)} 2>/dev/null || {{ echo "no checkout at {ckpt} on $(hostname): nothing to copy. \\`{TOOL} checkout\\` rebuilds the code, but a cleaned or deleted checkout's outputs are gone" >&2; exit 4; }}
        [ -d .pixi/envs/default/bin ] && PATH="$PWD/.pixi/envs/default/bin:$PATH"
        command -v xrdcp >/dev/null || {{ echo "xrdcp not found on $(hostname)" >&2; exit 2; }}
        {_xrd_auth(eos_url, *proxy_candidates())}
        [ -n "$PROXY" ] || (klist -s 2>/dev/null && klist 2>/dev/null | grep -q "Default principal: .*@{realm}$") || {{ echo "no grid proxy with time left on $(hostname) and no {realm} kerberos ticket: run \\`{TOOL} proxy\\`" >&2; exit 3; }}
        EOS={eos_url}
        DST_BASE=$EOS/{dst_dir}
        LIST=$(mktemp); HAVE=$(mktemp); RAW_HAVE=$(mktemp); TODO=$(mktemp)
        trap 'rm -f "$LIST" "$HAVE" "$RAW_HAVE" "$TODO"' EXIT
        {{ [ -d output ] && find -L output {prune} -type f \\( {exts} \\) {size} -print; \\
           {extra_dirs} \\
           [ -f index.html ] && echo "index.html"; }} | sort -u > "$LIST"
        # Drop legacy intra-output symlink aliases (e.g. output/ttHbb/FvT_closure -> PhaseC_4_FvT_closure)
        # when the canonical target file inside output/ is also selected, while keeping symlinks that
        # point outside output/ (such as upstream_link_stages).
        python3 -c '
import os, sys
list_path = sys.argv[1]
out_real = os.path.realpath("output") if os.path.exists("output") else ""
with open(list_path, "r", errors="replace") as f:
    lines = [ln.rstrip("\\n") for ln in f if ln.strip()]
path_set = set(lines)
kept = []
for p in lines:
    if out_real and p.startswith("output/"):
        rp = os.path.realpath(p)
        if rp == out_real or rp.startswith(out_real + os.sep):
            canon = "output/" + os.path.relpath(rp, out_real)
            if canon != p and canon in path_set and not os.path.islink(p):
                continue
    kept.append(p)
with open(list_path, "w") as f:
    for p in kept:
        print(p, file=f)
' "$LIST" || {{ echo "python symlink dedup failed" >&2; exit 1; }}
        N=$(wc -l < "$LIST")
        {dry}
        # Discover publishable HTML pages and synthesis plots for cupping notes and index summary
        awk '/\\.html$/ && !/^roasts\\// && !/dask-report/ && !/_test/ && !/\\/logs\\// && !/\\/singlefiles\\// {{ print "PAGE:" $0 }}' "$LIST"
        awk '/^output\\/.*\\.(png|svg)$/ && !/\\/raw\\// && !/\\/dataprep\\// && !/\\/singlefiles\\// && !/_test\\// {{ print "PLOT:" $0 }}' "$LIST"
        for f in logs/*_rulegraph.svg logs/*_summary.txt; do [ -s "$f" ] && echo "PAGE:$f"; done
        # What is already there (path<TAB>size), so reruns only copy new or changed files.
        xrdfs $EOS ls -l -R {dst_dir} 2>/dev/null > "$RAW_HAVE" || true
        awk -v b="{dst_dir}/" '$1 !~ /^d/ {{ p=$NF; sub(b,"",p); print p "\\t" $4 }}' "$RAW_HAVE" | sort > "$HAVE"
        rm -f "$RAW_HAVE"
        python3 -c '
import os, sys
have = dict()
with open(sys.argv[2], "r", errors="replace") as f:
    for line in f:
        parts = line.strip().split("\t", 1)
        if len(parts) == 2 and parts[1].isdigit():
            have[parts[0]] = int(parts[1])
with open(sys.argv[1], "r", errors="replace") as f_in, open(sys.argv[3], "w") as f_out:
    for line in f_in:
        p = line.strip()
        if not p:
            continue
        try:
            if have.get(p) != os.path.getsize(p):
                print(p, file=f_out)
        except OSError:
            pass
' "$LIST" "$HAVE" "$TODO" || {{ echo "python diff failed" >&2; exit 1; }}
        T=$(wc -l < "$TODO")
        {ht}
        echo "copying from $(hostname):$PWD -> $DST_BASE"
        echo "$N files selected, $((N-T)) already up to date, $T to copy ({jobs} in parallel)"
        [ "$T" = 0 ] && exit 0
        xrdfs $EOS mkdir -p {dst_dir} 2>/dev/null || true
        export DST_BASE
        if python3 -c 'from XRootD import client' 2>/dev/null; then
            python3 -u -c '
import os, sys
from XRootD import client
from XRootD.client.utils import CopyProgressHandler

todo_path, dst_base, jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(todo_path, "r", errors="replace") as f:
    files = [ln.rstrip("\\n") for ln in f if ln.strip()]

class Handler(CopyProgressHandler):
    def __init__(self):
        self.ok = 0
        self.fail = 0
        self.sources = dict()
    def begin(self, jobId, total, source, target):
        self.sources[jobId] = str(source)
    def end(self, jobId, results):
        src = self.sources.pop(jobId, f"job {{jobId}}")
        if results.ok:
            self.ok += 1
            if self.ok % 100 == 0:
                print(f"  ... {{self.ok}} copied")
        else:
            self.fail += 1
            print(f"FAILED {{src}}: {{results.message}}")

process = client.CopyProcess()
process.parallel(jobs)
for rel in files:
    process.add_job(os.path.abspath(rel), f"{{dst_base}}/{{rel}}", force=True, mkdir=True)
prep = process.prepare()
if not prep.ok:
    print(f"FAILED prepare: {{prep.message}}", file=sys.stderr)
    sys.exit(1)
handler = Handler()
status, _ = process.run(handler)
print(f"done: {{handler.ok}} copied, {{handler.fail}} failed")
sys.exit(1 if (handler.fail > 0 or not status.ok) else 0)
' "$TODO" "$DST_BASE" {jobs}
        else
            tr '\\n' '\\0' < "$TODO" | xargs -0 -P {jobs} -n 25 bash -c '
                for f in "$@"; do
                    xrdcp -f -s "$f" "$DST_BASE/$f" && echo "ok $f" || echo "FAILED $f"
                done
            ' _ \\
                | awk '/^FAILED/ {{ print; fail++ }} /^ok/ {{ ok++; if (ok % 100 == 0) print "  ... " ok " copied" }} END {{ printf "done: %d copied, %d failed\\n", ok, fail; exit fail>0 }}'
        fi
    """)


def _copy_failure_hint(rc: int, credential_hint: str) -> str:
    """Why a copy failed, when the exit code already says.  Guessing "check your proxy" at a
    missing checkout sends people to look at the wrong thing."""
    return {2: " (xrdcp is not on that host)",
            3: " (no grid proxy with time left there)",
            4: " (no checkout on that host: its outputs are gone)"}.get(rc, f" ({credential_hint})")


def _refuse_if_cleaned(r: dict, what: str, allow: bool = False) -> None:
    """A cleaned roast has no checkout, so anything reading from one fails deep inside a remote
    script with a `cd` error.  Say what happened instead, and how to get the checkout back."""
    if r.get("cleaned") and not allow:
        die(f"{r['id']} was cleaned on {r['cleaned']['ts'][:10]}: there is no checkout to {what} from. "
            f"`{TOOL} checkout {r['id']}` rebuilds it from the pinned shas.")


def _refresh_cernbox_analysis_index(eos_base: str, url_base: str) -> None:
    """Regenerate the analysis-level index.html on CERNBox listing all published roasts."""
    if not shutil.which("xrdfs"):
        info("notice: xrdfs not on local PATH, skipping analysis-level index refresh")
        return
    res = sh(["xrdfs", "eosuser.cern.ch", "ls", eos_base], check=False)
    if res.returncode != 0:
        info("warning: could not list CERNBox analysis directory for index refresh")
        return
    roasts = sorted(
        [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and "/." not in ln],
        reverse=True,
    )
    url_base = url_base.rstrip("/")
    rows = "\n".join(
        f'  <li><a href="{url_base}/{ln.rstrip("/").rsplit("/", 1)[-1]}/index.html">'
        f'{ln.rstrip("/").rsplit("/", 1)[-1]}</a></li>'
        for ln in roasts
    )
    title = url_base.rsplit("/", 1)[-1]
    html = (
        f"<!DOCTYPE html><html><head><title>{title}</title></head>"
        f"<body><h2>{title}</h2><ul>\n{rows}\n</ul></body></html>\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
        f.write(html)
        tmp = f.name
    try:
        res = sh(["xrdcp", "-f", "-s", tmp, f"root://eosuser.cern.ch/{eos_base}/index.html"], check=False)
        if res.returncode == 0:
            info(f"analysis index updated: {url_base}/index.html")
        else:
            info("warning: could not update analysis index on CERNBox")
    finally:
        os.unlink(tmp)


def _sync_nautilus_to_host(cfg: dict, r: dict, target_host: str = "cmslpc", publish_mode: bool = False, source_host: str = "nautilus") -> None:
    if source_host not in r.get("hosts", {}) or target_host not in r.get("hosts", {}):
        return
    hc = host_cfg(cfg, source_host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    _ensure_storage_helper(ns, ctx=ctx, host=source_host)
    nautilus_ck = r["hosts"][source_host]["checkout"]
    target_ck = r["hosts"][target_host]["checkout"]
    target_ssh = roast_ssh(cfg, r, target_host)
    info(f"[{source_host}] syncing outputs to [{target_host}]...")
    extra_tar_args = []
    if publish_mode:
        for pat in ("*.pt", "*.root", "*.parquet", "*.coffea", "*.tar.gz", "*.bin", "*.pkl", "*/performance/*", "*/classifier_inputs/*"):
            extra_tar_args.extend(["--exclude", pat])
    p1 = subprocess.Popen(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "tar", "-czf", "-", *extra_tar_args, "-C", nautilus_ck, "output", "logs", context=ctx), stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["ssh", *ssh_opts(target_ssh), target_ssh, f"tar -xzf - -C {rq(target_ck)}"], stdin=p1.stdout)
    p1.stdout.close()
    p2.communicate()
    if p2.returncode == 0:
        info(f"[{source_host}] synced outputs to [{target_host}]")
    else:
        info(f"[{source_host}] sync to [{target_host}] returned code {p2.returncode}")


def _run_nautilus_copy_job(
    cfg: dict,
    r: dict,
    host: str,
    script: str,
    label_suffix: str,
    stdin_text: str | None = None,
    timeout: int = 900,
) -> subprocess.CompletedProcess:
    """Run a short-lived barista:latest Kubernetes Job on *host* for publish/archive XRootD transfers."""
    hc = host_cfg(cfg, host)
    ns = hc.get("namespace", "cms-cmu")
    ctx = hc.get("context", "")
    user = hc.get("user", getpass.getuser())
    ckpt = r["hosts"][host]["checkout"]
    ref = hc.get("reference", f"/workspace/users/{user}/barista")
    _ensure_storage_helper(ns, ctx=ctx, host=host)
    _push_nautilus_proxy(cfg, ns, [f"{ckpt}/proxy/x509_proxy", f"{ref}/proxy/x509_proxy"], ctx=ctx, host=host)

    import base64
    import uuid
    b64_script = base64.b64encode(script.encode("utf-8")).decode("utf-8")
    if stdin_text is not None:
        b64_stdin = base64.b64encode(stdin_text.encode("utf-8")).decode("utf-8")
        run_cmd = f'echo "{b64_stdin}" | base64 -d > /tmp/stdin_payload && bash /tmp/copy_script.sh < /tmp/stdin_payload'
    else:
        run_cmd = "bash /tmp/copy_script.sh"

    roast_hash = hashlib.sha256(r["id"].encode("utf-8")).hexdigest()[:6]
    uid = uuid.uuid4().hex[:6]
    jname = f"smk-{roast_hash}-{label_suffix}-{uid}"[:63].strip("-")
    roast_label = r["id"] if len(r["id"]) <= 63 else f"{r['id'][:50]}-{hashlib.sha256(r['id'].encode()).hexdigest()[:12]}"
    image = hc.get("analysis_image", "gitlab-registry.nrp-nautilus.io/cms-cmu/barista:latest")

    manifest = textwrap.dedent(f"""\
        apiVersion: batch/v1
        kind: Job
        metadata:
          name: {jname}
          namespace: {ns}
          labels:
            roast: "{roast_label}"
            app: "roast-copy"
        spec:
          backoffLimit: 0
          template:
            spec:
              restartPolicy: Never
              containers:
              - name: copy
                image: {image}
                imagePullPolicy: IfNotPresent
                workingDir: {ckpt}
                command: ["bash", "-c"]
                args:
                - |
                  set -e
                  mkdir -p /etc/grid-security && ln -sfn /workspace/shared/certificates /etc/grid-security/certificates 2>/dev/null || true
                  export X509_CERT_DIR=/etc/grid-security/certificates
                  if [ -s "{ckpt}/proxy/x509_proxy" ]; then
                      install -m 600 "{ckpt}/proxy/x509_proxy" /tmp/x509_proxy
                      export X509_USER_PROXY=/tmp/x509_proxy
                  fi
                  cd {ckpt}
                  echo "{b64_script}" | base64 -d > /tmp/copy_script.sh
                  {run_cmd}
                resources:
                  limits:
                    cpu: "2"
                    memory: "4Gi"
                  requests:
                    cpu: "2"
                    memory: "4Gi"
                volumeMounts:
                - mountPath: /workspace
                  name: ceph-storage
              volumes:
              - name: ceph-storage
                persistentVolumeClaim:
                  claimName: cms-cmu-storage
    """)

    try:
        ap = subprocess.run(
            k8s_cmd("apply", "--validate=false", "-f", "-", context=ctx),
            input=manifest, text=True, capture_output=True, check=False,
        )
        if ap.returncode != 0:
            return subprocess.CompletedProcess([], ap.returncode, ap.stdout, ap.stderr)
        w = sh(k8s_cmd("wait", "--for=condition=complete", f"job/{jname}", "-n", ns, f"--timeout={timeout}s", context=ctx), check=False)
        logs = sh(k8s_cmd("logs", f"job/{jname}", "-n", ns, context=ctx), check=False)
        return subprocess.CompletedProcess([], w.returncode, logs.stdout, logs.stderr + ("" if w.returncode == 0 else w.stderr))
    finally:
        sh(k8s_cmd("delete", "job", jname, "-n", ns, "--ignore-not-found", context=ctx), check=False)


def _discover_published_plots(cfg: dict, r: dict, pub_host: str, eos_dir: str) -> list[str]:
    """List relative ``output/...`` image paths (.png/.svg) on *pub_host* (or CERNBox EOS)."""
    hinfo = r.get("hosts", {}).get(pub_host) or {}
    ck = hinfo.get("checkout", "")
    if pub_host in K8S_HOSTS:
        hc = host_cfg(cfg, pub_host)
        ns = hc.get("namespace", "cms-cmu")
        ctx = hc.get("context", "")
        find_cmd = (
            f"cd {rq(ck)} && find -L output -type f \\( -name '*.png' -o -name '*.svg' \\) "
            "! -path '*/raw/*' ! -path '*/dataprep/*' ! -path '*/singlefiles/*' "
            "! -path '*_test/*' 2>/dev/null | sort"
        )
        res = sh(k8s_cmd("exec", "-i", "storage-helper", "-n", ns, "--", "sh", "-c", find_cmd, context=ctx), check=False)
        if res.returncode != 0:
            return []
        return [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("output/")]
    script = textwrap.dedent(f"""\
        set -uo pipefail
        if [ -n {rq(ck)} ] && [ -d {rq(ck)}/output ]; then
            cd {rq(ck)}
            find -L output -type f \\( -name '*.png' -o -name '*.svg' \\) \
                ! -path '*/raw/*' ! -path '*/dataprep/*' ! -path '*/singlefiles/*' \
                ! -path '*_test/*' 2>/dev/null | sort
        else
            [ -n {rq(ck)} ] && [ -d {rq(ck)}/.pixi/envs/default/bin ] && PATH="{ck}/.pixi/envs/default/bin:$PATH"
            {_xrd_auth('root://eosuser.cern.ch', *proxy_candidates())}
            if command -v xrdfs >/dev/null 2>&1; then
                xrdfs root://eosuser.cern.ch ls -R {rq(eos_dir + '/output')} 2>/dev/null \
                    | awk -v b="{eos_dir}/" '/\\.(png|svg)$/ {{ sub(b, ""); print }}' | sort
            fi
        fi
    """)
    res = _run(roast_ssh(cfg, r, pub_host), script, check=False)
    if res.returncode != 0:
        return []
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("output/")]


def cmd_publish(args) -> None:
    cfg = load_config()
    r = load_roast(args.id)
    _refuse_if_cleaned(r, "publish", allow=args.docs_only)
    if getattr(args, "category", None):
        r["category"] = args.category.strip()
    analysis = getattr(args, "analysis", None) or r.get("analysis") or detect_analysis(r)
    eos_base, url_base = cernbox_paths(cfg, r, analysis)
    eos_dir = f"{eos_base.rstrip('/')}/{r['id']}"
    url = f"{url_base.rstrip('/')}/{r['id']}/"
    hosts = [args.host] if args.host else list(r["hosts"])
    ok = True
    ps = copy_settings("publish", cfg, r, args.include_test, with_pdfs=getattr(args, "with_pdfs", False))
    if args.dry_run:
        info("publish rules: include=" + " ".join(ps["include"]) + "  exclude=" + " ".join(ps["exclude"]) + f"  max_mb={ps['max_mb']}")
    pages = set(r.get("publish", {}).get("pages", []))
    discovered_plots: set[str] = set()
    if not args.docs_only:
        if not args.host or all(h == args.host or h in K8S_HOSTS for h in r.get("hosts", {})):
            pages = set()   # full publish (or sole publishing host): rebuild from what the host has now
        if not args.dry_run and "cmslpc" in r.get("hosts", {}):
            for kh in K8S_HOSTS:
                if kh in hosts:
                    _sync_nautilus_to_host(cfg, r, "cmslpc", publish_mode=True, source_host=kh)
        pub_hosts = [h for h in hosts if not (h in K8S_HOSTS and "cmslpc" in r.get("hosts", {}))]

        def _publish_one(host: str):
            hinfo = r["hosts"][host]
            copy_script = _copy_script(r, hinfo["checkout"], "root://eosuser.cern.ch", eos_dir, ps, jobs=args.jobs,
                                       dry_run=args.dry_run, with_logs=True, htaccess=True)
            if host in K8S_HOSTS:
                return host, _run_nautilus_copy_job(cfg, r, host, copy_script, "publish")
            return host, _run(roast_ssh(cfg, r, host), copy_script, check=False)

        for h in pub_hosts:
            info(f"[{h}] publishing to {eos_dir}")
        if len(pub_hosts) > 1 and not args.dry_run:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(pub_hosts)) as ex:
                results = list(ex.map(_publish_one, pub_hosts))
        else:
            results = [_publish_one(h) for h in pub_hosts]

        for host, res in results:
            combined_out = res.stdout + res.stderr
            for line in combined_out.splitlines():
                if line.startswith("PAGE:"):
                    page = line.split("PAGE:", 1)[1].strip()
                    if "/" in page and not page.startswith("roasts/"):     # not the roast's own index.html, left in the checkout by a publish
                        pages.add(page)
                elif line.startswith("PLOT:"):
                    plot = line.split("PLOT:", 1)[1].strip()
                    if plot.startswith("output/"):
                        discovered_plots.add(plot)
            filtered_out = "\n".join(
                l for l in combined_out.splitlines() if not l.startswith(("PAGE:", "PLOT:"))
            )
            if filtered_out.strip():
                print(filtered_out.strip())
            if args.dry_run:
                continue
            if res.returncode != 0:
                ok = False
                info(f"[{host}] publish FAILED" + _copy_failure_hint(res.returncode,
                     "CERN auth on that host? try `kinit <user>@CERN.CH` or a voms proxy there"))
            log_event(r, "publish", host=host, ok=res.returncode == 0)
    if args.dry_run:
        return
    prev = r.get("publish") or {}
    sorted_pages = sorted(pages)
    r["publish"] = {"eos": eos_dir, "url": url,
                    "ts": prev.get("ts", now()) if args.docs_only else now(),
                    "ok": prev.get("ok") if args.docs_only else ok,
                    "pages": sorted_pages}
    if args.docs_only:
        r["publish"]["docs_ts"] = now()
    save_roast(r)
    write_docs(r)
    write_index()

    pub_host = None
    for h in hosts:
        if h not in K8S_HOSTS and h in r.get("hosts", {}):
            pub_host = h
            break
    if pub_host is None:
        for h in hosts:
            if h in r.get("hosts", {}):
                pub_host = h
                break

    synthesis_data = None
    spec = roast_synthesis.load_synthesis_spec(ROOT, analysis, getattr(args, "synthesis", None))
    if spec and pub_host:
        plot_files = sorted(discovered_plots) if discovered_plots else _discover_published_plots(cfg, r, pub_host, eos_dir)
        synthesis_data = roast_synthesis.resolve_synthesis(r, spec, plot_files, sorted_pages)
        if not synthesis_data.get("slides"):
            synthesis_data = None
        else:
            info(f"synthesis: resolved {len(synthesis_data['slides'])} slide(s) from {Path(spec.get('_source', '')).name}")

    summary_html = generate_roast_index_html(r, sorted_pages, synthesis=synthesis_data)
    synthesis_html = roast_synthesis.generate_synthesis_html(synthesis_data) if synthesis_data else None
    synthesis_json = json.dumps(synthesis_data, indent=2) + "\n" if synthesis_data else None
    rdir = roast_dir(r["id"])
    if rdir.exists():
        (rdir / "index.html").write_text(summary_html, encoding="utf-8")
        if synthesis_html is not None and synthesis_json is not None:
            (rdir / "synthesis.html").write_text(synthesis_html, encoding="utf-8")
            (rdir / "synthesis.json").write_text(synthesis_json, encoding="utf-8")
    if not args.dry_run and ok:
        if pub_host:
            hinfo = r["hosts"][pub_host]
            ck = hinfo["checkout"]
            upload_files: list[tuple[str, str]] = [("index.html", summary_html)]
            if synthesis_html is not None and synthesis_json is not None:
                upload_files.append(("synthesis.html", synthesis_html))
                upload_files.append(("synthesis.json", synthesis_json))
            fnames = ", ".join(fn for fn, _ in upload_files)
            info(f"[{pub_host}] publishing {fnames} -> {url}")
            payload = json.dumps(dict(upload_files))
            upload_script = textwrap.dedent(f"""\
                set -e
                cd {rq(ck)}
                [ -d .pixi/envs/default/bin ] && PATH="$PWD/.pixi/envs/default/bin:$PATH"
                {_xrd_auth('root://eosuser.cern.ch', *proxy_candidates())}
                python3 -c '
import json, os, shutil, subprocess, sys
data = json.load(sys.stdin)
eos_dir = sys.argv[1]
for fname, content in data.items():
    with open(fname, "w", encoding="utf-8") as f:
        f.write(content)
try:
    from XRootD import client
    proc = client.CopyProcess()
    proc.parallel(max(1, len(data)))
    for fname in data:
        proc.add_job(os.path.abspath(fname), f"root://eosuser.cern.ch/{{eos_dir}}/{{fname}}", force=True, mkdir=True)
    prep = proc.prepare()
    if not prep.ok:
        print(f"prepare failed: {{prep.message}}", file=sys.stderr)
        sys.exit(1)
    st, _ = proc.run()
    if not st.ok:
        print(f"upload failed: {{st.message}}", file=sys.stderr)
        sys.exit(1)
except ImportError:
    if shutil.which("xrdcp"):
        cmd = ["xrdcp", "-f", "-s"]
    elif os.path.isfile("./run_container") and os.access("./run_container", os.X_OK):
        cmd = ["./run_container", "xrdcp", "-f", "-s"]
    else:
        print("xrdcp not found on host", file=sys.stderr)
        sys.exit(2)
    for fname in data:
        r = subprocess.run(cmd + [fname, f"root://eosuser.cern.ch/{{eos_dir}}/{{fname}}"])
        if r.returncode != 0:
            sys.exit(r.returncode)
' {rq(eos_dir)}
            """)
            if pub_host in K8S_HOSTS:
                up_res = _run_nautilus_copy_job(cfg, r, pub_host, upload_script, "pubdoc", stdin_text=payload)
            else:
                target_ssh = roast_ssh(cfg, r, pub_host)
                if _is_local(target_ssh):
                    up_res = subprocess.run(
                        ["bash", "-c", upload_script],
                        input=payload.encode("utf-8"),
                        capture_output=True,
                    )
                else:
                    up_res = subprocess.run(
                        ["ssh", *ssh_opts(target_ssh), target_ssh, f"bash -l -c {rq(upload_script)}"],
                        input=payload.encode("utf-8"),
                        capture_output=True,
                    )
            if up_res.returncode != 0:
                err_msg = up_res.stderr.decode("utf-8", errors="replace").strip()
                info(f"[{pub_host}] warning: failed to upload {fnames}: {err_msg}")
            else:
                for fname, _ in upload_files:
                    if fname == "index.html":
                        info(f"summary roast index: {url}index.html")
                    elif fname == "synthesis.html":
                        info(f"synthesis deck: {url}synthesis.html")
        _refresh_cernbox_analysis_index(eos_base, url_base)

    info(f"results: {url}")
    info(f"docs: {DOCS_PROD / (r['id'] + '.md')} and index.md regenerated; run `{TOOL} commit {r['id']}` to commit the roast manifest")


def cmd_archive(args) -> None:
    """Copy heavy products (.coffea/.root/...) to FNAL EOS under <eos.path>/<id>/, mirroring the checkout layout."""
    cfg = load_config()
    r = load_roast(args.id)
    _refuse_if_cleaned(r, "archive")
    eos = cfg.get("eos") or {}
    area = eos_area(cfg, r.get("analysis") or detect_analysis(r))
    if not area:
        die("set \"eos\": {\"url\": \"root://cmseos.fnal.gov\", \"path\": \"/store/user/<you>/HH4b_prod\"} in " + str(CONFIG_PATH))
    eos_url = eos.get("url", "root://cmseos.fnal.gov")
    dst_dir = f"{area}/{r['id']}"
    ps = copy_settings("archive", cfg, r, args.include_test)
    if args.dry_run:
        info("archive rules: include=" + " ".join(ps["include"]) + "  exclude=" + " ".join(ps["exclude"]) + f"  max_mb={ps['max_mb'] or 'none'}")
    hosts = [args.host] if args.host else list(r["hosts"])
    ok = True
    if not args.dry_run and "cmslpc" in r.get("hosts", {}):
        for kh in K8S_HOSTS:
            if kh in hosts:
                _sync_nautilus_to_host(cfg, r, "cmslpc", source_host=kh)
    for host in hosts:
        if host in K8S_HOSTS and "cmslpc" in r.get("hosts", {}):
            continue
        hinfo = r["hosts"][host]
        info(f"[{host}] archiving to {eos_url}/{dst_dir}")
        copy_script = _copy_script(r, hinfo["checkout"], eos_url, dst_dir, ps, jobs=args.jobs,
                                   dry_run=args.dry_run, with_logs=True, htaccess=False)
        if host in K8S_HOSTS:
            res = _run_nautilus_copy_job(cfg, r, host, copy_script, "archive")
        else:
            res = _run(roast_ssh(cfg, r, host), copy_script, check=False)
        print((res.stdout + res.stderr).strip())
        if args.dry_run:
            continue
        if res.returncode != 0:
            ok = False
            info(f"[{host}] archive FAILED" + _copy_failure_hint(res.returncode,
                 f"grid proxy on that host? `{TOOL} proxy --check`"))
        log_event(r, "archive", host=host, ok=res.returncode == 0)
    if args.dry_run:
        return
    r["archive"] = {"eos": f"{eos_url}/{dst_dir}", "ts": now(), "ok": ok}
    save_roast(r)
    write_docs(r)
    write_index()
    info(f"archive: {eos_url}/{dst_dir}   (list: xrdfs {eos_url} ls -R {dst_dir})")


def _default_commit_message(r: dict) -> str:
    rid = r["id"]
    completed_steps = []
    for h in r.get("history", []):
        if isinstance(h, dict) and h.get("event") == "exit" and h.get("code") == 0:
            step = h.get("step")
            if step and step not in completed_steps:
                completed_steps.append(step)

    details = []
    if completed_steps:
        s_text = f"step{'s' if len(completed_steps) > 1 else ''} {','.join(completed_steps)} done"
        details.append(s_text)
    if r.get("archive", {}).get("ok"):
        details.append("archived")
    if r.get("publish", {}).get("ok"):
        details.append("published")

    summary = "; ".join(details) if details else "update manifest and configuration"
    return f"roast {rid}: {summary}"


def cmd_commit(args) -> None:
    """Commit the roast manifest and associated files under roasts/<id>/ to git, with optional push."""
    r = load_roast(args.id)
    rid = r["id"]
    rdir = roast_dir(rid)
    if not rdir.exists():
        die(f"roast directory {rdir} does not exist")

    rel_rdir = rdir.relative_to(ROOT)

    res_status = sh(["git", "status", "--porcelain", "--", str(rel_rdir)], cwd=ROOT, check=True)
    res_staged = sh(["git", "diff", "--name-only", "--cached", "--", str(rel_rdir)], cwd=ROOT, check=True)

    status_out = res_status.stdout.strip()
    staged_out = res_staged.stdout.strip()

    if not status_out and not staged_out:
        info(f"Nothing to commit in {rel_rdir}")
        return

    if args.message:
        msg = args.message.strip()
        if not msg.startswith(f"roast {rid}"):
            msg = f"roast {rid}: {msg}"
    else:
        msg = _default_commit_message(r)

    if args.dry_run:
        info(f"[dry-run] would stage: git add {rel_rdir}")
        info(f"[dry-run] would commit with message: {msg}")
        if args.push:
            res_branch = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, check=True)
            branch = res_branch.stdout.strip()
            remote = args.remote or "origin"
            info(f"[dry-run] would push to {remote} {branch}")
        return

    info(f"staging {rel_rdir}")
    sh(["git", "add", str(rel_rdir)], cwd=ROOT, check=True)

    res_diff = sh(["git", "diff", "--name-only", "--cached", "--", str(rel_rdir)], cwd=ROOT, check=True)
    if not res_diff.stdout.strip():
        info(f"Nothing staged to commit in {rel_rdir}")
        return

    info(f"committing: {msg.splitlines()[0]}")
    sh(["git", "commit", "-m", msg, "--", str(rel_rdir)], cwd=ROOT, check=True)

    if args.push:
        res_branch = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, check=True)
        branch = res_branch.stdout.strip()
        if not branch or branch == "HEAD":
            die("cannot push from detached HEAD")
        remote = args.remote or "origin"
        info(f"pushing to {remote} {branch}")
        sh(["git", "push", "-u", remote, branch], cwd=ROOT, check=True)



# ---------------------------------------------------------------------------
# Cupping notes (docs/prod)
# ---------------------------------------------------------------------------

def _step_state(r: dict, step: dict) -> str:
    runs = step.get("runs", [])
    if not runs:
        return "not submitted"
    return f"submitted {runs[-1]['ts'][:10]}" + (" (resumed)" if runs[-1].get("resume") else "")


def upstream_published(r: dict) -> list[dict]:
    """The roasts `r` took inputs from -- directly or through an upstream's own upstreams -- with
    where each one is published: [{id, url, pages, refs, via}]. `refs` are the `inputs:` keys `r`
    read from that roast; `via` is the roast that pulled in an indirect one ("" when direct).
    url/pages come from the local manifest and are empty when it is missing or unpublished."""
    refs: dict[str, list[str]] = {}
    for key, ref in (r.get("inputs", {}).get("refs") or {}).items():
        if isinstance(ref, dict) and ref.get("roast"):
            refs.setdefault(ref["roast"], []).append(key)
    out, seen = [], {r.get("id")}
    queue = [(up.get("id"), "") for up in r.get("inputs", {}).get("upstream") or []]
    while queue:
        uid, via = queue.pop(0)
        if not uid or uid in seen:
            continue
        seen.add(uid)
        manifest = roast_dir(uid) / "roast.json"
        up = json.loads(manifest.read_text()) if manifest.exists() else {}
        pub = up.get("publish") or {}
        out.append({"id": uid, "url": pub.get("url", ""), "refs": refs.get(uid, []), "via": via,
                    "pages": [p for p in pub.get("pages", []) if not p.startswith("roasts/")]})
        queue += [(u.get("id"), uid) for u in up.get("inputs", {}).get("upstream") or []]
    return out


def _page_label(p: str) -> str:
    """Short name for a published page: `<dir> gallery` for an index.html, else the file stem."""
    parts = p.split("/")
    if parts[-1] == "index.html" and len(parts) > 1:
        return f"{parts[-2]} gallery"
    return parts[-1].removesuffix(".html")


_TITLE_TOKEN_MAP: dict[str, str] = {
    "fvt": "FvT",
    "svb": "SvB",
    "mvd": "MvD",
    "ma": "MA",
    "jcm": "JCM",
    "nojcm": "noJCM",
    "wjcm": "wJCM",
    "tthbb": "ttHbb",
    "hh4b": "HH4b",
    "ttbar": "ttbar",
    "ttbar3b": "ttbar3b",
    "ttbar4b": "ttbar4b",
    "mc": "MC",
    "vs": "vs",
    "d3": "d3",
    "d4": "d4",
    "t3": "t3",
    "t4": "t4",
    "sr": "SR",
    "sb": "SB",
    "srsb": "SRSB",
    "hcr": "HCR",
    "roc": "ROC",
    "auc": "AUC",
    "ul16": "UL16",
    "ul17": "UL17",
    "ul18": "UL18",
}


def _pretty_page_title(stem: str) -> str:
    """Format a filename stem into a clean title while preserving HEP acronyms."""
    words: list[str] = []
    for raw in stem.replace("-", "_").split("_"):
        if not raw:
            continue
        low = raw.lower()
        if low in _TITLE_TOKEN_MAP:
            words.append(_TITLE_TOKEN_MAP[low])
        elif re.fullmatch(r"(?:v|mix)\d+", low):
            words.append(low)
        else:
            words.append(raw.capitalize())
    return " ".join(words) or stem


def _upstream_page_labels(pages: list[str], roast_id: str = "") -> list[str]:
    """Return human labels for an upstream roast's pages, disambiguating collisions."""
    base = [_page_label(p) for p in pages]
    counts: dict[str, int] = {}
    for lbl in base:
        counts[lbl] = counts.get(lbl, 0) + 1
    generic = {"output", "plots", "analyze", "hcr", "models"}
    if roast_id:
        generic.add(roast_id.lower())

    def _ancestors(p: str) -> list[str]:
        parts = p.split("/")
        end = len(parts) - (2 if parts[-1] == "index.html" and len(parts) > 1 else 1)
        return [seg for seg in reversed(parts[:end]) if seg and seg.lower() not in generic]

    resolved = list(base)
    depths = [1 if counts[b] > 1 else 0 for b in base]
    ancestors = [_ancestors(p) for p in pages]
    while True:
        for i in range(len(pages)):
            if depths[i] > 0:
                pref = " / ".join(reversed(ancestors[i][:depths[i]]))
                resolved[i] = f"{pref} / {base[i]}" if pref else pages[i]
        cur_counts: dict[str, int] = {}
        for lbl in resolved:
            cur_counts[lbl] = cur_counts.get(lbl, 0) + 1
        bumped = False
        for i in range(len(pages)):
            if cur_counts[resolved[i]] > 1 and depths[i] < len(ancestors[i]):
                depths[i] += 1
                bumped = True
        if not bumped:
            for i in range(len(pages)):
                if cur_counts[resolved[i]] > 1:
                    resolved[i] = pages[i]
            break
    return resolved


def _fvt_has_extra_plots(r: dict) -> bool:
    """True unless the roast config explicitly disables both FvT input and weight plots."""
    rid = str(r.get("id", "")).strip()
    if not rid:
        return True
    cfg_path = roast_dir(rid) / "config.yml"
    if not cfg_path.exists():
        return True
    try:
        text = cfg_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True
    try:
        import yaml  # optional dependency
        data = yaml.safe_load(text) or {}
        pe = data.get("phase_e_fvt")
        if isinstance(pe, dict) and "plot_inputs" in pe and "plot_weights" in pe:
            return bool(pe.get("plot_inputs") or pe.get("plot_weights"))
    except Exception:
        pass
    m = re.search(r"(?ms)^phase_e_fvt:\s*\n((?:[ \t].*\n?)*)", text)
    if not m:
        return True
    block = m.group(1)
    mi = re.search(r"(?m)^\s+plot_inputs:\s*(true|false|yes|no)\b", block, re.I)
    mw = re.search(r"(?m)^\s+plot_weights:\s*(true|false|yes|no)\b", block, re.I)
    if mi and mw:
        return mi.group(1).lower() in ("true", "yes") or mw.group(1).lower() in ("true", "yes")
    return True


def write_docs(r: dict) -> None:
    DOCS_PROD.mkdir(parents=True, exist_ok=True)
    b, c = r["barista"], r["coffea4bees"]
    url = r.get("publish", {}).get("url", "")
    lines = [
        f"# {r['id']}",
        "",
        f"*{r.get('label','')} — roasted by {r.get('owner','?')} on {r['created'][:10]}*",
        "",
        "| | |",
        "|---|---|",
        f"| barista | [`{b['sha'][:12]}`]({b['web']}/-/commit/{b['sha']}) |",
        f"| coffea4bees | [`{c['sha'][:12]}`]({c['web']}/-/commit/{c['sha']}) |",
        f"| config | `{r['config']['source']}` (sha256 `{r['config']['sha256'][:12]}`) — [captured copy]({url}roasts/{r['id']}/config.yml) |" if url
        else f"| config | `{r['config']['source']}` (sha256 `{r['config']['sha256'][:12]}`) |",
        (f"| validation | {'✅ valid' if r['config']['validation'].get('valid') else '❌ invalid'} ({r['config']['validation'].get('errors', 0)} error(s), {r['config']['validation'].get('warnings', 0)} warning(s)) |" if r.get("config", {}).get("validation") else ""),
        f"| results | [{url}]({url}) |" if url else "| results | not published |",
        f"| manifest | [roast.json]({url}roasts/{r['id']}/roast.json) |" if url else "",
        (f"| production area | `{r['user_paths']['eos_prod']}/{r['id']}/` |" if r.get("user_paths", {}).get("eos_prod") else ""),
        (f"| archive (EOS) | `{r['archive']['eos']}/` (list: `xrdfs root://{r['archive']['eos'].split('//')[1]} ls -R /{r['archive']['eos'].split('//')[2]}`) |"
         if r.get("archive", {}).get("eos") else ""),
        (f"| checkouts | removed {r['cleaned']['ts'][:10]}; `{TOOL} checkout {r['id']}` rebuilds them from the pinned shas |"
         if r.get("cleaned") else ""),
        "",
        "## Steps",
        "",
        "| step | host | snakefile | state | logs & artifacts |",
        "|---|---|---|---|---|",
    ]
    pages = r.get("publish", {}).get("pages", [])
    for s in r["steps"]:
        artifacts = []
        if url:
            artifacts.append(f"[log]({url}logs/{s['name']}.log)")
            if not pages or f"logs/{s['name']}_rulegraph.svg" in pages:
                artifacts.append(f"[dag]({url}logs/{s['name']}_rulegraph.svg)")
            if not pages or f"logs/{s['name']}_summary.txt" in pages:
                artifacts.append(f"[summary]({url}logs/{s['name']}_summary.txt)")
        art_str = " · ".join(artifacts) if artifacts else ""
        lines.append(f"| {s['name']} | {s['host']} | `{s['snakefile']}` {s.get('targets','')} | {_step_state(r, s)} | {art_str} |")
    if url and pages:
        # galleries (…/index.html) and cutflow closure tables (…/cutflow_*.html), grouped by workflow dir
        lines += ["", "## Pages", "", "| workflow | page |", "|---|---|"]
        for p in pages:
            parts = p.split("/")
            if len(parts) == 1:
                wf = "root"
                name = parts[0].removesuffix(".html")
            else:
                wf = parts[2] if len(parts) > 3 else parts[-2]          # output/<label>/<workflow>/...
                name = parts[-2] + " gallery" if parts[-1] == "index.html" else parts[-1].removesuffix(".html")
            lines.append(f"| {wf} | [{name}]({url}{p}) |")
    ups = upstream_published(r)
    if ups:
        lines += ["", "## Upstream roasts", "", "| roast | inputs taken | results |", "|---|---|---|"]
        for up in ups:
            taken = ", ".join(f"`{k}`" for k in up["refs"]) or (f"via `{up['via']}`" if up["via"] else "")
            res = f"[{len(up['pages'])} pages]({up['url']})" if up["url"] else "not published"
            lines.append(f"| `{up['id']}` | {taken} | {res} |")
    if r.get("notes"):
        lines += ["", "## Notes", "", r["notes"]]
    lines += ["", "## History", ""]
    for h in r.get("history", []):
        extra = " ".join(f"{k}={v}" for k, v in h.items() if k not in ("ts", "event"))
        lines.append(f"- {h['ts']} {h['event']} {extra}")
    (DOCS_PROD / f"{r['id']}.md").write_text("\n".join(l for l in lines if l is not None) + "\n")


def generate_roast_index_html(r: dict, pages: list[str] | None = None, synthesis: dict | None = None) -> str:
    """Generate a standalone, rich HTML summary page (index.html) for the root of the published roast folder on CERNBox."""
    syn_card_html, syn_css, syn_js = roast_synthesis.render_inline_synthesis_card(synthesis)
    rid = html.escape(str(r.get("id", "")))
    label = html.escape(str(r.get("label", "")))
    owner = html.escape(str(r.get("owner", "unknown")))
    created = html.escape(str(r.get("created", ""))[:19])
    analysis = html.escape(str(r.get("analysis") or detect_analysis(r) or "HH4b"))

    pub_info = r.get("publish", {})
    pub_ok = pub_info.get("ok")
    pub_ts = html.escape(str(pub_info.get("ts", ""))[:19])

    if pub_ok is True:
        status_badge = '<span class="badge badge-success">● Published</span>'
    elif pub_ok is False:
        status_badge = '<span class="badge badge-danger">● Failed</span>'
    else:
        status_badge = '<span class="badge badge-warning">● Unpublished</span>'

    b = r.get("barista", {})
    c = r.get("coffea4bees", {})
    b_sha = str(b.get("sha", ""))
    c_sha = str(c.get("sha", ""))
    b_web = b.get("web", "https://gitlab.cern.ch/cms-cmu/barista")
    c_web = c.get("web", "https://gitlab.cern.ch/cms-cmu/coffea4bees")

    b_link = f'<a href="{b_web}/-/commit/{b_sha}" target="_blank" class="code-link">{b_sha[:8]}</a>' if b_sha else "—"
    c_link = f'<a href="{c_web}/-/commit/{c_sha}" target="_blank" class="code-link">{c_sha[:8]}</a>' if c_sha else "—"

    cfg_src = html.escape(str(r.get("config", {}).get("source", "—")))
    cfg_sha = html.escape(str(r.get("config", {}).get("sha256", ""))[:12])

    val = r.get("config", {}).get("validation")
    if val:
        if val.get("valid"):
            n_warn = val.get("warnings", 0)
            val_badge = f'<span class="badge badge-success">VALID</span> <span class="muted">({n_warn} warning{"s" if n_warn != 1 else ""})</span>'
        else:
            n_err = val.get("errors", 0)
            val_badge = f'<span class="badge badge-danger">FAILED</span> <span class="muted">({n_err} error{"s" if n_err != 1 else ""})</span>'
    else:
        val_badge = '<span class="badge badge-secondary">Not audited</span>'

    hosts = list(r.get("hosts", {}).keys())
    hosts_html = " ".join(f'<span class="badge badge-host">{html.escape(h)}</span>' for h in hosts) or "—"

    if pages is None:
        pages = r.get("publish", {}).get("pages", [])

    history = r.get("history", [])
    step_rows = []
    for s in r.get("steps", []):
        sname = html.escape(str(s.get("name", "")))
        shost = html.escape(str(s.get("host", "")))
        snakefile = html.escape(str(s.get("snakefile", "")))
        targets = html.escape(str(s.get("targets", "")))

        last_exit = None
        for h in history:
            if isinstance(h, dict) and h.get("event") == "exit" and h.get("step") == s.get("name"):
                last_exit = h.get("code")

        if last_exit == 0:
            st_badge = '<span class="badge badge-success">Done</span>'
        elif last_exit is not None:
            st_badge = f'<span class="badge badge-danger">Exit {last_exit}</span>'
        else:
            state_text = _step_state(r, s)
            st_badge = f'<span class="badge badge-secondary">{html.escape(state_text)}</span>'

        log_path = f"logs/{s.get('name')}.log"
        rulegraph_path = f"logs/{s.get('name')}_rulegraph.svg"
        summary_path = f"logs/{s.get('name')}_summary.txt"

        links = [f'<a href="{log_path}" class="file-link">{sname}.log</a>']
        if pages is None or rulegraph_path in pages:
            links.append(f'<a href="{rulegraph_path}" class="pill-link" target="_blank" title="View Snakemake Rulegraph SVG">📊 DAG</a>')
        if pages is None or summary_path in pages:
            links.append(f'<a href="{summary_path}" class="pill-link" target="_blank" title="View Snakemake Execution Summary">📋 Summary</a>')
        log_cell = " ".join(links)

        target_str = f" <span class='muted'>({targets})</span>" if targets else ""
        step_rows.append(f"""
        <tr>
            <td><strong>{sname}</strong></td>
            <td><span class="badge badge-host">{shost}</span></td>
            <td><code>{snakefile}</code>{target_str}</td>
            <td>{st_badge}</td>
            <td>{log_cell}</td>
        </tr>""")

    steps_table_html = "\n".join(step_rows) if step_rows else "<tr><td colspan='5' class='muted'>No steps registered</td></tr>"

    featured_cards = []
    gallery_cards = []
    seen_gallery_urls = set()
    models_dict = {}
    stage_items = {s.get("id", f"stage_{i}"): [] for i, s in enumerate(STAGES)}
    galleries = []
    cutflows = []
    others = []

    is_bkg_roast = ("bkg_syst" in r.get("analysis", "").lower()
                    or "bkg_syst" in r.get("id", "").lower()
                    or any("bkg" in s.get("name", "").lower() for s in r.get("steps", [])))

    for p in pages:
        p_esc = html.escape(p)
        parts = p.split("/")
        filename = parts[-1]
        lower_p = p.lower()

        if p == "index.html" or p.startswith("roasts/"):
            continue
        if p.startswith("logs/") and (filename.endswith("_rulegraph.svg") or filename.endswith("_summary.txt")):
            continue

        # Check for 16 models in Stage C: .../models/mix_(\d+)/...
        # Only populate models_dict if this roast is actually a background systematics roast
        m_mix = re.search(r"/models/mix_(\d+)/", p)
        if m_mix and is_bkg_roast:
            idx = int(m_mix.group(1))
            if idx not in models_dict:
                models_dict[idx] = {}
            if filename == "yields.html":
                models_dict[idx]["yields"] = p
            elif "plots/analyze/HCR" in p:
                if re.fullmatch(r"index_group_\d+\.html", filename) and (p.rsplit("/HCR/", 1)[0] + "/index.html") in pages:
                    continue
                if "hcr" not in models_dict[idx]:
                    models_dict[idx]["hcr"] = p
            elif "plots/analyze" in p:
                models_dict[idx]["analyze"] = p
            elif "plots/index.html" in p or "plots/gallery.html" in p or p.endswith("/plots/"):
                models_dict[idx]["plots"] = p
            continue

        # Skip redundant single-group HCR index_group_*.html when plots/analyze/index.html exists
        if re.fullmatch(r"index_group_\d+\.html", filename):
            analyze_index = p.rsplit("/HCR/", 1)[0] + "/index.html" if "/HCR/" in p else ""
            if (analyze_index and analyze_index in pages) or (
                filename == "index_group_1.html" and p.replace("/HCR/index_group_1.html", "/index.html") in pages
            ):
                continue

        # Skip per-model Classifier Benchmark Report when Phase C training_summary.html exists
        if lower_p.endswith("/plots/analyze/index.html"):
            sibling_summary = p[: -len("/plots/analyze/index.html")] + "/training_summary.html"
            if sibling_summary in pages:
                continue

        # Check for featured key dashboards from DASHBOARDS registry
        is_featured = False
        stage_prefix = "Stage" if is_bkg_roast else "Phase"
        for db in DASHBOARDS:
            match_glob = db.get("match") or db.get("pattern")
            if match_glob:
                matched = fnmatch.fnmatch(filename, match_glob) or fnmatch.fnmatch(p, match_glob)
                if not matched:
                    try:
                        matched = bool(re.search(match_glob, p, re.I))
                    except re.error:
                        matched = False
                if not matched:
                    continue
            path_contains = db.get("path_contains")
            if path_contains:
                if isinstance(path_contains, str):
                    path_contains = [path_contains]
                if not any(k.lower() in lower_p for k in path_contains):
                    continue
            path_excludes = db.get("path_excludes")
            if path_excludes:
                if isinstance(path_excludes, str):
                    path_excludes = [path_excludes]
                if any(k.lower() in lower_p for k in path_excludes):
                    continue
            if is_bkg_roast:
                tag = db.get("tag_bkg") or db.get("bkg_tag") or db.get("tag", "")
                title = db.get("title_bkg") or db.get("bkg_title") or db.get("title", "Dashboard")
                desc = db.get("desc_bkg") or db.get("bkg_desc") or db.get("desc", "")
            else:
                tag = db.get("tag_nom") or db.get("tag", "")
                title = db.get("title_nom") or db.get("title", "Dashboard")
                desc = db.get("desc_nom") or db.get("desc", "")
            tag = (tag or f"{stage_prefix} Dashboard").replace("{stage}", stage_prefix)
            featured_cards.append({
                "tag": tag,
                "title": title,
                "desc": desc,
                "url": p_esc,
            })
            is_featured = True
            break

        # Check for featured visual plot galleries (also kept in stage listings)
        if (filename in ("index.html", "gallery.html") or p.endswith("/plots/")) and not is_featured and p_esc not in seen_gallery_urls:
            parent_dir = parts[-2] if len(parts) > 1 else ""
            parent_lower = parent_dir.lower()
            is_phase_f = "phasef" in lower_p or "bkg_syst_f" in lower_p
            if "plots_ttbar_mc_vs_d3" in lower_p:
                gallery_cards.append({
                    "tag": ("Stage F.1" if is_bkg_roast else "Phase F.1") if is_phase_f else ("Stage C.4" if is_bkg_roast else "Phase C.4"),
                    "title": "ttbar MC vs d3 (4b) Gallery",
                    "desc": "ttbar MC validation vs 3b data with d3_to_t4 reweighting",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif "plots_ttbar3b_mc_vs_d3" in lower_p:
                gallery_cards.append({
                    "tag": ("Stage F.1" if is_bkg_roast else "Phase F.1") if is_phase_f else ("Stage C.4" if is_bkg_roast else "Phase C.4"),
                    "title": "ttbar MC vs d3 (3b) Gallery",
                    "desc": "ttbar MC validation vs 3b data with d3_to_t3 reweighting",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif "fvt_closure" in lower_p:
                gallery_cards.append({
                    "tag": "Stage C.4" if is_bkg_roast else "Phase C.4",
                    "title": "FvT Closure Gallery",
                    "desc": "Multijet FvT reweighting closure plots & data comparisons",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif "/jcm_" in lower_p or "/jcm/" in lower_p or parent_lower.startswith("jcm_") or parent_lower == "jcm" or parent_lower == "bkg_syst_b_1_computejcm":
                if "bkg_syst_a_1" in lower_p:
                    jcm_tag = "Stage A.1"
                elif "bkg_syst_b_1" in lower_p:
                    jcm_tag = "Stage B.1"
                elif "/m3/" in lower_p:
                    jcm_tag = "Stage M.3"
                elif "/v1/" in lower_p:
                    jcm_tag = "Stage V.1"
                else:
                    jcm_tag = "Stage B" if is_bkg_roast else "Phase B.1"
                if parent_lower == "bkg_syst_b_1_computejcm":
                    jcm_title = "Subsample JCM Fit Plots Gallery"
                    jcm_desc = "Per-subsample Jet Combinatoric Model fit distributions (nJets & nTagJets)"
                elif "mixeddata" in parent_lower or parent_lower.startswith("jcm_1_") or parent_lower.startswith("jcm_2_"):
                    jcm_title = f"JCM Fit Plots Gallery ({parent_dir})"
                    jcm_desc = "Jet Combinatoric Model fit distributions (nJets & nTagJets)"
                else:
                    jcm_title = "JCM Fit Plots Gallery"
                    jcm_desc = "Jet Combinatoric Model fit distributions (nJets & nTagJets)"
                gallery_cards.append({
                    "tag": jcm_tag,
                    "title": jcm_title,
                    "desc": jcm_desc,
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif "phaseb" in lower_p or "bkg_syst_b" in lower_p or "plots_wjcm" in lower_p or "plots_nojcm" in lower_p or "test_v0_closure" in lower_p:
                if "plots_nojcm" in lower_p:
                    val_title = "Pre-JCM Plots Gallery (noJCM)"
                elif "test_v" in lower_p and "closure" in lower_p:
                    val_title = "Subsample JCM Closure Gallery"
                else:
                    val_title = "JCM Validation Gallery (wJCM)"
                gallery_cards.append({
                    "tag": ("Stage B.1" if "b_1" in lower_p else "Stage B") if is_bkg_roast else "Phase B.1",
                    "title": val_title,
                    "desc": "Jet Combinatoric Model weights, transfer factors & closure plots",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif parent_lower == "plots" and not lower_p.endswith("analyze/index.html") and (
                "phasec" in lower_p or "/fvt" in lower_p or "_fvt/" in lower_p
            ):
                gallery_cards.append({
                    "tag": "Stage C" if is_bkg_roast else "Phase C",
                    "title": "FvT Training & Input Plots Gallery",
                    "desc": "Classifier ROC, loss divergence, and input feature distributions",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif parent_lower == "plots" and not lower_p.endswith("analyze/index.html") and (
                "phased" in lower_p or "/svb" in lower_p or "_svb" in lower_p or "/v3_svb" in lower_p
            ):
                model_name = parts[-3] if len(parts) > 2 else "SvB"
                gallery_cards.append({
                    "tag": "Stage V.3" if "/v3_" in lower_p else "Phase D",
                    "title": f"SvB Training & Input Plots Gallery ({model_name})",
                    "desc": "Classifier ROC, loss divergence, and input feature distributions",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif parent_lower == "plots" and not lower_p.endswith("analyze/index.html") and (
                "/v2_mvd" in lower_p or "/mvd" in lower_p
            ):
                gallery_cards.append({
                    "tag": "Stage V.2",
                    "title": "MvD Training & Input Plots Gallery",
                    "desc": "Classifier ROC, loss divergence, and input feature distributions",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif "bkg_syst_a" in lower_p or "process_subsamples/validation" in lower_p:
                gallery_cards.append({
                    "tag": "Stage A.3" if "a_3" in lower_p else "Stage A",
                    "title": "Subsample Validation Plots Gallery",
                    "desc": "Mixed-data subsamples vs 4b data and nominal background distributions",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)
            elif any(k in lower_p for k in ["phasef", "bkg_syst_f", "closure_v", "analysis", "plots_"]):
                g_title = f"Analysis & SvB Gallery ({parts[-2]})" if len(parts) > 1 and parts[-2] not in ("plots", "output") else "Analysis & SvB Gallery"
                gallery_cards.append({
                    "tag": "Stage F.1" if is_bkg_roast else "Phase F.1",
                    "title": g_title,
                    "desc": "Final analysis distributions, SvB discriminants, and control kinematics",
                    "url": p_esc,
                })
                seen_gallery_urls.add(p_esc)

        if is_featured or p_esc in seen_gallery_urls:
            continue

        # Skip redundant single-region or redundant primary classifier summaries if closure_summary.html exists
        if filename in ("closure_summary_SR.html", "closure_summary_SB.html",
                        "summary_SvB_MA_SR.html", "summary_SvB_MA_SB.html",
                        "summary_SvB_SR.html", "summary_SvB_SB.html"):
            continue
        if filename == "summary_SvB_MA.html" and any("closure_summary.html" in page for page in pages):
            continue
        # Skip sub-rebin detail summaries from top-level featured cards (master summary.html covers them)
        if filename == "summary.html" and "rebin" in lower_p:
            continue

        # Auto-discovery safety net: any unmapped *summary*.html or *dashboard*.html or *crosscheck*.html
        if filename.endswith(".html") and any(k in lower_p for k in ("summary", "dashboard", "crosscheck")) and "cutflow_crosscheck" not in filename.lower() and not filename.startswith("dask-report") and p_esc not in seen_gallery_urls:
            clean_title = filename.removesuffix(".html").replace("_", " ").title()
            parent_dir = parts[-2] if len(parts) > 1 else "output"
            tag_name = f"{stage_prefix} Summary"
            featured_cards.append({
                "tag": tag_name,
                "title": clean_title,
                "desc": f"Auto-discovered analysis summary / dashboard ({parent_dir})",
                "url": p_esc,
            })
            continue

        # Classify into STAGES
        matched_stage = False
        for s in STAGES:
            sid = s.get("id", "")
            pats = s.get("patterns", [])
            if any(pat in lower_p for pat in pats):
                title = _pretty_page_title(filename.removesuffix(".html"))
                if filename in ("index.html", "gallery.html"):
                    if lower_p.endswith("/plots/analyze/index.html") and len(parts) > 3:
                        title = f"{parts[-4]} Loss & ROC Report"
                    elif lower_p.endswith("/plots/index.html") and len(parts) > 2:
                        title = f"{parts[-3]} diagnostic plots gallery"
                    elif lower_p.endswith("/plots/gallery.html") and len(parts) > 2:
                        title = f"{parts[-3]} plots gallery"
                    else:
                        title = f"{parts[-2]} gallery" if len(parts) > 1 else "Plots"
                if sid in stage_items:
                    stage_items[sid].append((title, p_esc, p))
                else:
                    stage_items.setdefault(sid, []).append((title, p_esc, p))
                matched_stage = True
                break

        if matched_stage:
            continue

        # Default categorization
        if p.endswith("index.html") or p.endswith("/plots/"):
            wf = parts[2] if len(parts) > 3 else parts[-2] if len(parts) > 1 else "root"
            sub = parts[-2] if len(parts) > 2 and parts[-2] != wf else ""
            title = f"{wf} ({sub}) gallery" if sub else f"{wf} gallery"
            galleries.append((title, p_esc, p))
        elif "cutflow" in lower_p:
            name = filename.removesuffix(".html")
            cutflows.append((name, p_esc, p))
        else:
            name = filename.removesuffix(".html")
            others.append((name, p_esc, p))

    def make_page_items(items):
        if not items:
            return '<div class="empty-state">None found</div>'
        html_items = []
        for title, p_esc, p_raw in items:
            html_items.append(f"""
            <div class="page-item" data-search="{html.escape(p_raw.lower())}">
                <a href="{p_esc}" class="page-link">
                    <span class="page-title">{html.escape(title)}</span>
                    <span class="page-icon">↗</span>
                </a>
                <span class="page-path">{p_esc}</span>
            </div>""")
        return "\n".join(html_items)

    featured_html = ""
    if featured_cards:
        cards_html = []
        for fc in featured_cards:
            action_label = "Open Gallery ↗" if fc["url"].endswith(("index.html", "gallery.html")) else "Open Dashboard ↗"
            cards_html.append(f"""
            <a href="{fc['url']}" class="featured-box">
                <div>
                    <div class="featured-tag">{html.escape(fc['tag'])}</div>
                    <div class="featured-title">{html.escape(fc['title'])}</div>
                    <div class="featured-desc">{html.escape(fc['desc'])}</div>
                </div>
                <div class="featured-action">{action_label}</div>
            </a>""")
        featured_html = f"""
        <div class="card">
            <div class="card-header">
                <h2>🌟 Primary Analysis Results & Master Dashboards</h2>
                <span class="chip chip-neutral">Key Syntheses</span>
            </div>
            <div class="card-body">
                <div class="grid-featured">
                    {"".join(cards_html)}
                </div>
            </div>
        </div>"""

    galleries_card_html = ""
    if gallery_cards:
        g_cards_html = []
        for gc in gallery_cards:
            g_cards_html.append(f"""
            <a href="{gc['url']}" class="featured-box">
                <div>
                    <div class="featured-tag">{html.escape(gc['tag'])}</div>
                    <div class="featured-title">{html.escape(gc['title'])}</div>
                    <div class="featured-desc">{html.escape(gc['desc'])}</div>
                </div>
                <div class="featured-action">Open Gallery ↗</div>
            </a>""")
        galleries_card_html = f"""
        <div class="card" style="margin-top: 1rem;">
            <div class="card-header">
                <h2>🖼️ Key Visual Plot Galleries</h2>
                <span class="chip chip-accent">{len(gallery_cards)} Galleries</span>
            </div>
            <div class="card-body">
                <div class="grid-featured">
                    {"".join(g_cards_html)}
                </div>
            </div>
        </div>"""

    models_html = ""
    if models_dict:
        has_hcr = any("hcr" in m for m in models_dict.values())
        show_plots_col = _fvt_has_extra_plots(r) or any(
            "plots" in m and "analyze" not in m for m in models_dict.values()
        )
        m_rows = []
        for idx in sorted(models_dict.keys()):
            m = models_dict[idx]
            y_link = f'<a href="{html.escape(m["yields"])}" class="pill-link">Yields ↗</a>' if "yields" in m else '<span class="pill-disabled">—</span>'
            p_cell = ""
            if show_plots_col:
                p_link = f'<a href="{html.escape(m["plots"])}" class="pill-link">Plots ↗</a>' if "plots" in m else '<span class="pill-disabled">—</span>'
                p_cell = f"\n                <td>{p_link}</td>"
            a_link = f'<a href="{html.escape(m["analyze"])}" class="pill-link">Loss & ROC ↗</a>' if "analyze" in m else '<span class="pill-disabled">—</span>'
            h_cell = ""
            if has_hcr:
                h_link = f'<a href="{html.escape(m["hcr"])}" class="pill-link">HCR Group ↗</a>' if "hcr" in m else '<span class="pill-disabled">—</span>'
                h_cell = f"\n                <td>{h_link}</td>"
            m_rows.append(f"""
            <tr>
                <td><strong><code>mix_{idx}</code></strong></td>
                <td>{y_link}</td>{p_cell}
                <td>{a_link}</td>{h_cell}
            </tr>""")
        plots_th = "\n                            <th>Training Plots</th>" if show_plots_col else ""
        hcr_th = "\n                            <th>Group Breakdown</th>" if has_hcr else ""
        models_html = f"""
        <details class="card" open style="margin-top: 1rem;">
            <summary class="card-header" style="cursor: pointer; user-select: none;">
                <h2>🤖 Stage C — FvT Subsample Models ({len(models_dict)} Models)</h2>
                <span class="chip chip-neutral">{len(models_dict)} Models Matrix</span>
            </summary>
            <div class="card-body" style="padding: 0; overflow-x: auto;">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Subsample</th>
                            <th>Yields Report</th>{plots_th}
                            <th>Loss & ROC Analysis</th>{hcr_th}
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(m_rows)}
                    </tbody>
                </table>
            </div>
        </details>"""

    stages_html_blocks = []
    for s in STAGES:
        sid = s.get("id", "")
        items = stage_items.get(sid, [])
        if not items:
            continue
        title = html.escape(s.get("title", sid))
        badge_chip = "chip-accent" if "stage_f" in sid else "chip-neutral"
        stages_html_blocks.append(f"""
        <details class="card" open style="margin-top: 1rem;">
            <summary class="card-header" style="cursor: pointer; user-select: none;">
                <h2>{title}</h2>
                <span class="chip {badge_chip}">{len(items)} items</span>
            </summary>
            <div class="card-body">
                <div class="page-list">
                    {make_page_items(items)}
                </div>
            </div>
        </details>""")
    stages_html = "\n".join(stages_html_blocks)

    dag_blocks = []
    for s in r.get("steps", []):
        sname = html.escape(str(s.get("name", "")))
        svg_rel = f"logs/{s.get('name')}_rulegraph.svg"
        sum_rel = f"logs/{s.get('name')}_summary.txt"
        has_svg = (pages is None) or (svg_rel in pages)
        has_sum = (pages is None) or (sum_rel in pages)
        if has_svg or has_sum:
            dag_blocks.append(f"""
            <div style="margin-bottom: 8px; padding: 10px 14px; border: 1px solid var(--line); border-radius: 6px; background: #fafbfc; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
                <span>Step <strong>{sname}</strong> (<code>{html.escape(str(s.get('snakefile', '')))}</code>)</span>
                <span style="display: flex; gap: 8px;">
                    {f'<a href="{svg_rel}" class="pill-link" target="_blank">📊 Open Full SVG</a>' if has_svg else ''}
                    {f'<a href="{sum_rel}" class="pill-link" target="_blank">📋 Open Execution Summary</a>' if has_sum else ''}
                </span>
            </div>""")

    dags_html = ""
    if dag_blocks:
        dags_html = f"""
        <details class="card" style="margin-top: 1rem;">
            <summary class="card-header" style="cursor: pointer; user-select: none;">
                <h2>📐 Snakemake Rule Execution Graphs & DAGs</h2>
                <span class="chip chip-accent">{len(dag_blocks)} Step DAG(s)</span>
            </summary>
            <div class="card-body">
                {"".join(dag_blocks)}
            </div>
        </details>"""

    # Results of the roasts this one took its inputs from: they are published in their own folders,
    # so link them here (absolute URLs) rather than leaving the reader to find them.
    upstream_html = ""
    ups = upstream_published(r)
    if ups:
        up_blocks = []
        for up in ups:
            uid = html.escape(up["id"])
            base = html.escape(up["url"])
            if up["refs"]:
                taken = "Inputs taken: " + " ".join(f"<code>{html.escape(k)}</code>" for k in up["refs"])
            elif up["via"]:
                taken = f"Indirect: upstream of <code>{html.escape(up['via'])}</code>"
            else:
                taken = ""
            if not base:
                up_blocks.append(f"""
                <div class="upstream-block">
                    <div class="upstream-head"><strong><code>{uid}</code></strong>
                        <span class="badge badge-warning">not published</span></div>
                    <div class="muted">{taken}</div>
                </div>""")
                continue
            up_labels = _upstream_page_labels(up["pages"], roast_id=up["id"])
            items = "".join(f"""
                        <div class="page-item" data-search="{html.escape((up['id'] + ' ' + p).lower())}">
                            <a href="{base}{html.escape(p)}" class="page-link" target="_blank">
                                <span class="page-title">{html.escape(lbl)}</span>
                                <span class="page-icon">↗</span>
                            </a>
                            <span class="page-path">{html.escape(p)}</span>
                        </div>""" for p, lbl in zip(up["pages"], up_labels)) or '<div class="empty-state">No pages recorded</div>'
            up_blocks.append(f"""
                <details class="upstream-block">
                    <summary class="upstream-head">
                        <span><strong><code>{uid}</code></strong> <span class="muted">{len(up['pages'])} pages</span></span>
                        <a href="{base}" class="pill-link" target="_blank">Open roast page ↗</a>
                    </summary>
                    <div class="muted" style="margin: 6px 0 10px;">{taken}</div>
                    <div class="page-list">{items}
                    </div>
                </details>""")
        upstream_html = f"""
        <div class="card" style="margin-top: 1rem;">
            <div class="card-header">
                <h2>🔗 Upstream Roasts — Inputs & Their Results</h2>
                <span class="chip chip-accent">{len(ups)} roast{"s" if len(ups) != 1 else ""}</span>
            </div>
            <div class="card-body">
                {"".join(up_blocks)}
            </div>
        </div>"""

    uncategorized_html = ""
    total_uncat = len(galleries) + len(cutflows) + len(others)
    if total_uncat:
        sub_blocks = []
        if galleries:
            sub_blocks.append(f"""
                <div class="section-title">📊 Plot Galleries</div>
                <div class="page-list" id="galleriesList">
                    {make_page_items(galleries)}
                </div>""")
        if cutflows:
            sub_blocks.append(f"""
                <div class="section-title">📈 Cutflow & Closure Tables</div>
                <div class="page-list" id="cutflowsList">
                    {make_page_items(cutflows)}
                </div>""")
        if others:
            sub_blocks.append(f"""
                <div class="section-title">📑 Other Pages & Reports</div>
                <div class="page-list" id="othersList">
                    {make_page_items(others)}
                </div>""")
        uncategorized_html = f"""
        <div class="card" style="margin-top: 1rem;">
            <div class="card-header">
                <h2>Interactive Results & Galleries</h2>
                <span class="muted">{total_uncat} pages available</span>
            </div>
            <div class="card-body">
                <input type="text" id="pageSearch" class="search-box" placeholder="Filter pages by name, workflow, or dataset (e.g. cutflow, signal, 4b)...">
                {"".join(sub_blocks)}
            </div>
        </div>"""

    history_items = []
    for h in reversed(history):
        if isinstance(h, dict):
            hts = html.escape(str(h.get("ts", "")))
            hevt = html.escape(str(h.get("event", "")))
            extra = html.escape(" ".join(f"{k}={v}" for k, v in h.items() if k not in ("ts", "event")))
            history_items.append(f"<li><span class='muted'>{hts}</span> <strong>{hevt}</strong> {extra}</li>")
    history_html = "\n".join(history_items) if history_items else "<li>No recorded history</li>"

    notes_html = ""
    if r.get("notes"):
        notes_esc = html.escape(str(r["notes"]))
        notes_html = f"""
        <div class="card" style="margin-top: 1rem;">
            <div class="card-header">
                <h2>Notes</h2>
            </div>
            <div class="card-body">
                <pre class="notes-block">{notes_esc}</pre>
            </div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Roast {rid} — Summary</title>
    <style>
        :root {{
            --bg: #f8fafc;
            --fg: #0f172a;
            --muted: #64748b;
            --card: #ffffff;
            --line: #e2e8f0;
            --accent: #2563eb;
            --accent-hover: #1d4ed8;
            --accent-soft: #eff6ff;
            --pass-bg: #dcfce7;
            --pass-fg: #15803d;
            --pass-border: #bbf7d0;
            --danger-bg: #fee2e2;
            --danger-fg: #b91c1c;
            --danger-border: #fecaca;
            --warn-bg: #fef3c7;
            --warn-fg: #b45309;
            --warn-border: #fde68a;
            --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: var(--bg);
            color: var(--fg);
            font-family: var(--sans);
            font-size: 14px;
            line-height: 1.5;
            padding: 24px 32px 64px;
        }}
        .container {{ max-width: 1300px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
        header {{
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 18px 24px;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 12px;
        }}
        .header-main h1 {{
            font-size: 1.4rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 10px;
            font-family: var(--mono);
        }}
        .header-sub {{ color: var(--muted); margin-top: 4px; font-size: 13px; display: flex; flex-wrap: wrap; gap: 6px 12px; }}
        .header-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
        .btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: 500;
            text-decoration: none;
            color: var(--fg);
            background: var(--card);
            border: 1px solid var(--line);
            transition: all 0.15s ease;
        }}
        .btn:hover {{
            background: var(--accent-soft);
            border-color: var(--accent);
            color: var(--accent);
        }}
        .card {{
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
        }}
        .card-header {{
            padding: 12px 18px;
            border-bottom: 1px solid var(--line);
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #fafbfc;
        }}
        .card-header h2 {{ font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }}
        .card-body {{ padding: 18px; }}
        .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
        .grid-featured {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
        .featured-box {{
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 16px;
            background: #ffffff;
            text-decoration: none;
            color: inherit;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: all 0.15s ease;
        }}
        .featured-box:hover {{
            border-color: var(--accent);
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
            transform: translateY(-2px);
        }}
        .featured-tag {{ font-size: 11px; font-weight: 600; text-transform: uppercase; color: var(--accent); margin-bottom: 4px; }}
        .featured-title {{ font-size: 14.5px; font-weight: 600; color: var(--fg); margin-bottom: 6px; }}
        .featured-desc {{ font-size: 12.5px; color: var(--muted); margin-bottom: 12px; flex-grow: 1; }}
        .featured-action {{ font-size: 12px; font-weight: 600; color: var(--accent); display: flex; align-items: center; gap: 4px; }}
        .chip {{ display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 4px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }}
        .chip-pass {{ background: var(--pass-bg); color: var(--pass-fg); border: 1px solid var(--pass-border); }}
        .chip-neutral {{ background: #f1f5f9; color: var(--muted); border: 1px solid var(--line); }}
        .chip-accent {{ background: var(--accent-soft); color: var(--accent); border: 1px solid #bfdbfe; }}
        .pill-link {{ display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 500; text-decoration: none; color: var(--accent); background: var(--accent-soft); border: 1px solid #bfdbfe; }}
        .pill-link:hover {{ background: var(--accent); color: #fff; }}
        .pill-disabled {{ color: #cbd5e1; font-size: 12px; }}
        .meta-table {{ width: 100%; border-collapse: collapse; }}
        .meta-table td {{ padding: 6px 8px; vertical-align: top; }}
        .meta-label {{ color: var(--muted); width: 120px; font-weight: 500; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .badge-success {{ background: var(--pass-bg); color: var(--pass-fg); border: 1px solid var(--pass-border); }}
        .badge-danger {{ background: var(--danger-bg); color: var(--danger-fg); border: 1px solid var(--danger-border); }}
        .badge-warning {{ background: var(--warn-bg); color: var(--warn-fg); border: 1px solid var(--warn-border); }}
        .badge-host {{ background: #f1f5f9; color: var(--fg); border: 1px solid var(--line); font-family: var(--mono); text-transform: none; }}
        .badge-analysis {{ background: var(--accent-soft); color: var(--accent); border: 1px solid #bfdbfe; text-transform: none; font-family: var(--mono); }}
        .badge-secondary {{ background: #f1f5f9; color: var(--muted); border: 1px solid var(--line); text-transform: none; }}
        code {{ font-family: var(--mono); font-size: 0.88em; background: #f1f5f9; padding: 2px 6px; border-radius: 4px; }}
        a.code-link {{ font-family: var(--mono); color: var(--accent); text-decoration: none; font-weight: 600; }}
        a.code-link:hover {{ text-decoration: underline; }}
        a.file-link {{ color: var(--accent); text-decoration: none; }}
        a.file-link:hover {{ text-decoration: underline; }}
        table.data-table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }}
        table.data-table th, table.data-table td {{ padding: 8px 12px; border-bottom: 1px solid var(--line); }}
        table.data-table th {{ background: #f8fafc; color: var(--muted); font-size: 11.5px; text-transform: uppercase; font-weight: 600; letter-spacing: 0.03em; }}
        table.data-table tr:hover td {{ background: #f8fafc; }}
        .search-box {{
            width: 100%;
            padding: 8px 12px;
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 6px;
            color: var(--fg);
            font-size: 13px;
            outline: none;
            margin-bottom: 14px;
        }}
        .search-box:focus {{ border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }}
        .section-title {{ font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; margin: 16px 0 8px 0; letter-spacing: 0.04em; }}
        .page-list {{ display: flex; flex-direction: column; gap: 6px; }}
        .page-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 12px;
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 6px;
            transition: all 0.15s ease;
        }}
        .page-item:hover {{ background: var(--accent-soft); border-color: #bfdbfe; }}
        .page-link {{ color: var(--accent); text-decoration: none; font-weight: 500; display: flex; align-items: center; gap: 6px; }}
        .page-icon {{ font-size: 12px; opacity: 0.8; }}
        .page-path {{ font-family: var(--mono); font-size: 12px; color: var(--muted); }}
        .empty-state {{ color: var(--muted); font-style: italic; padding: 6px 0; font-size: 13px; }}
        .upstream-block {{ border: 1px solid var(--line); border-radius: 6px; padding: 10px 14px; margin-bottom: 8px; background: #fafbfc; }}
        .upstream-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
        .muted {{ color: var(--muted); }}
        .notes-block {{ white-space: pre-wrap; font-family: inherit; font-size: 13px; }}
        details summary {{ cursor: pointer; color: var(--fg); font-weight: 600; user-select: none; }}
        .history-list {{ list-style: none; padding-left: 8px; margin-top: 8px; display: flex; flex-direction: column; gap: 6px; font-size: 13px; }}
        footer {{ text-align: center; color: var(--muted); font-size: 12px; padding: 24px 0 12px; border-top: 1px solid var(--line); }}
        {syn_css}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="header-main">
                <span class="badge badge-analysis">{analysis}</span>
                <h1>{rid}</h1>
                {status_badge}
                <div class="header-sub">
                    <span><strong>{label}</strong></span> &bull;
                    <span>Roasted by {owner} on {created}</span>
                    {f" &bull; <span>Published {pub_ts}</span>" if pub_ts else ""}
                </div>
            </div>
            <div class="header-actions">
                <a href="output/" class="btn">📁 Browse output/</a>
                <a href="roasts/{rid}/roast.json" class="btn">⚙️ roast.json</a>
                <a href="roasts/{rid}/config.yml" class="btn">📝 config.yml</a>
            </div>
        </header>

        <div class="grid-2">
            <div class="card">
                <div class="card-header">
                    <h2>Configuration & Provenance</h2>
                </div>
                <div class="card-body">
                    <table class="meta-table">
                        <tr>
                            <td class="meta-label">barista</td>
                            <td>{b_link}</td>
                        </tr>
                        <tr>
                            <td class="meta-label">coffea4bees</td>
                            <td>{c_link}</td>
                        </tr>
                        <tr>
                            <td class="meta-label">config</td>
                            <td><code>{cfg_src}</code> <span class="muted">(sha256 {cfg_sha})</span></td>
                        </tr>
                        <tr>
                            <td class="meta-label">validation</td>
                            <td>{val_badge}</td>
                        </tr>
                        <tr>
                            <td class="meta-label">hosts</td>
                            <td>{hosts_html}</td>
                        </tr>
                    </table>
                </div>
            </div>

            <div class="card">
                <div class="card-header">
                    <h2>Pipeline Steps</h2>
                </div>
                <div class="card-body" style="padding: 0;">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Step</th>
                                <th>Host</th>
                                <th>Snakefile</th>
                                <th>State</th>
                                <th>Log & Artifacts</th>
                            </tr>
                        </thead>
                        <tbody>
                            {steps_table_html}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        {syn_card_html}

        {featured_html}

        {galleries_card_html}

        {models_html}

        {stages_html}

        {upstream_html}

        {uncategorized_html}

        {notes_html}

        {dags_html}

        <details class="card" style="margin-top: 1rem;">
            <summary class="card-header">
                <h2>Execution History & Timeline ({len(history)} events)</h2>
            </summary>
            <div class="card-body">
                <ul class="history-list">
                    {history_html}
                </ul>
            </div>
        </details>

        <footer>
            Roast published with barista &bull; CERNBox Web Distribution
        </footer>
    </div>

    <script>
        const searchInput = document.getElementById('pageSearch');
        if (searchInput) {{
            searchInput.addEventListener('input', function() {{
                const q = this.value.toLowerCase().trim();
                document.querySelectorAll('.page-item').forEach(item => {{
                    const s = item.getAttribute('data-search') || '';
                    item.style.display = s.includes(q) ? '' : 'none';
                }});
            }});
        }}
        {syn_js}
    </script>
</body>
</html>
"""


def roast_category(r: dict) -> str:
    """Which production family a roast belongs to, for the catalogue's sub-pages.

    Taken from explicit category (in roast.json, CLI override, or config.yml),
    falling back to everything before the run period in the label.
    """
    explicit = (r.get("category") or "").strip()
    if explicit:
        return explicit
    rid = r.get("id")
    if rid:
        cfg_file = roast_dir(rid) / (r.get("config", {}).get("captured") or "config.yml")
        if cfg_file.exists():
            try:
                m = re.search(r"^category:\s*['\"]?([A-Za-z0-9_.-]+)['\"]?", cfg_file.read_text(), re.M)
                if m:
                    return m.group(1).strip()
            except Exception:
                pass
    label = r.get("label") or r["id"]
    head = re.split(r"_run[23]\b", label)[0] or label
    return head.split("_")[0] or "other"          # display case kept; the file name is slugged


def _table(rs: list[dict]) -> list[str]:
    lines = ["| roast | date | owner | barista | coffea4bees | config | steps | results |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rs:
        b, c = r["barista"], r["coffea4bees"]
        url = r.get("publish", {}).get("url", "")
        steps = " ".join(s["name"] for s in r["steps"])
        res = f"[browse]({url})" if url else "\u2014"
        lines.append(
            f"| [{r['id']}]({r['id']}.md) | {r['created'][:10]} | {r.get('owner','')} "
            f"| [`{b['sha'][:7]}`]({b['web']}/-/commit/{b['sha']}) | [`{c['sha'][:7]}`]({c['web']}/-/commit/{c['sha']}) "
            f"| `{Path(r['config']['source']).name}` | {steps} | {res} |")
    return lines


BLURB = ("Production roasts of the barista workflows, one row per reproducible run. "
         "Each roast pins a barista and a coffea4bees commit plus the exact workflow config; "
         "results live in the owner's CERNBox area.")


def write_index() -> None:
    """The catalogue: a landing page per family, and one page per family.

    Everything here is derived from roasts/*/roast.json and regenerated by the docs build,
    so none of it is committed -- which is what stops two people publishing roasts from
    conflicting on the same table.
    """
    DOCS_PROD.mkdir(parents=True, exist_ok=True)
    rs = sorted(all_roasts(), key=lambda r: r["created"], reverse=True)
    families = {}
    for r in rs:
        families.setdefault(roast_category(r), []).append(r)

    lines = ["# Cupping notes", "", BLURB, "",
             "Generated from the roast manifests by `src/tools/roast.py`; do not edit by hand.", "",
             "| family | roasts | most recent |", "|---|---|---|"]
    for fam, members in sorted(families.items()):
        newest = members[0]
        lines.append(f"| [{fam}]({fam.lower()}.md) | {len(members)} | [{newest['id']}]({newest['id']}.md) "
                     f"({newest['created'][:10]}) |")
    (DOCS_PROD / "index.md").write_text("\n".join(lines) + "\n")

    for fam, members in families.items():
        page = [f"# {fam}", "", f"{len(members)} roast{'s' if len(members) != 1 else ''}. "
                f"[All families](index.md).", ""] + _table(members)
        (DOCS_PROD / f"{fam.lower()}.md").write_text("\n".join(page) + "\n")

    # a family page whose roasts have all been removed would otherwise linger
    for stale in DOCS_PROD.glob("*.md"):
        if stale.stem in HANDWRITTEN_PAGES or stale.stem in {f.lower() for f in families}:
            continue
        if not any(stale.stem == r["id"] for r in rs):
            stale.unlink()


def cmd_index(args) -> None:
    # No load_config(): the pages are a pure function of roasts/*/roast.json, and the docs
    # jobs regenerate them in a clone that has no ~/.config/roast/config.json.
    for r in all_roasts():
        write_docs(r)
    write_index()
    info(f"regenerated {DOCS_PROD}")


def cmd_ls(args) -> None:
    rs = sorted(all_roasts(), key=lambda r: r["created"], reverse=True)
    if not rs:
        print("no roasts yet")
        return
    print(f"{'id':48s} {'created':10s} {'hosts':14s} {'steps':16s} published")
    for r in rs:
        hosts = ",".join(r.get("hosts", {}))
        steps = " ".join(s["name"] + ("*" if s.get("runs") else "") for s in r["steps"])
        pub = "yes" if r.get("publish", {}).get("url") else "-"
        print(f"{r['id']:48s} {r['created'][:10]:10s} {hosts:14s} {steps:16s} {pub}")
    print("(* = submitted at least once)")


def cmd_show(args) -> None:
    print(json.dumps(load_roast(args.id), indent=2))


def cmd_validate(args) -> None:
    try:
        from tools.validate_config import validate_config_file, validate_all_configs, format_report
    except ImportError:
        try:
            from validate_config import validate_config_file, validate_all_configs, format_report
        except ImportError:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "validate_config", Path(__file__).resolve().parent / "validate_config.py"
            )
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                validate_config_file = mod.validate_config_file
                validate_all_configs = mod.validate_all_configs
                format_report = mod.format_report
            else:
                die("Failed to import validate_config module.")

    if args.all:
        target_dir = Path(args.config) if args.config else None
        code = validate_all_configs(
            target_dir=target_dir,
            strict=args.strict,
            color=not args.no_color,
            quiet=args.quiet,
        )
        sys.exit(code)
    else:
        if not args.config:
            die("Either a config file path or --all must be specified.")
        cfg_path = Path(args.config)
        res = validate_config_file(cfg_path)
        print(format_report(res, color=not args.no_color))
        sys.exit(0 if res.is_valid(strict=args.strict) else 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    # ssh refuses to multiplex into a directory that is not there, and silently falls back to a
    # fresh handshake every call -- which is the slow path this is here to avoid
    SSH_CONTROL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    p = argparse.ArgumentParser(prog=TOOL, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="write ~/.config/roast/config.json")
    s.add_argument("--cmslpc-user", help="LPC username: sets the ssh target and the EOS archive path")
    s.add_argument("--cmslpc-node", help="pin every roast to one LPC node; by default the "
                   "cmslpc-el9 gateway assigns one per roast and the roast remembers it")
    s.add_argument("--falcon-user"); s.add_argument("--bridges2-user"); s.add_argument("--delta-user")
    s.add_argument("--delta-project", help="NCSA Delta ACCESS project (default bjsv): sets the /projects/<project> "
                   "paths and DELTA_PROJECT for run_container (accounts <project>-delta-gpu/-cpu)")
    s.add_argument("--lxplus-user", help="CERN username for lxplus: sets the ssh target, the roast area "
                   "(/afs/cern.ch/work/<x>/<user>/{analysis}/prod) and the reference tree")
    s.add_argument("--lxplus-node", help="pin every roast to one lxplus node (e.g. lxplus954); by default "
                   "the lxplus.cern.ch alias assigns one per roast and the roast remembers it")
    s.add_argument("--lxplus-work", help="base directory of the roast area on lxplus "
                   "(default /afs/cern.ch/work/<x>/<user>); must be visible from every lxplus node")
    s.add_argument("--lxplus-reference", help="existing barista clone on lxplus that checkouts are cloned from "
                   "(default: the tree roast is run from, if it is on AFS or EOS)")
    s.add_argument("--lxplus-site", help="directory of the interim dask_lxplus install made by `run_container "
                   "lxplus-setup` (default <reference>/.lxplus_site); exported as BARISTA_LXPLUS_SITE")
    s.add_argument("--eos-url", help="xrootd server of the archive / {eos_prod} area "
                   "(default root://cmseos.fnal.gov; root://eoscms.cern.ch with --lxplus-user alone)")
    s.add_argument("--eos-path", help="path of the archive / {eos_prod} area on that server, may contain {analysis}")
    s.add_argument("--cern-user", help="CERN username: sets the CERNBox web area")
    s.add_argument("--owner", help="name shown in the cupping notes")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("new", help="create a roast manifest from the current HEADs and a config file")
    s.add_argument("--config", required=True, help="workflow --configfile YAML to capture")
    s.add_argument("--workflow", help="named workflow sequence (e.g. nominal, bkg_syst, full) defined in workflow YAML")
    s.add_argument("--workflow-file", help="YAML file defining phases and workflows (default: coffea4bees/workflows/workflows.yml)")
    s.add_argument("--phases", help="comma list of phases to run (host chosen per phase)")
    s.add_argument("--step", action="append", help="host:snakefile[:targets] for non-phase workflows (repeatable)")
    s.add_argument("--barista", help="barista sha (default: HEAD)")
    s.add_argument("--coffea4bees", help="coffea4bees sha (default: HEAD)")
    s.add_argument("--label", help="short label (default: config file stem)")
    s.add_argument("--id", help="override the generated roast id")
    s.add_argument("--notes", help="free text for the cupping notes")
    s.add_argument("--category", help="catalogue family (default: the label up to _run2/_run3)")
    s.add_argument("--bridges2", action="store_true", help="run GPU phases (C, D, BKG_C) on PSC Bridges-2 instead of Falcon")
    s.add_argument("--delta", action="store_true", help="run GPU phases (C, D, BKG_C) on NCSA Delta instead of Falcon")
    s.add_argument("--nautilus", action="store_true", help="run GPU phases (C, D, BKG_C) on NRP Nautilus instead of Falcon")
    s.add_argument("--gcp", action="store_true", help="run GPU phases (C, D, BKG_C) on Google Cloud GKE instead of Falcon")
    s.add_argument("--train-on", choices=TRAIN_HOSTS, help="run only the classifier trainings there (CMU ORCHARD H100s, "
                                                          "or NCSA Delta A100s through the pull agent); "
                                                          "the rest of each step stays on its host (falcon/cmslpc)")
    s.add_argument("--eval-on", choices=TRAIN_HOSTS, help="run the classifier evaluations (friend trees) there too")
    s.add_argument("--cmslpc", action="store_true", help="run GPU phases (C, D, BKG_C) on cmslpc instead of Falcon, with their "
                                                        "trainings and evaluations on ORCHARD (implies --train-on and "
                                                        "--eval-on orchard; give --train-on/--eval-on delta for Delta)")
    s.add_argument("--lxplus", action="store_true", help="run every phase on CERN lxplus instead of cmslpc and Falcon: "
                                                        "processors on HTCondor (dask_lxplus), classifier rules as HTCondor jobs (trainings on GPUs)")
    s.add_argument("--all-on", choices=["nautilus", "gcp", "lxplus", "falcon", "bridges2", "cmslpc"],
                   help="route both CPU and GPU phases onto a single host (e.g. --all-on nautilus)")
    s.add_argument("--analysis", help="analysis channel for CERNBox web prod (e.g. HH4b, ttHbb, HH4b_lowpt; default: auto-detected, fallback HH4b)")
    s.add_argument("--no-validate", action="store_true", help="skip automatic preflight configuration validation")
    s.add_argument("--strict", action="store_true", help="treat configuration validation warnings as fatal errors")
    s.set_defaults(func=cmd_new)

    s = sub.add_parser("checkout", help="create isolated checkouts at the pinned shas on each host")
    s.add_argument("id"); s.add_argument("--host")
    s.add_argument("--no-port-check", action="store_true", help="lxplus: skip the check that HTCondor workers can reach "
                                                               "a dask scheduler on the node the roast lands on")
    s.add_argument("--render-only", action="store_true", help="nautilus/gcp: record hosts.<host> in roast.json and print "
                                                              "the checkout path and storage-helper commands without running local kubectl")
    s.set_defaults(func=cmd_checkout)

    for name, fn, hlp in (("submit", cmd_submit, "launch one step in a tmux window on its host"),
                          ("resume", cmd_resume, "relaunch a step with --unlock and --rerun-incomplete")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("id"); s.add_argument("--step", required=True)
        s.add_argument("--host", help="override target host for this run (used with --subsamples to shard BKG_C across falcon/nautilus/gcp)")
        s.add_argument("--subsamples", help="subsample slice to run (e.g. '0-7', '8-15', '0,2,4'); sets subsample_indices and pilot_gate=false")
        s.add_argument("--cores", type=int); s.add_argument("--extra", help="extra snakemake args, quoted (e.g. --extra=\"--resources gres=mps:25\")")
        s.add_argument("--targets", help="snakemake targets (rules or files) for this run, quoted if several, e.g. "
                                         "--targets all_M1; placed before the options (a target in --extra would "
                                         "be swallowed by --config). resume reuses the last real run's targets")
        s.add_argument("-n", "--dry-run", action="store_true", help="snakemake -n: show the plan, run nothing")
        s.add_argument("-t", "--test", action="store_true", help="--config test=true: the workflow's small local test slice")
        s.add_argument("--render-only", action="store_true", help="nautilus/gcp: render roasts/<id>/job_<STEP>.yaml and update "
                                                                  "roast.json without running local kubectl (for applying via kubernetes MCP)")
        s.add_argument("--train-on", choices=(*TRAIN_HOSTS, "host"), help="change where this roast's classifier trainings "
                                                                        "run (saved): orchard, delta, or host = the step's own host")
        s.add_argument("--eval-on", choices=(*TRAIN_HOSTS, "host"), help="same for the classifier evaluations")
        s.set_defaults(func=fn)

    s = sub.add_parser("proxy", help="voms-proxy-init on a host (interactive) and copy the proxy to the "
                                     "other hosts, or --check the time left everywhere")
    s.add_argument("--host", help="where the proxy is created (default: cmslpc, or lxplus when that is the "
                                  "host set up in the config)")
    s.add_argument("--valid", default="168:00", help="hours:minutes (default 168:00)")
    s.add_argument("--check", action="store_true", help="show the time left on every host, change nothing")
    s.add_argument("--push", action="store_true", help="do not create a proxy: copy the existing one to the other hosts")
    s.add_argument("--no-push", action="store_true", help="create the proxy on --host only")
    s.add_argument("--to", metavar="HOST[,HOST]", help="copy to these hosts only (default: every other host in the config)")
    s.set_defaults(func=cmd_proxy)

    s = sub.add_parser("log", help="show, follow or summarise a step's log (no tmux needed)")
    s.add_argument("id"); s.add_argument("--step", required=True)
    s.add_argument("-n", "--lines", type=int, default=50, help="how many lines (default 50)")
    s.add_argument("-f", "--follow", action="store_true", help="tail -F the live log")
    s.add_argument("--stats", action="store_true",
                   help="the last 'Job stats:' block — the job counts and snakemake's reasons, "
                        "which for a dry run is the only place the count appears")
    s.add_argument("--errors", action="store_true", help="only failure lines from the last run")
    s.set_defaults(func=cmd_log)

    s = sub.add_parser("attach", help="open the host's roast tmux session, on the step's window")
    s.add_argument("id", nargs="?"); s.add_argument("--step"); s.add_argument("--host")
    s.set_defaults(func=cmd_attach)

    s = sub.add_parser("status", help="per-step state on each host")
    s.add_argument("id", nargs="?")
    s.add_argument("--all", action="store_true", help="also list finished jobs that belong to no step")
    s.add_argument("-d", "--detail", action="store_true", help="per-step lines and batch jobs (the default when you name a roast)")
    s.add_argument("-s", "--summary", action="store_true", help="one line per roast, even for a single one")
    s.add_argument("--active", action="store_true", help="hide cleaned roasts (whose checkouts are gone)")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("monitor", help="serve an auto-refreshing HTML dashboard of roast progress on localhost")
    s.add_argument("ids", nargs="*", help="roasts to watch (default: every roast with a live checkout)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--interval", type=int, default=60, help="seconds between polls of each host")
    s.add_argument("--workers", type=int, default=4, help="roasts polled in parallel")
    s.add_argument("--no-open", action="store_true", help="do not open a browser")
    s.set_defaults(func=cmd_monitor)

    s = sub.add_parser("publish", help="copy results to CERNBox and write cupping notes")
    s.add_argument("id"); s.add_argument("--host"); s.add_argument("--docs-only", action="store_true")
    s.add_argument("--jobs", type=int, default=32, help="parallel xrdcp streams (default 32)")
    s.add_argument("--with-pdfs", action="store_true", help="include heavy .pdf and .svg files (excluded by default for fast web publishing)")
    s.add_argument("--include-test", action="store_true", help="also publish output/*_test/ directories")
    s.add_argument("-n", "--dry-run", action="store_true", help="list the files that would be published, copy nothing")
    s.add_argument("--analysis", help="override analysis destination (e.g. HH4b, ttHbb, HH4b_lowpt; default: roast analysis or auto-detected)")
    s.add_argument("--category", help="override or set the catalogue family for this roast")
    s.add_argument("--synthesis", help="path to a custom synthesis JSON slide spec")
    s.set_defaults(func=cmd_publish)

    s = sub.add_parser("archive", help="copy heavy products (.coffea/.root/yml/json) to FNAL EOS under eos.path/<id>/")
    s.add_argument("id"); s.add_argument("--host")
    s.add_argument("--jobs", type=int, default=16); s.add_argument("--include-test", action="store_true")
    s.add_argument("-n", "--dry-run", action="store_true", help="list the files that would be archived, copy nothing")
    s.set_defaults(func=cmd_archive)

    s = sub.add_parser("pourover", help="serve a step's merged histograms locally with the plot config that step ran")
    s.add_argument("id"); s.add_argument("--step", required=True); s.add_argument("--host")
    s.add_argument("--list", action="store_true", help="show the makePlots commands this step ran, then exit")
    s.add_argument("--which", type=int, help="pick the Nth command from --list (default: the last)")
    s.add_argument("--match", help="pick the command containing this substring")
    s.add_argument("--coffea", help="override the histogram file (path relative to the checkout)")
    s.add_argument("--config", help="override the plot config (checkout-relative, or a local path)")
    s.add_argument("--port", type=int, default=5000)
    s.add_argument("--no-pull", action="store_true", help="use what is already under output/roasts/<id>/")
    s.add_argument("--extra", help="further pourOver.py args, quoted (e.g. --extra=\"--pregallery -j 8\")")
    s.set_defaults(func=cmd_pourover)

    s = sub.add_parser("pull", help="rsync a roast's output/ (or a sub-path) from its host to output/roasts/<id>/ here")
    s.add_argument("id"); s.add_argument("--host")
    s.add_argument("--path", default="output", help="path inside the checkout (default: output)")
    s.add_argument("--only", action="append", help="only files matching this glob, e.g. --only '*.coffea' (repeatable)")
    s.add_argument("--exclude", action="append", help="extra rsync exclude glob (repeatable)")
    s.add_argument("--include-test", action="store_true", help="also pull *_test directories")
    s.add_argument("-n", "--dry-run", action="store_true")
    s.set_defaults(func=cmd_pull)

    s = sub.add_parser("clean", help="remove the host checkouts of a finished, archived and published roast (dry run unless --yes)")
    s.add_argument("id", nargs="?")
    s.add_argument("--all", action="store_true", help="every roast that qualifies")
    s.add_argument("--yes", action="store_true", help="actually delete the checkouts")
    s.set_defaults(func=cmd_clean)

    s = sub.add_parser("rm", help="delete a roast everywhere (dry run unless --yes): local, host checkouts, EOS archive, CERNBox")
    s.add_argument("id"); s.add_argument("--yes", action="store_true")
    s.add_argument("--keep-hosts", action="store_true"); s.add_argument("--keep-eos", action="store_true"); s.add_argument("--keep-cernbox", action="store_true")
    s.set_defaults(func=cmd_rm)

    s = sub.add_parser("index", help="regenerate docs/prod from all manifests")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("validate", help="validate workflow configuration files for duplicate definitions, divergence, and reference integrity")
    s.add_argument("config", nargs="?", help="path to workflow YAML config file (or directory if --all)")
    s.add_argument("--all", action="store_true", help="scan all workflow configs in coffea4bees/workflows/config/")
    s.add_argument("--strict", action="store_true", help="treat warnings as validation failures (exit non-zero)")
    s.add_argument("-q", "--quiet", action="store_true", help="only print summaries for configs with errors or warnings")
    s.add_argument("--no-color", action="store_true", help="disable ANSI terminal colors")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("ls", help="list roasts")
    s.set_defaults(func=cmd_ls)

    s = sub.add_parser("show", help="print a manifest")
    s.add_argument("id")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("commit", help="stage and commit roasts/<id>/ (and optionally push)")
    s.add_argument("id")
    s.add_argument("-m", "--message", help="commit message (default: generated from roast status)")
    s.add_argument("--push", action="store_true", help="push the commit to the current branch on the remote")
    s.add_argument("--remote", default="origin", help="git remote for --push (default: origin)")
    s.add_argument("-n", "--dry-run", action="store_true", help="show what would be committed without committing")
    s.set_defaults(func=cmd_commit)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except subprocess.CalledProcessError as e:
        die(f"command failed ({e.returncode}): {' '.join(map(str, e.cmd))}\n{(e.stderr or '').strip()}")
    except KeyboardInterrupt:
        die("interrupted", 130)


if __name__ == "__main__":
    main()
