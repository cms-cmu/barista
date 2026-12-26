"""Unit tests for src/tools/roast.py, the production-run orchestrator.

Runs anywhere python3 and bash are available: no ssh, no cluster, no network, no
container.  Almost everything roast does on a remote host is bash it generates
from f-strings with embedded awk, so these tests cover the two failure modes that
are invisible until a production run is already going wrong:

  * the generated bash is malformed (quoting/escaping), and
  * the snakemake command line loses a flag that makes a run reproducible
    (--configfile, --config roast_id) or recoverable (--rerun-incomplete).

Run it directly:

    python3 src/tests/roast.py
"""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
BASH = shutil.which("bash")


def _load_roast():
    """roast.py is a CLI script, not an importable package module."""
    path = REPO / "src" / "tools" / "roast.py"
    spec = importlib.util.spec_from_file_location("roast_tool", path)
    mod = importlib.util.module_from_spec(spec)
    os.chdir(REPO)          # roast resolves the barista root from cwd at import time
    spec.loader.exec_module(mod)
    return mod


roast = _load_roast()

FAKE_ID = "citest_20260101_aaaaaaa-bbbbbbb"
CFG = {
    "hosts": {
        "cmslpc": {"ssh": "u@cmslpc307.fnal.gov", "prod_root": "~/nobackup/HH4b/prod",
                   "reference": "~/nobackup/HH4b/Run3/barista", "cores": 8},
        "falcon": {"ssh": "u@falcon.phys.cmu.edu", "prod_root": "~/work/prod",
                   "reference": "~/work/barista", "cores": 4},
    },
    "cernbox": {"eos_path": "/eos/user/u/user/www/HH4b/prod", "url": "https://user.web.cern.ch/user/HH4b/prod"},
    "eos": {"url": "root://cmseos.fnal.gov", "path": "/store/user/u/HH4b_prod"},
}
GITLAB = "ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git"


def fake_roast(host="cmslpc", step_name="B"):
    return {
        "id": FAKE_ID, "label": "citest", "created": "2026-01-01 00:00:00", "owner": "CI",
        "barista": {"sha": "a" * 40, "origin": GITLAB, "web": "https://gitlab.cern.ch/cms-cmu/barista"},
        "coffea4bees": {"sha": "b" * 40, "origin": GITLAB, "web": "https://gitlab.cern.ch/cms-cmu/coffea4bees"},
        "config": {"source": "coffea4bees/workflows/config/nominal_run2.yml",
                   "captured": "config.yml", "sha256": "c" * 64},
        "steps": [{"name": step_name, "host": host,
                   "snakefile": "coffea4bees/workflows/Snakefile_PhaseB.smk", "targets": "", "extra": ""}],
        "hosts": {host: {"checkout": f"~/prod/{FAKE_ID}/barista", "ssh": CFG["hosts"][host]["ssh"]}},
        "history": [],
    }


def bash_ok(script, name):
    """bash -n: parse without executing."""
    res = subprocess.run([BASH, "-n"], input=script, text=True, capture_output=True)
    return res.returncode == 0, f"{name}: {res.stderr.strip()}"


@unittest.skipUnless((REPO / "coffea4bees" / "workflows").is_dir(),
                     "coffea4bees not checked out (CI clones it in the setup stage; this job needs nothing)")
class TestPhaseTable(unittest.TestCase):
    """roast --phases maps to real Snakefiles; a workflow rename must not silently break it.

    coffea4bees lives in its own repo and is cloned into the workspace by the `setup` stage,
    so this class is skipped wherever it is absent and does its work in a full checkout
    (your working tree, or any job that has the clone)."""

    def test_every_phase_snakefile_exists(self):
        for phase, (host, smk) in roast.PHASES.items():
            with self.subTest(phase=phase):
                self.assertTrue((REPO / smk).is_file(), f"phase {phase}: {smk} missing")
                self.assertIn(host, CFG["hosts"], f"phase {phase}: unknown host {host}")

    def test_phase_hosts_match_the_documented_split(self):
        # coffea4bees/workflows/README.md: A, B, E, F on cmslpc; C, D on falcon (GPU).
        for phase in "ABF":
            self.assertEqual(roast.PHASES[phase][0], "cmslpc")
        for phase in "CD":
            self.assertEqual(roast.PHASES[phase][0], "falcon")

    def test_workflow_registry_file_exists(self):
        wf_path = REPO / roast.DEFAULT_WORKFLOW_REGISTRY
        self.assertTrue(wf_path.is_file(), f"{wf_path} missing")

    def test_workflow_presets_loaded(self):
        self.assertIn("nominal", roast.WORKFLOWS)
        self.assertIn("bkg_syst", roast.WORKFLOWS)
        self.assertEqual(roast.WORKFLOWS["nominal"], ["B", "C", "D", "F"])
        self.assertEqual(roast.WORKFLOWS["bkg_syst"], ["BKG_C", "BKG_F"])

    def test_phase_expansions(self):
        self.assertEqual(roast.PHASE_EXPANSIONS["C"], ["C", "C4"])
        self.assertEqual(roast.PHASE_EXPANSIONS["BKG_C"], ["BKG_C", "BKG_C4"])

    def test_custom_workflow_file_override(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
            f.write("""
phases:
  CUSTOM_STEP:
    host: cmslpc
    snakefile: coffea4bees/workflows/Snakefile_PhaseB.smk
workflows:
  my_wf:
    phases: [CUSTOM_STEP]
""")
            tmp_path = Path(f.name)
        try:
            phs, exp, wfs = roast.load_workflow_registry(workflow_file=tmp_path)
            self.assertIn("CUSTOM_STEP", phs)
            self.assertEqual(phs["CUSTOM_STEP"], ("cmslpc", "coffea4bees/workflows/Snakefile_PhaseB.smk"))
            self.assertIn("my_wf", wfs)
            self.assertEqual(wfs["my_wf"], ["CUSTOM_STEP"])
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_config_inline_workflow_override(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
            f.write("""
workflow: custom_analysis
phases:
  SPECIAL:
    host: falcon
    snakefile: coffea4bees/workflows/Snakefile_PhaseC.smk
workflows:
  custom_analysis:
    phases: [SPECIAL]
""")
            tmp_path = Path(f.name)
        try:
            phs, exp, wfs = roast.load_workflow_registry(config_src=tmp_path)
            self.assertIn("SPECIAL", phs)
            self.assertEqual(phs["SPECIAL"], ("falcon", "coffea4bees/workflows/Snakefile_PhaseC.smk"))
            self.assertIn("custom_analysis", wfs)
            self.assertEqual(wfs["custom_analysis"], ["SPECIAL"])
        finally:
            tmp_path.unlink(missing_ok=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestGeneratedBashParses(unittest.TestCase):
    """Every script roast pipes to a host must be valid bash."""

    @classmethod
    def setUpClass(cls):
        # _run_script reads the captured config to redirect --test outputs
        cls.rdir = roast.roast_dir(FAKE_ID)
        cls.rdir.mkdir(parents=True, exist_ok=True)
        (cls.rdir / "config.yml").write_text('label: "CI"\noutput_path: "output/CI/"\n')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.rdir, ignore_errors=True)

    def test_run_script(self):
        r = fake_roast()
        for resume in (False, True):
            for extra in ("", "-n", "--config test=true", "--resources gres=mps:25"):
                with self.subTest(resume=resume, extra=extra):
                    s = roast._run_script(CFG, r, r["steps"][0], "~/prod/x/barista", 8, extra, resume)
                    ok, msg = bash_ok(s, "run script")
                    self.assertTrue(ok, msg)

    def test_copy_script(self):
        r = fake_roast()
        for kind in ("publish", "archive"):
            for dry in (False, True):
                with self.subTest(kind=kind, dry=dry):
                    ps = roast.copy_settings(kind, CFG, r)
                    s = roast._copy_script(r, "~/prod/x/barista", "root://eosuser.cern.ch",
                                           "/eos/user/u/user/www/HH4b/prod/" + FAKE_ID, ps,
                                           dry_run=dry, htaccess=(kind == "publish"))
                    ok, msg = bash_ok(s, f"{kind} script")
                    self.assertTrue(ok, msg)
        pub_s = roast._copy_script(r, "~/prod/x/barista", "root://eosuser.cern.ch",
                                   "/eos/user/u/user/www/HH4b/prod/" + FAKE_ID,
                                   roast.copy_settings("publish", CFG, r), htaccess=True)
        self.assertIn("CopyProcess", pub_s)
        self.assertIn("process.parallel(jobs)", pub_s)
        self.assertIn('"$TODO" "$DST_BASE" 32', pub_s)
        self.assertIn("xrdcp -f -s", pub_s)   # fallback retained when XRootD python bindings are absent
        self.assertIn("PLOT:", pub_s)         # emitted alongside PAGE: to avoid extra find -L over SSH
        # Verify the embedded CopyProcess Python snippet parses cleanly after f-string formatting.
        marker = "python3 -u -c '\n"
        start = pub_s.index(marker) + len(marker)
        end = pub_s.index("\n' \"$TODO\"", start)
        compile(pub_s[start:end], "<copy_process>", "exec")

    def test_status_script(self):
        for host in ("cmslpc", "falcon"):
            with self.subTest(host=host):
                r = fake_roast(host=host)
                s = roast._status_script(r, "~/prod/x/barista", r["steps"], host)
                ok, msg = bash_ok(s, f"status script ({host})")
                self.assertTrue(ok, msg)

    def test_rm_tree_script(self):
        for top in ("~/nobackup/HH4b/prod/" + FAKE_ID, "/uscms/x y/prod/" + FAKE_ID):
            with self.subTest(top=top):
                s = roast._rm_tree_script(top)
                ok, msg = bash_ok(s, "rm tree")
                self.assertTrue(ok, msg)
                self.assertIn("xargs -0 -r -P", s)        # parallel unlink, not one at a time
                self.assertIn('[ -d "$T" ]', s)           # an already-gone directory is not an error

    def test_checkout_and_cleanup_scripts(self):
        r = fake_roast()
        hc = CFG["hosts"]["cmslpc"]
        for name, s in (("checkout", roast._checkout_script(hc, r, "~/prod/x/barista")),
                        ("finish checkout", roast._finish_checkout_script(r, "~/prod/x/barista")),
                        ("eos rm tree", roast._eos_rm_tree_script("root://cmseos.fnal.gov", "/store/user/u/x")),
                        ("eos count", roast._eos_count_script("root://eosuser.cern.ch", "/eos/user/u/user/www/x",
                                                              *roast.proxy_candidates()))):
            with self.subTest(script=name):
                ok, msg = bash_ok(s, name)
                self.assertTrue(ok, msg)


class TestRunScriptFlags(unittest.TestCase):
    """The snakemake command line is the contract between a roast and its results."""

    @classmethod
    def setUpClass(cls):
        cls.rdir = roast.roast_dir(FAKE_ID)
        cls.rdir.mkdir(parents=True, exist_ok=True)
        (cls.rdir / "config.yml").write_text('label: "CI"\noutput_path: "output/CI/"\n')
        cls.r = fake_roast()
        cls.step = cls.r["steps"][0]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.rdir, ignore_errors=True)

    def script(self, extra="", resume=False):
        return roast._run_script(CFG, self.r, self.step, "~/prod/x/barista", 8, extra, resume)

    def test_pins_the_captured_config_and_run_id(self):
        s = self.script()
        self.assertIn(f"--configfile roasts/{FAKE_ID}/config.yml", s)
        self.assertIn(f"--config roast_id={FAKE_ID}", s)   # resolves {roast_id} in the workflow config
        self.assertIn("--printshellcmds", s)               # so logs record the commands that ran

    def test_submit_does_not_unlock_or_rerun(self):
        s = self.script()
        self.assertNotIn("--unlock", s)
        self.assertNotIn("--rerun-incomplete", s)

    def test_resume_unlocks_and_reruns_incomplete(self):
        s = self.script(resume=True)
        self.assertIn("--unlock", s)
        self.assertIn("--rerun-incomplete", s)

    def test_body_is_wrapped_in_main(self):
        # Bash reads a script by byte offset: if the file is regenerated mid-run, an
        # unwrapped body resumes at a stale offset and executes fragments.
        s = self.script()
        self.assertIn("main() {", s)
        self.assertTrue(s.rstrip().endswith('main "$@"'), "launcher must call main() at the end")

    def test_records_exit_code_and_keeps_a_failed_step_open(self):
        s = self.script()
        self.assertIn("logs/B.exit", s)
        self.assertIn("PIPESTATUS", s)
        self.assertIn("exec bash", s)

    def test_seeds_the_grid_proxy(self):
        self.assertIn("proxy/x509_proxy", self.script())

    def test_targets_come_before_the_config_option(self):
        # `--config` takes every argument after it: a target placed after `--config roast_id=...`
        # is parsed as a malformed name=value entry and snakemake exits before running anything.
        import argparse
        step = {**self.step, "targets": "all_M1"}
        s = roast._run_script(CFG, self.r, step, "~/prod/x/barista", 8, "-n", False, targets="all_M2 out/x.yml")
        cmd = next(l for l in s.splitlines() if "snakemake -s" in l)
        argv = shlex.split(cmd.split("snakemake", 1)[1].split("2>&1")[0].split("|")[0])
        p = argparse.ArgumentParser()        # the shape of snakemake's own parser for these options
        p.add_argument("targets", nargs="*")
        p.add_argument("-s"); p.add_argument("--configfile"); p.add_argument("--cores"); p.add_argument("--jobs")
        p.add_argument("--printshellcmds", action="store_true"); p.add_argument("-n", action="store_true")
        p.add_argument("--config", nargs="*")
        ns = p.parse_args(argv)
        self.assertEqual(ns.targets, ["all_M1", "all_M2", "out/x.yml"])
        self.assertEqual(ns.config[0], f"roast_id={FAKE_ID}")
        # everything after --config must be name=value; a bare word would be a malformed entry
        for entry in ns.config:
            self.assertIn("=", entry, f"{entry!r} is not a name=value pair")
        self.assertTrue(ns.n)


class TestSummaryLine(unittest.TestCase):
    """The default view is one line per roast: every step's state, and what is running now."""

    def roast_with(self, *steps):
        r = fake_roast()
        r["steps"] = [{"name": n, "host": h, "snakefile": "x.smk", "targets": "", "extra": ""} for n, h in steps]
        r["hosts"] = {h: {"checkout": "~/x", "ssh": "u@h"} for _, h in steps}
        return r

    def parsed(self, **states):
        """states: step -> rendered text, as _parse_status would produce."""
        by_host = {}
        for step, text in states.items():
            by_host.setdefault("cmslpc", {"steps": [], "live": {}, "done": {}, "extra": [], "error": None})
            by_host["cmslpc"]["steps"].append((step, text))
        return by_host

    def plain(self, line):
        return re.sub(r"\033\[[0-9;]*m", "", line)

    def test_one_glyph_per_step(self):
        r = self.roast_with(("B", "cmslpc"), ("F", "cmslpc"))
        line = self.plain(roast._summary_line(r, self.parsed(B="exit=0      ", F="not started "), 20))
        self.assertIn("B\u2713", line)
        self.assertIn("F\u00b7", line)

    def test_a_failure_is_marked(self):
        r = self.roast_with(("F", "cmslpc"))
        line = self.plain(roast._summary_line(r, self.parsed(F="exit=1      "), 20))
        self.assertIn("F\u2717", line)
        line = self.plain(roast._summary_line(r, self.parsed(F="error       "), 20))
        self.assertIn("F\u2717", line)

    def test_running_step_reports_what_it_is_doing(self):
        r = self.roast_with(("C", "falcon"))
        p = {"falcon": {"steps": [("C", "running      tmux=1  3 of 7   merging shards")],
                        "live": {}, "done": {}, "extra": [], "error": None}}
        line = self.plain(roast._summary_line(r, p, 20))
        self.assertIn("C\u25cf", line)
        self.assertIn("C on falcon", line)
        self.assertIn("merging shards", line)

    def test_unreachable_host_is_not_read_as_finished(self):
        r = self.roast_with(("B", "cmslpc"))
        line = self.plain(roast._summary_line(r, {"cmslpc": {"error": "node unreachable"}}, 20))
        self.assertIn("B!", line)

    def test_published_is_noted_with_its_cupping_note_when_nothing_is_running(self):
        r = self.roast_with(("B", "cmslpc"))
        r["publish"] = {"url": "https://example.cern.ch/x/"}
        line = roast._summary_line(r, self.parsed(B="exit=0      "), 20)
        self.assertIn("published", line)
        self.assertIn(roast.docs_page_url(r["id"]), line)

    def test_an_unreachable_host_still_shows_where_to_read_the_results(self):
        """The case this was asked for: a published roast whose node stopped answering."""
        r = self.roast_with(("DeClustered", "cmslpc"))
        r["publish"] = {"url": "https://example.cern.ch/x/"}
        line = roast._summary_line(r, {"cmslpc": {"error": "node unreachable"}}, 20)
        self.assertIn(roast.docs_page_url(r["id"]), line)

    def test_a_running_roast_shows_progress_rather_than_a_link(self):
        r = self.roast_with(("C", "falcon"))
        r["publish"] = {"url": "https://example.cern.ch/x/"}
        p = {"falcon": {"steps": [("C", "running      tmux=1  3 of 7   merging shards")],
                        "live": {}, "done": {}, "extra": [], "error": None}}
        line = roast._summary_line(r, p, 20)
        self.assertIn("merging shards", line)
        self.assertNotIn("barista.docs", line)

    def test_state_word_ignores_colour_codes(self):
        self.assertEqual(roast._state_word("\033[32mexit=0      \033[0m tmux=0"), "exit=0")
        self.assertEqual(roast._state_word("\033[33mrunning     \033[0m tmux=1"), "running")


class TestUserPaths(unittest.TestCase):
    """Workflow configs name roles, not people; roast supplies the person at submit time."""

    def test_derived_from_the_roast_config(self):
        paths = roast.user_paths(CFG)
        self.assertEqual(paths["eos_prod"], "root://cmseos.fnal.gov//store/user/u/HH4b_prod")
        # with nothing pointing at an analysis, roast defaults to HH4b
        self.assertEqual(paths["web_prod"], "root://eosuser.cern.ch//eos/user/u/user/www/HH4b/prod")

    def test_web_prod_follows_the_analysis(self):
        self.assertEqual(roast.user_paths(CFG, analysis="HH4b")["web_prod"],
                         "root://eosuser.cern.ch//eos/user/u/user/www/HH4b/prod")
        self.assertEqual(roast.user_paths(CFG, analysis="ttHbb")["web_prod"],
                         "root://eosuser.cern.ch//eos/user/u/user/www/ttHbb/prod")
        self.assertEqual(roast.user_paths(CFG, analysis="HH4b_lowpt")["web_prod"],
                         "root://eosuser.cern.ch//eos/user/u/user/www/HH4b_lowpt/prod")

    def test_xrootd_keeps_its_doubled_slash(self):
        # root://host/abs/path silently means something else than root://host//abs/path
        for v in roast.user_paths(CFG).values():
            self.assertRegex(v, r"^root://[^/]+//")

    def test_unedited_template_values_are_not_passed_on(self):
        cfg = json.loads(json.dumps(CFG))
        cfg["eos"]["path"] = "/store/user/<lpc_user>/HH4b_prod"
        self.assertNotIn("eos_prod", roast.user_paths(cfg))

    def test_submit_passes_them_after_roast_id(self):
        rdir = roast.roast_dir(FAKE_ID); rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "config.yml").write_text('label: "CI"\noutput_path: "output/CI/"\n')
        try:
            r = fake_roast()
            script = roast._run_script(CFG, r, r["steps"][0], "~/prod/x/barista", 8, "", False)
            self.assertIn(f"--config roast_id={FAKE_ID} eos_prod=", script)
            self.assertIn("web_prod=", script)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)


class TestRoastSsh(unittest.TestCase):
    """A roast follows the node it was placed on, not whatever the config says today."""

    def test_recorded_node_wins_over_the_configured_target(self):
        r = fake_roast()
        r["hosts"]["cmslpc"]["ssh"] = "u@cmslpc361.fnal.gov"
        cfg = json.loads(json.dumps(CFG))
        cfg["hosts"]["cmslpc"]["ssh"] = "u@cmslpc-el9.fnal.gov"   # the round-robin gateway
        self.assertEqual(roast.roast_ssh(cfg, r, "cmslpc"), "u@cmslpc361.fnal.gov")

    def test_falls_back_to_the_config_before_checkout(self):
        r = fake_roast()
        r["hosts"] = {}
        self.assertEqual(roast.roast_ssh(CFG, r, "cmslpc"), CFG["hosts"]["cmslpc"]["ssh"])

    def test_checkout_asks_the_far_side_which_node_it_is(self):
        script = roast._checkout_script(CFG["hosts"]["cmslpc"], fake_roast(), "~/prod/x/barista")
        self.assertIn("hostname -f", script)


class TestConcurrentRoasts(unittest.TestCase):
    """Several roasts can be in flight at once, so nothing may be named per label alone.

    submit closes a tmux window of the name it is about to use, so two roasts sharing a
    window name would let one kill the other's running step.
    """

    def window(self, label, date, shas, step="D"):
        r = fake_roast(step_name=step)
        r.update(label=label, created=f"{date} 00:00:00", id=f"{label}_{date.replace('-', '')}_{shas}")
        return roast._window_name(r, r["steps"][0])

    def test_same_label_and_day_different_code_are_distinct(self):
        a = self.window("nominal_run3", "2026-09-22", "3f9e199-1e0504f")
        b = self.window("nominal_run3", "2026-09-22", "aaaaaaa-bbbbbbb")
        self.assertNotEqual(a, b)

    def test_steps_of_one_roast_are_distinct(self):
        r = fake_roast()
        c = dict(r["steps"][0], name="C")
        d = dict(r["steps"][0], name="D")
        self.assertNotEqual(roast._window_name(r, c), roast._window_name(r, d))

    def test_name_is_tmux_safe(self):
        w = self.window("nominal_run3", "2026-09-22", "3f9e199-1e0504f")
        self.assertNotIn(" ", w)
        self.assertNotIn(":", w)     # tmux target syntax is session:window
        self.assertLessEqual(len(w), 40)

    def test_session_is_isolated_per_roast(self):
        r1 = fake_roast()
        r1["id"] = "roast_1"
        r2 = fake_roast()
        r2["id"] = "roast_2"
        self.assertNotEqual(roast._tmux_session(r1), roast._tmux_session(r2))
        self.assertEqual(roast._tmux_session(r1), "roast_roast_1")

    def test_session_fallback_when_none(self):
        self.assertEqual(roast._tmux_session(None), "roast")
        self.assertEqual(roast._tmux_session({}), "roast")

    def test_session_is_tmux_safe(self):
        r = fake_roast()
        r["id"] = "analysis:run.test_123"
        s = roast._tmux_session(r)
        self.assertNotIn(":", s)
        self.assertNotIn(".", s)
        self.assertEqual(s, "roast_analysis_run_test_123")


try:
    import yaml
except ImportError:          # the CI image is bare python; only the layered-config path needs PyYAML
    yaml = None


class TestCaptureConfig(unittest.TestCase):
    """`roast new` captures the config the steps run from.  A config with `base:` holds only its
    differences and must be captured merged, self-contained, so later edits to the base cannot
    change what an existing roast runs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = roast.ROOT
        roast.ROOT = self.tmp            # base: paths resolve against the barista root

    def tearDown(self):
        roast.ROOT = self.root
        shutil.rmtree(self.tmp)

    def write(self, name, text):
        p = self.tmp / name
        p.write_text(text)
        return p

    def test_plain_config_is_copied_verbatim(self):
        src = self.write("plain.yml", "# comment kept\nlabel: x\n")
        self.assertEqual(roast.capture_config(src, self.tmp / "out.yml"), [])
        self.assertEqual((self.tmp / "out.yml").read_text(), src.read_text())

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_layered_config_is_merged_over_its_base_chain(self):
        self.write("root.yml", "label: a\noutput_path: output/a/\nlst: [1, 2]\n"
                               "analysis_config:\n  processor: p.py\n  config:\n    run_SvB: true\n    tight: true\n")
        self.write("mid.yml", "base: root.yml\nlst: [3]\n")
        src = self.write("top.yml", "base: mid.yml\nlabel: b\noutput_path: output/b/\n"
                                    "analysis_config:\n  config:\n    cand: q.yml\n")
        chain = roast.capture_config(src, self.tmp / "out.yml")
        self.assertEqual([b["source"] for b in chain], ["root.yml", "mid.yml"])
        text = (self.tmp / "out.yml").read_text()
        got = yaml.safe_load(text)
        self.assertNotIn("base", got)
        self.assertEqual(got["label"], "b")
        self.assertEqual(got["lst"], [3])                           # lists replace, like snakemake
        self.assertEqual(got["analysis_config"]["processor"], "p.py")
        self.assertEqual(got["analysis_config"]["config"],
                         {"run_SvB": True, "tight": True, "cand": "q.yml"})  # nested siblings survive
        # roast status/submit read output_path back out of the captured text with this regex
        m = re.search(r'^output_path:\s*["\']?([^"\'\s#]+)', text, re.M)
        self.assertEqual(m.group(1), "output/b/")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_placeholders_survive_the_round_trip(self):
        self.write("root.yml", 'handoff:\n  eos_base: "root://x//{roast_id}/handoff"\n'
                               "fvt:\n  workflow_overrides:\n    '--friends \"\"': a/{roast_id}.json@@HCR_input\n")
        src = self.write("top.yml", "base: root.yml\nlabel: b\n")
        roast.capture_config(src, self.tmp / "out.yml")
        got = yaml.safe_load((self.tmp / "out.yml").read_text())
        self.assertEqual(got["handoff"]["eos_base"], "root://x//{roast_id}/handoff")
        self.assertEqual(got["fvt"]["workflow_overrides"]['--friends ""'], "a/{roast_id}.json@@HCR_input")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_base_cycle_is_an_error(self):
        self.write("a.yml", "base: b.yml\n")
        src = self.write("b.yml", "base: a.yml\n")
        with self.assertRaises(SystemExit):
            roast.capture_config(src, self.tmp / "out.yml")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_multi_base_list_merges_left_to_right(self):
        self.write("a.yml", "x: 1\ny: 1\nnested:\n  k1: from_a\n  k2: from_a\n")
        self.write("b.yml", "y: 2\nz: 2\nnested:\n  k2: from_b\n")
        src = self.write("top.yml", "base:\n  - a.yml\n  - b.yml\nz: 3\n")
        chain = roast.capture_config(src, self.tmp / "out.yml")
        self.assertEqual([b["source"] for b in chain], ["a.yml", "b.yml"])
        got = yaml.safe_load((self.tmp / "out.yml").read_text())
        self.assertEqual(got, {"x": 1, "y": 2, "z": 3, "nested": {"k1": "from_a", "k2": "from_b"}})

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_nested_section_base_is_flattened(self):
        self.write("ana.yml", "processor: p.py\nconfig:\n  apply_JCM: true\n  blind: true\n")
        self.write("extra.yml", "config:\n  blind: false\n  tag: v2\n")
        src = self.write("top.yml", "label: test\nanalysis_config:\n  base:\n    - ana.yml\n    - extra.yml\n  config:\n    tag: v3\n")
        chain = roast.capture_config(src, self.tmp / "out.yml")
        self.assertEqual([b["source"] for b in chain], ["ana.yml", "extra.yml"])
        got = yaml.safe_load((self.tmp / "out.yml").read_text())
        self.assertEqual(got["label"], "test")
        self.assertEqual(got["analysis_config"], {
            "processor": "p.py",
            "config": {"apply_JCM": True, "blind": False, "tag": "v3"},
        })

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_nested_base_cycle_is_an_error(self):
        self.write("a.yml", "sub:\n  base: b.yml\n")
        src = self.write("b.yml", "base: a.yml\n")
        with self.assertRaises(SystemExit):
            roast.capture_config(src, self.tmp / "out.yml")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_module_keyed_list_merges_by_module_name(self):
        self.write("base.yml", (
            "classifier_setting:\n"
            "  - module: ml.DataLoader\n"
            "    option:\n"
            "      - num_workers: 2\n"
            "  - module: ROOT\n"
            "    option:\n"
            "      - friend_allow_missing: false\n"
            "  - module: HCR.InputBranch\n"
            "    option:\n"
            "      - feature_ancillary: [xW, year]\n"
        ))
        src = self.write("over.yml", (
            "base: base.yml\n"
            "classifier_setting:\n"
            "  - module: HCR.InputBranch\n"
            "    option:\n"
            "      - feature_ancillary: [xW, year_UL18]\n"
        ))
        roast.capture_config(src, self.tmp / "out.yml")
        got = yaml.safe_load((self.tmp / "out.yml").read_text())
        self.assertEqual(
            [m["module"] for m in got["classifier_setting"]],
            ["ml.DataLoader", "ROOT", "HCR.InputBranch"],
        )
        self.assertEqual(got["classifier_setting"][0]["option"], [{"num_workers": 2}])
        self.assertEqual(got["classifier_setting"][2]["option"], [{"feature_ancillary": ["xW", "year_UL18"]}])

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_track_blame_records_winning_source(self):
        self.write("base.yml", "a: 1\nb: 1\n")
        src = self.write("child.yml", "base: base.yml\nb: 2\n")
        cl = roast._config_layering_mod()
        merged, _, blame = cl.resolve_layered_config(src, self.tmp, track_blame=True)
        self.assertEqual(merged, {"a": 1, "b": 2})
        self.assertEqual(blame["a"], "base.yml")
        self.assertEqual(blame["b"], "child.yml")


class TestCheckInputs(unittest.TestCase):
    """A dependent roast (e.g. mixed-data production reading the nominal's FvT) names what it reads
    from other roasts under `inputs:`.  `roast new` must refuse a URL that is not inside a named
    upstream roast's EOS area -- a hand-run product or another production's would otherwise be
    read silently."""

    UP = "nominal_run3_20260922_3f9e199-1e0504f"
    AREA = f"root://cmseos.fnal.gov//store/user/u/HH4b_prod/{UP}"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.roasts = roast.ROASTS
        roast.ROASTS = self.tmp
        self.add_roast(self.UP, archived=True)

    def tearDown(self):
        roast.ROASTS = self.roasts
        shutil.rmtree(self.tmp)

    def add_roast(self, rid, archived):
        r = fake_roast()
        r["id"] = rid
        if archived:
            r["archive"] = {"eos": f"root://cmseos.fnal.gov//store/user/u/HH4b_prod/{rid}", "ok": True}
        (self.tmp / rid).mkdir()
        (self.tmp / rid / "roast.json").write_text(json.dumps(r))

    def check(self, inputs):
        return roast.check_inputs(CFG, {"label": "x", "inputs": inputs})

    def test_roast_placeholder_resolves_to_upstream_area(self):
        rec = self.check({"upstream_roasts": self.UP,
                          "FvT": f"{{roast:{self.UP}}}/friend/FvT_nominal/result.json@@analysis.0.merged"})
        self.assertEqual(rec["refs"]["FvT"]["roast"], self.UP)

    def test_roast_config_placeholder_reads_the_captured_config(self):
        (self.tmp / self.UP / "config.yml").write_text('label: "Run3"\noutput_path: "output/{roast_id}/"\n')
        url = (f"{{roast:{self.UP}}}/{{roast:{self.UP}:output_path}}computeJCM/"
               f"histAll_{{roast:{self.UP}:label}}.coffea")
        rec = self.check({"upstream_roasts": self.UP, "jcm_hists": url})
        self.assertEqual(rec["refs"]["jcm_hists"]["roast"], self.UP)
        resolved = roast.UPSTREAM_REF.sub(
            lambda m: roast.upstream_config_value(m.group(1), m.group(2)) if m.group(2) else self.AREA, url)
        self.assertEqual(resolved, f"{self.AREA}/output/{self.UP}/computeJCM/histAll_Run3.coffea")

    def test_upstream_aliases(self):
        """upstream_roasts as {alias: id}: {roast:<alias>} and {roast:<alias>:<key>} resolve through
        it, and {roast:<alias>:id} is the id itself."""
        (self.tmp / self.UP / "config.yml").write_text('output_path: "output/x/"\n')
        rec = self.check({"upstream_roasts": {"nominal": self.UP},
                          "jcm": "{roast:nominal}/{roast:nominal:output_path}jcm.yml",
                          "ci": "{roast:nominal}/handoff/classifier_inputs_{roast:nominal:id}.json"})
        self.assertEqual(rec["refs"]["jcm"]["roast"], self.UP)
        self.assertEqual(rec["refs"]["ci"]["roast"], self.UP)
        self.assertEqual(roast.upstream_config_value(self.UP, "id"), self.UP)
        with self.assertRaises(SystemExit):     # an alias that is not defined
            self.check({"upstream_roasts": {"nominal": self.UP}, "jcm": "{roast:mixed}/jcm.yml"})

    def test_roast_config_placeholder_needs_the_key(self):
        (self.tmp / self.UP / "config.yml").write_text('label: "Run3"\n')
        with self.assertRaises(SystemExit):
            self.check({"upstream_roasts": self.UP,
                        "jcm_hists": f"{{roast:{self.UP}}}/{{roast:{self.UP}:output_path}}histAll_NoJCM.coffea"})

    def test_roast_placeholder_must_be_an_upstream(self):
        with self.assertRaises(SystemExit):
            self.check({"upstream_roasts": self.UP, "FvT": "{roast:some_other_roast}/friend/FvT/result.json"})

    def test_no_inputs_block(self):
        self.assertIsNone(roast.check_inputs(CFG, {"label": "x"}))

    def test_null_drops_an_inherited_input(self):
        """A layered config sets `key: null` to drop an input of its base: accepted, not recorded."""
        fvt = f"{self.AREA}/friend/FvT_nominal/result.json@@analysis.0.merged"
        rec = self.check({"upstream_roasts": self.UP, "FvT": fvt, "splitting_library": None})
        self.assertEqual(set(rec["refs"]), {"FvT"})

    def test_urls_inside_the_upstream_area_are_recorded(self):
        fvt = f"{self.AREA}/friend/FvT_nominal/result.json@@analysis.0.merged"
        rec = self.check({"upstream_roasts": self.UP, "FvT": fvt, "hemilib": {"registry": f"{self.AREA}/hemilib/h.yml"}})
        self.assertEqual(rec["refs"]["FvT"], {"url": fvt, "roast": self.UP})
        self.assertIn("hemilib.registry", rec["refs"])                       # nested keys, dotted
        self.assertEqual(rec["upstream"][0]["id"], self.UP)
        self.assertEqual(rec["upstream"][0]["barista"], "a" * 40)            # upstream code pinned in the record
        self.assertTrue(rec["upstream"][0]["archived"])

    def test_slash_differences_do_not_matter(self):
        url = f"root://cmseos.fnal.gov/store/user/u/HH4b_prod/{self.UP}//friend/x.json"
        self.assertIn("x", self.check({"upstream_roasts": [self.UP], "x": url})["refs"])

    def test_url_outside_every_upstream_is_an_error(self):
        handrun = "root://cmseos.fnal.gov//store/user/u/HH4b_Run3_v2/friend/FvT/result.json"
        with self.assertRaises(SystemExit):
            self.check({"upstream_roasts": self.UP, "FvT": handrun})

    def test_a_longer_id_is_not_inside_a_shorter_one(self):
        with self.assertRaises(SystemExit):
            self.check({"upstream_roasts": self.UP, "x": f"{self.AREA}_rerun/friend/x.json"})

    def test_local_paths_and_placeholders_are_errors(self):
        for bad in ("coffea4bees/metadata/friends/x.json", f"{self.AREA}/{{roast_id}}/x", 3):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.check({"upstream_roasts": self.UP, "x": bad})

    def test_upstream_must_be_named_and_exist(self):
        with self.assertRaises(SystemExit):
            self.check({"x": f"{self.AREA}/x"})
        with self.assertRaises(SystemExit):
            self.check({"upstream_roasts": "no_such_roast_20260101_aaaaaaa-bbbbbbb", "x": f"{self.AREA}/x"})

    def test_unarchived_upstream_uses_its_eos_namespace(self):
        rid = "mixeddata_run3_20260925_ccccccc-ddddddd"
        self.add_roast(rid, archived=False)
        url = f"root://cmseos.fnal.gov//store/user/u/HH4b_prod/{rid}/hemilib/h.yml"
        rec = self.check({"upstream_roasts": [self.UP, rid], "hemilib": url})
        self.assertEqual(rec["refs"]["hemilib"]["roast"], rid)
        self.assertFalse(rec["upstream"][1]["archived"])


class TestCopySettings(unittest.TestCase):
    def test_defaults(self):
        r = fake_roast()
        pub = roast.copy_settings("publish", CFG, r)
        arc = roast.copy_settings("archive", CFG, r)
        self.assertIn("*.png", pub["include"])
        self.assertIn("*.coffea", arc["include"])
        self.assertEqual(arc["max_mb"], 0)             # no size cap on archived products

    def test_user_config_then_roast_rules_win(self):
        r = fake_roast()
        cfg = dict(CFG, archive={"max_mb": 10})
        self.assertEqual(roast.copy_settings("archive", cfg, r)["max_mb"], 10)
        r["archive_rules"] = {"max_mb": 99}
        self.assertEqual(roast.copy_settings("archive", cfg, r)["max_mb"], 99)

    def test_test_slices_are_excluded_unless_asked_for(self):
        r = fake_roast()
        self.assertTrue(any("_test" in e for e in roast.copy_settings("publish", CFG, r)["exclude"]))
        self.assertFalse(any("_test" in e for e in roast.copy_settings("publish", CFG, r, include_test=True)["exclude"]))

    def test_archive_keeps_only_merged_products(self):
        excl = roast.copy_settings("archive", CFG, fake_roast())["exclude"]
        self.assertTrue(any("singlefiles" in e for e in excl))
        self.assertTrue(any("classifier_inputs_dataset_" in e for e in excl))

    def test_publish_skips_dask_reports_and_per_job_logs(self):
        ps = roast.copy_settings("publish", CFG, fake_roast())
        self.assertTrue(any("dask-report" in e for e in ps["exclude"]))
        self.assertTrue(any(e.startswith("output/") and e.endswith("logs") for e in ps["exclude"]))

    def test_publish_excludes_heavy_vector_formats_by_default(self):
        r = fake_roast()
        pub_default = roast.copy_settings("publish", CFG, r)
        self.assertNotIn("*.pdf", pub_default["include"])
        self.assertNotIn("*.svg", pub_default["include"])
        self.assertIn("*.png", pub_default["include"])

        pub_with_pdfs = roast.copy_settings("publish", CFG, r, with_pdfs=True)
        self.assertIn("*.pdf", pub_with_pdfs["include"])
        self.assertIn("*.svg", pub_with_pdfs["include"])
        self.assertIn("*.png", pub_with_pdfs["include"])


class TestStatusByFamily(unittest.TestCase):
    """Status groups the way the catalogue does, so one definition orders both."""

    def mk(self, rid, label, created, category=None):
        r = fake_roast()
        r["id"], r["label"], r["created"] = rid, label, created
        if category:
            r["category"] = category
        return r

    def test_families_alphabetical_newest_first_inside(self):
        rs = [self.mk("n2", "nominal_run2", "2026-01-01 00:00:00"),
              self.mk("m3", "mixeddata_run3", "2026-02-01 00:00:00"),
              self.mk("n3", "nominal_run3", "2026-03-01 00:00:00")]
        self.assertEqual([(f, r["id"]) for f, r in roast._by_family(rs)],
                         [("mixeddata", "m3"), ("nominal", "n3"), ("nominal", "n2")])

    def test_run_period_does_not_split_a_family(self):
        rs = [self.mk("a", "nominal_run2", "2026-01-01 00:00:00"),
              self.mk("b", "nominal_run3_30x", "2026-02-01 00:00:00")]
        self.assertEqual({f for f, _ in roast._by_family(rs)}, {"nominal"})

    def test_explicit_category_wins(self):
        rs = [self.mk("l", "libA_run3", "2026-01-01 00:00:00", category="DeClustered")]
        self.assertEqual(roast._by_family(rs)[0][0], "DeClustered")


class TestCleanGating(unittest.TestCase):
    """`clean` deletes the only copy of a run that is not on EOS, so every gate matters."""

    def mk(self, publish=True, archive=True):
        r = fake_roast()
        if publish:
            r["publish"] = {"url": "https://x.cern.ch/p/", "eos": "/eos/user/u/user/www/p", "ok": True}
        if archive:
            r["archive"] = {"eos": "root://cmseos.fnal.gov//store/user/u/HH4b_prod/" + FAKE_ID, "ok": True}
        return r

    def parsed(self, text="exit=0      "):
        return {"cmslpc": {"steps": [("B", text)], "live": {}, "done": {}, "extra": [], "error": None}}

    def test_a_finished_published_archived_roast_is_clean_able(self):
        self.assertEqual(roast._clean_blockers(self.mk(), self.parsed()), [])

    def test_unpublished_or_unarchived_is_refused(self):
        self.assertIn("never published", roast._clean_blockers(self.mk(publish=False), self.parsed()))
        self.assertIn("never archived", roast._clean_blockers(self.mk(archive=False), self.parsed()))

    def test_a_note_without_a_copy_does_not_count(self):
        r = self.mk()
        r["publish"]["ok"] = None          # a --docs-only publish on a roast never really published
        r["history"] = []
        self.assertIn("never published", roast._clean_blockers(r, self.parsed()))

    def test_a_docs_only_refresh_does_not_erase_an_earlier_real_publish(self):
        """The summary field was clobbered by --docs-only; history still holds the truth."""
        r = self.mk()
        r["publish"]["ok"] = None
        r["history"] = [{"event": "publish", "host": "cmslpc", "ok": True},
                        {"event": "archive", "host": "cmslpc", "ok": True}]
        self.assertEqual(roast._clean_blockers(r, self.parsed()), [])

    def test_a_failed_copy_is_refused(self):
        r = self.mk(); r["archive"]["ok"] = False
        self.assertTrue(any("archive reported a failure" in b for b in roast._clean_blockers(r, self.parsed())))

    def test_the_most_recent_attempt_per_host_is_what_counts(self):
        r = self.mk()
        r["history"] = [{"event": "publish", "host": "cmslpc", "ok": True},
                        {"event": "publish", "host": "cmslpc", "ok": False}]   # a later retry failed
        self.assertTrue(any("publish reported a failure" in b for b in roast._clean_blockers(r, self.parsed())))
        r["history"].append({"event": "publish", "host": "cmslpc", "ok": True})
        self.assertFalse(any("publish" in b for b in roast._clean_blockers(r, self.parsed())))

    def test_one_host_failing_blocks_even_when_the_other_worked(self):
        r = self.mk()
        r["history"] = [{"event": "publish", "host": "cmslpc", "ok": True},
                        {"event": "publish", "host": "falcon", "ok": False}]
        self.assertTrue(any("publish reported a failure" in b for b in roast._clean_blockers(r, self.parsed())))

    def test_a_step_that_did_not_finish_is_refused(self):
        for state in ("running     ", "error       ", "exit=1      ", "not started "):
            with self.subTest(state=state):
                blockers = roast._clean_blockers(self.mk(), self.parsed(state))
                self.assertTrue(any("not exit=0" in b for b in blockers), state)

    def test_an_unreachable_host_is_refused_rather_than_assumed_finished(self):
        p = {"cmslpc": {"error": "unreachable (u@node)"}}
        self.assertTrue(any("unreachable" in b for b in roast._clean_blockers(self.mk(), p)))

    def test_an_open_tmux_window_is_refused(self):
        blockers = roast._clean_blockers(self.mk(), self.parsed("exit=0      tmux=1  done"))
        self.assertTrue(any("tmux window" in b for b in blockers))
        self.assertEqual(roast._clean_blockers(self.mk(), self.parsed("exit=0      tmux=0  done")), [])

    def test_an_already_removed_checkout_does_not_block_finishing(self):
        """Half-cleaned: one host emptied, the other not.  The second run must be able to finish."""
        p = {"cmslpc": {"gone": True}}
        self.assertEqual(roast._clean_blockers(self.mk(), p), [])


class TestWindowCountIsRoastSpecific(unittest.TestCase):
    """tmux=N must count this roast's own window, not every window ending in the same step name.

    Leftover windows from other declustered roasts made every `_DeClustered` step read tmux=1,
    which `clean` then refused to act on.
    """

    def script(self):
        r = fake_roast(step_name="DeClustered")
        r["label"] = "declustered_run2"
        return roast._status_script(r, "~/prod/x/barista", r["steps"], "cmslpc")

    def test_the_exact_window_name_is_matched(self):
        s = self.script()
        self.assertIn("declustered_run2_", s)      # the roast's own name reaches the host
        self.assertIn("grep -cx", s)               # whole-line match, not a suffix
        self.assertNotIn('grep -c "_$S\\$"', s)    # the old suffix count is gone

    @unittest.skipIf(BASH is None, "bash not available")
    def test_counting_distinguishes_two_roasts_sharing_a_step_name(self):
        """Run the generated matcher against a window list holding another roast's window."""
        r = fake_roast(step_name="DeClustered")
        r["label"] = "declustered_run2"
        mine = roast._window_name(r, r["steps"][0])
        others = "declustered_ru_3c76ea9-564930f_DeClustered\nsigcheckB_mass_3c76ea9-564930f_DeClustered"
        for windows, expect in ((others, "0"), (others + "\n" + mine, "1")):
            with self.subTest(expect=expect):
                out = subprocess.run(
                    [BASH, "-c", f'W={shlex.quote(mine)}; printf "%s\\n" {shlex.quote(windows)} | grep -cx -- "$W" || true'],
                    text=True, capture_output=True).stdout.strip()
                self.assertEqual(out, expect)


class TestProxyPicking(unittest.TestCase):
    """LPC /tmp is node-local and the gateway is round-robin, so a roast's node often has no
    usable proxy even right after `roast proxy` succeeded elsewhere."""

    def script(self):
        return roast._eos_count_script("root://eosuser.cern.ch", "/eos/user/j/x", *roast.proxy_candidates())

    def test_shared_home_copy_is_among_the_candidates(self):
        self.assertIn(".roast/x509_proxy", self.script())

    def test_candidates_are_tried_in_order_and_validity_is_checked(self):
        s = self.script()
        self.assertLess(s.index("/tmp/x509up_u"), s.index(".roast/x509_proxy"))
        self.assertIn("voms-proxy-info -exists", s)      # presence alone is not enough: it expires

    def test_every_eos_script_picks_a_live_proxy(self):
        """publish, archive, clean's verification and rm all reach EOS; none may trust $PWD alone."""
        r = fake_roast()
        ps = roast.copy_settings("publish", CFG, r)
        scripts = {
            "copy": roast._copy_script(r, "~/prod/x/barista", "root://eosuser.cern.ch", "/eos/x", ps),
            "count": roast._eos_count_script("root://eosuser.cern.ch", "/eos/x"),
            "rm tree": roast._eos_rm_tree_script("root://eosuser.cern.ch", "/eos/x"),
        }
        for name, s in scripts.items():
            with self.subTest(script=name):
                self.assertIn("voms-proxy-info -exists", s)
                self.assertIn(".roast/x509_proxy", s)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_a_copy_from_a_missing_checkout_fails_instead_of_copying_nothing(self):
        """An unguarded `cd` let archive report success after copying zero files, and the manifest
        then claimed the roast was archived when nothing had been."""
        s = roast._copy_script(fake_roast(), "/nonexistent/prod/x/barista", "root://cmseos.fnal.gov",
                               "/store/x", roast.copy_settings("archive", CFG, fake_roast()))
        res = subprocess.run([BASH, "-c", s], text=True, capture_output=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("no checkout at", res.stderr)

    def test_a_cleaned_roast_is_refused_with_a_usable_message(self):
        r = fake_roast()
        r["cleaned"] = {"ts": "2026-10-06 16:02:55", "hosts": ["cmslpc"]}
        with self.assertRaises(SystemExit) as cm:
            roast._refuse_if_cleaned(r, "publish")
        roast._refuse_if_cleaned(r, "publish", allow=True)        # --docs-only needs no checkout
        roast._refuse_if_cleaned(fake_roast(), "publish")         # an uncleaned roast is fine
        self.assertNotEqual(cm.exception.code, 0)

    def test_several_trees_are_counted_in_one_call(self):
        items = [("archive", "root://cmseos.fnal.gov", "/store/x"),
                 ("published", "root://eosuser.cern.ch", "/eos/y")]
        s = roast._eos_counts_script(items, roast.proxy_candidates())
        self.assertIn("COUNT|archive|", s)
        self.assertIn("COUNT|published|", s)
        # each server gets its own credential block: CERN needs the FNAL ticket hidden, FNAL does not
        self.assertEqual(s.count("KRB5CCNAME=FILE:/dev/null"), 1)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_the_merged_count_script_parses(self):
        items = [("archive", "root://cmseos.fnal.gov", "/store/x"),
                 ("published", "root://eosuser.cern.ch", "/eos/y")]
        ok, msg = bash_ok(roast._eos_counts_script(items, roast.proxy_candidates()), "merged count")
        self.assertTrue(ok, msg)

    def test_the_auth_line_stays_one_line(self):
        """It is interpolated into dedent()ed templates; a bare continuation line breaks dedent."""
        self.assertEqual(len(roast._xrd_auth("root://eosuser.cern.ch", '"$PWD/p"').splitlines()), 1)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_a_copy_with_no_usable_credential_fails_loudly(self):
        """Rather than handing an expired proxy to EOS and getting 'unauthorized identity'."""
        s = roast._copy_script(fake_roast(), "~/prod/x/barista", "root://eosuser.cern.ch", "/eos/x",
                               roast.copy_settings("publish", CFG, fake_roast()))
        self.assertIn("no grid proxy with time left", s)

    def test_copy_script_fast_diff_and_direct_xrdcp(self):
        """Verify _copy_script uses fast in-memory diff and relies on direct xrdcp without slow xrdfs mkdir loop."""
        s = roast._copy_script(fake_roast(), "~/prod/x/barista", "root://eosuser.cern.ch", "/eos/x",
                               roast.copy_settings("publish", CFG, fake_roast()))
        self.assertNotIn("HAVE_DIRS", s)
        self.assertNotIn("by_depth", s)
        self.assertNotIn("concurrent.futures.ThreadPoolExecutor", s)
        self.assertNotIn("python mkdir failed", s)
        self.assertIn("print(p, file=f_out)", s)
        self.assertIn("python diff failed", s)
        self.assertIn("PAGE:", s)
        self.assertIn("-n 25", s)


class TestProxyPush(unittest.TestCase):
    """`roast proxy` copies the LPC proxy to the other hosts: falcon, Nautilus and ORCHARD have no
    VOMS client, and a stale proxy there fails a training hours in."""

    HOSTS = {
        "falcon": {"ssh": "u@falcon.phys.cmu.edu", "reference": "~/work/barista"},
        "orchard": {"gcloud": {"instance": "orchard-login-001", "zone": "us-central1-c", "project": "cmu-gpu-cloud"},
                    "reference": "~/barista"},
        "nautilus": {"namespace": "cms-cmu", "reference": "/workspace/users/u/barista"},
    }

    def test_install_script_parses(self):
        bash_ok(roast._proxy_install_script(['"$HOME/.roast/x509_proxy"', "/a/b/proxy/x509_proxy"]), "proxy install")

    @unittest.skipUnless(BASH, "bash not available")
    def test_install_writes_private_copies_and_skips_missing_trees(self):
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "ref" / "proxy"
            ref.mkdir(parents=True)
            (ref / "x509_proxy").write_text("old")
            os.link(ref / "x509_proxy", Path(d) / "linked")      # a checkout hard-links the reference proxy
            paths = [shlex.quote(f"{d}/.roast/x509_proxy"), shlex.quote(str(ref / "x509_proxy")),
                     shlex.quote(f"{d}/absent/proxy/x509_proxy")]
            res = subprocess.run([BASH, "-c", roast._proxy_install_script(paths)], input=b"PEM", capture_output=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((ref / "x509_proxy").read_text(), "PEM")
            self.assertEqual((Path(d) / "linked").read_text(), "old")     # replaced, not written through the link
            self.assertEqual(os.stat(f"{d}/.roast/x509_proxy").st_mode & 0o777, 0o600)
            self.assertFalse((Path(d) / "absent").exists())
            self.assertIn("skipped", res.stdout.decode())
            # a copy that outlives the incoming proxy is kept (openssl decides; a non-certificate is replaced)
            kept = subprocess.run([BASH, "-c", roast._proxy_install_script(paths[:1], 3600)], input=b"NEW", capture_output=True)
            self.assertEqual(kept.returncode, 0, kept.stderr)
            self.assertEqual(Path(f"{d}/.roast/x509_proxy").read_text(), "NEW")
            empty = subprocess.run([BASH, "-c", roast._proxy_install_script(paths)], input=b"", capture_output=True)
            self.assertNotEqual(empty.returncode, 0)                      # never install an empty proxy

    def test_transports(self):
        ssh, paths = roast._proxy_transport("falcon", self.HOSTS["falcon"])
        self.assertEqual((ssh[0], ssh[-1]), ("ssh", "u@falcon.phys.cmu.edu"))
        self.assertEqual(paths, ['"$HOME/.roast/x509_proxy"', '"$HOME/work/barista/proxy/x509_proxy"'])
        gc, paths = roast._proxy_transport("orchard", self.HOSTS["orchard"])
        self.assertEqual(gc[:4], ["gcloud", "compute", "ssh", "orchard-login-001"])
        self.assertIn("--tunnel-through-iap", gc)
        self.assertEqual(gc[-1], "--command")
        self.assertIn('"$HOME/barista/proxy/x509_proxy"', paths)
        k8s, paths = roast._proxy_transport("nautilus", self.HOSTS["nautilus"])
        self.assertIsNone(k8s[-1])
        self.assertIn("storage-helper", k8s)
        self.assertEqual(paths, ["/workspace/users/u/barista/proxy/x509_proxy"])   # no home on CephFS
        self.assertEqual(roast._proxy_transport("odd", {"cores": 1}), (None, []))

    def test_push_reaches_every_other_host_and_survives_a_dead_one(self):
        cfg = {"hosts": {"cmslpc": {"ssh": "u@cmslpc-el9.fnal.gov"}, **self.HOSTS}}
        calls = []

        def fake_run(prefix, script, input=None):
            calls.append((prefix[0], input))
            if input is None:                                   # the read from the source host
                return subprocess.CompletedProcess(prefix, 0, b"PEM", b"")
            rc = 255 if prefix[0] == "gcloud" else 0            # ORCHARD unreachable
            return subprocess.CompletedProcess(prefix, rc, b"wrote x", b"connection timed out")

        with patch.object(roast, "_proxy_run", fake_run), patch.object(roast, "_proxy_hours_left", return_value=100.0), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            failed = roast._proxy_push(cfg, "cmslpc")
        self.assertEqual(failed, 1)
        # source read once, then an install on every host: the source too, for its <reference>/proxy
        self.assertEqual([c[1] for c in calls], [None, b"PEM", b"PEM", b"PEM", b"PEM"])
        self.assertRegex(out.getvalue(), r"orchard\s+FAILED\s+connection timed out")
        self.assertRegex(out.getvalue(), r"falcon\s+ok")

    def test_push_refuses_an_expired_source(self):
        cfg = {"hosts": {"cmslpc": {"ssh": "u@cmslpc-el9.fnal.gov"}, **self.HOSTS}}
        with patch.object(roast, "_proxy_run", return_value=subprocess.CompletedProcess([], 0, b"PEM", b"")), \
                patch.object(roast, "_proxy_hours_left", return_value=-1), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            roast._proxy_push(cfg, "cmslpc")


class TestTrainOn(unittest.TestCase):
    """`roast new --train-on orchard` moves only the classifier trainings: the step's snakemake gets
    train_host=orchard and the classifier Snakefile swaps its train rule."""

    def script(self, r):
        step = r["steps"][0]
        with patch.object(roast, "user_paths", return_value={}):
            return roast._run_script(CFG, r, step, "/ck", 4, "", False)

    def test_train_host_reaches_snakemake(self):
        r = fake_roast(host="falcon", step_name="C")
        r["train_on"] = "orchard"
        self.assertIn("train_host=orchard", self.script(r))
        bash_ok(self.script(r), "run script with train_host")

    def test_default_trains_on_the_step_host(self):
        r = fake_roast(host="falcon", step_name="C")
        self.assertNotIn("train_host", self.script(r))
        r["train_on"] = ""                      # `--train-on host` clears it
        self.assertNotIn("train_host", self.script(r))

    def test_eval_host_reaches_snakemake(self):
        r = fake_roast(host="cmslpc", step_name="C")
        r["train_on"] = r["eval_on"] = "orchard"
        script = self.script(r)
        self.assertIn("train_host=orchard", script)
        self.assertIn("eval_host=orchard", script)

    def test_classifier_snakefile_has_the_orchard_eval_rules(self):
        smk = (REPO / "src" / "classifier" / "workflow" / "Snakefile").read_text()
        self.assertIn('if EVAL_HOST == "orchard":', smk)
        self.assertIn("ruleorder: evaluate_orchard > evaluate", smk)
        self.assertIn("ruleorder: evaluate_split_orchard > evaluate_split", smk)

    def test_classifier_snakefile_has_the_orchard_rule(self):
        smk = (REPO / "src" / "classifier" / "workflow" / "Snakefile").read_text()
        self.assertIn('if TRAIN_HOST == "orchard":', smk)
        self.assertIn("ruleorder: train_orchard > train", smk)
        self.assertIn("software/orchard/remote_train.py", smk)
        self.assertTrue((REPO / "software" / "orchard" / "remote_train.py").exists())


class TestCleanedRoastsCostNoSsh(unittest.TestCase):
    """The point of recording `cleaned`: status answers for finished work without a network call."""

    def setUp(self):
        self.r = fake_roast()
        self.r["cleaned"] = {"ts": "2026-10-06 09:00:00", "hosts": ["cmslpc"]}
        self.r["publish"] = {"url": "https://x.cern.ch/p/", "eos": "/eos/p", "ok": True}
        self.saved = (roast.load_config, roast.all_roasts, roast.ssh_run)
        roast.load_config = lambda: CFG
        roast.all_roasts = lambda: [self.r]
        def no_ssh(*a, **k):
            raise AssertionError("status contacted a host for a cleaned roast")
        roast.ssh_run = no_ssh

    def tearDown(self):
        roast.load_config, roast.all_roasts, roast.ssh_run = self.saved

    def run_status(self, **flags):
        args = argparse.Namespace(**{"id": None, "all": False, "detail": False,
                                     "summary": False, "active": False, **flags})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            roast.cmd_status(args)
        return re.sub(r"\033\[[0-9;]*m", "", buf.getvalue())

    def test_summary_shows_the_docs_link_without_ssh(self):
        out = self.run_status()
        self.assertIn("cleaned 2026-10-06", out)
        self.assertIn("/prod/" + FAKE_ID + "/", out)

    def test_detail_shows_the_links_and_how_to_rebuild(self):
        out = self.run_status(detail=True)
        self.assertIn("checkout removed", out)
        self.assertIn("https://x.cern.ch/p/", out)
        self.assertIn("checkout " + FAKE_ID, out)       # the command that brings it back

    def test_active_hides_them(self):
        self.assertNotIn(FAKE_ID, self.run_status(active=True))

    def test_docs_page_url_follows_mkdocs(self):
        self.assertTrue(roast.docs_page_url("x").endswith("/prod/x/"))
        self.assertTrue(roast.docs_page_url("x").startswith("https://"))


class TestCuppingNotesSweep(unittest.TestCase):
    """write_index() deletes pages whose roast is gone.  It must not delete the prose.

    The colleague guide lives in docs/prod so it sits in the same nav as the catalogue, and
    was once swept away silently -- taking the URL mailed to the collaboration with it.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = (roast.DOCS_PROD, roast.ROASTS)
        roast.DOCS_PROD = self.tmp / "prod"
        roast.ROASTS = self.tmp / "roasts"
        roast.DOCS_PROD.mkdir(parents=True)
        d = roast.ROASTS / FAKE_ID
        d.mkdir(parents=True)
        (d / "roast.json").write_text(json.dumps(fake_roast()))

    def tearDown(self):
        roast.DOCS_PROD, roast.ROASTS = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_handwritten_pages_survive_and_orphans_do_not(self):
        guide = roast.DOCS_PROD / "using_roast.md"
        guide.write_text("# Using roast\n")
        orphan = roast.DOCS_PROD / "gone_20250101_dead-beef.md"
        orphan.write_text("# a roast that no longer has a manifest\n")
        roast.write_index()
        self.assertTrue(guide.exists(), "the hand-written guide was swept away")
        self.assertFalse(orphan.exists(), "a page with no roast should be removed")
        self.assertTrue((roast.DOCS_PROD / "index.md").exists())

    def test_every_handwritten_page_is_tracked_not_ignored(self):
        """A page the sweep spares must also be committed, or CI rebuilds without it."""
        root = Path(__file__).resolve().parents[2]
        if not (root / ".git").exists() or shutil.which("git") is None:
            self.skipTest("no git checkout, or no git (the CI image is python:slim)")
        for stem in roast.HANDWRITTEN_PAGES - {"index"}:
            rel = f"docs/prod/{stem}.md"
            self.assertTrue((root / rel).exists(), f"{rel} is listed as hand-written but missing")
            ignored = subprocess.run(["git", "check-ignore", "-q", rel], cwd=root).returncode == 0
            self.assertFalse(ignored, f"{rel} is hand-written but .gitignore excludes it")


class TestHelpers(unittest.TestCase):
    def test_rq_expands_a_leading_tilde_on_the_remote(self):
        self.assertEqual(roast.rq("~/work/x"), '"$HOME/work/x"')
        self.assertEqual(roast.rq("/abs/path"), "/abs/path")

    @unittest.skipIf(BASH is None, "bash not available")
    def test_rq_keeps_substitutions_inert(self):
        # ~ must expand on the remote, but nothing else in the path may be evaluated.
        quoted = roast.rq("~/a$(whoami)`id`")
        out = subprocess.run([BASH, "-c", f"printf %s {quoted}"], text=True, capture_output=True).stdout
        self.assertEqual(out, str(Path.home()) + "/a$(whoami)`id`")

    def test_gitlab_web_url_from_ssh_remote(self):
        self.assertEqual(roast.gitlab_web(GITLAB), "https://gitlab.cern.ch/cms-cmu/barista")
        self.assertEqual(roast.gitlab_web("git@github.com:o/r.git"), "https://github.com/o/r")

    def test_resolve_ssh_follows_the_pin_file(self):
        hc = dict(CFG["hosts"]["cmslpc"])
        self.assertEqual(roast.resolve_ssh(hc), "u@cmslpc307.fnal.gov")
        with tempfile.NamedTemporaryFile("w", suffix=".host", delete=False) as f:
            f.write("cmslpc999\n")
            hc["host_file"] = f.name
        try:
            self.assertEqual(roast.resolve_ssh(hc), "u@cmslpc999.fnal.gov")
        finally:
            os.unlink(f.name)


class TestCommandLine(unittest.TestCase):
    """Argparse wiring: every subcommand must parse its own flags.

    A greedy positional (nargs=REMAINDER) once swallowed a sibling option, so the
    subcommand refused a flag it declares.  --help exercises the parser cheaply.
    """

    SUBCOMMANDS = ["init", "new", "checkout", "submit", "resume", "status", "attach", "proxy",
                   "publish", "archive", "pourover", "pull", "index", "ls", "show", "rm"]

    def run_roast(self, *args):
        return subprocess.run([sys.executable, str(REPO / "src" / "tools" / "roast.py"), *args],
                              text=True, capture_output=True, cwd=REPO)

    def test_top_level_help(self):
        res = self.run_roast("--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for sub in self.SUBCOMMANDS:
            self.assertIn(sub, res.stdout, f"{sub} missing from the top-level help")

    def test_each_subcommand_help(self):
        for sub in self.SUBCOMMANDS:
            with self.subTest(subcommand=sub):
                res = self.run_roast(sub, "--help")
                self.assertEqual(res.returncode, 0, f"{sub} --help: {res.stderr.strip()}")
                self.assertIn("usage:", res.stdout)

    def test_unknown_subcommand_fails_cleanly(self):
        res = self.run_roast("frappuccino")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid choice", res.stderr)

    def test_bridges2_flags(self):
        res = self.run_roast("new", "--help")
        self.assertIn("--bridges2", res.stdout)
        res = self.run_roast("init", "--help")
        self.assertIn("--bridges2-user", res.stdout)

    def test_delta_flags(self):
        res = self.run_roast("new", "--help")
        self.assertIn("--delta", res.stdout)
        res = self.run_roast("init", "--help")
        self.assertIn("--delta-user", res.stdout)
        self.assertIn("--delta-project", res.stdout)


class TestStatusGrouping(unittest.TestCase):
    """Slurm jobs are reported under the step that submitted them.

    The step comes from whichever logs/<step>.log announced the job id, so two phases that
    both run a rule called `train` keep their own attempts instead of one hiding the other.
    """

    OUT = "\n".join([
        "STEP|C|exit=0|tmux=0|5 of 5 steps (100%) done|done",
        "STEP|D|running|tmux=1||Job 1 submitted",
        "SLURM|42722|D|rule_train|RUNNING|18:46|8:00:00|rogue02|8|62G|gres/mps:50|loss=0.47",
        "SLURMDONE|42442|C|rule_train|COMPLETED|04:35:59|",
        "SLURMDONE|42717|D|rule_train|FAILED|00:00:10|",
        "SLURMDONE|42429||classifier_batch|FAILED|00:00:05|",
        "SINFO|work*|2|mixed|gpu:1",
    ])

    def setUp(self):
        self.st = roast._parse_status(self.OUT)

    def test_steps_are_kept_in_order(self):
        self.assertEqual([n for n, _ in self.st["steps"]], ["C", "D"])

    def test_step_name_is_a_column_not_part_of_the_text(self):
        # cmd_status prints the name itself, so leaving it in the text would double it.
        for name, text in self.st["steps"]:
            self.assertFalse(text.startswith(name), f"{name!r} repeated in its own line text")

    def test_jobs_land_under_their_own_step(self):
        self.assertEqual([j["jid"] for j in self.st["done"]["C"]], ["42442"])
        self.assertEqual([j["jid"] for j in self.st["live"]["D"]], ["42722"])

    def test_a_rule_shared_by_two_steps_is_not_merged(self):
        # C's finished train must survive D's running train of the same rule name.
        c = roast._slurm_rows(self.st["live"].get("C", []), self.st["done"].get("C", []))
        d = roast._slurm_rows(self.st["live"].get("D", []), self.st["done"].get("D", []))
        self.assertIn("42442", "\n".join(c))
        self.assertIn("42722", "\n".join(d))
        self.assertNotIn("42442", "\n".join(d))

    def test_unattributed_jobs_go_to_the_empty_key(self):
        self.assertEqual([j["jid"] for j in self.st["done"][""]], ["42429"])

    def test_cluster_line_is_kept_aside(self):
        self.assertTrue(any("cluster" in e for e in self.st["extra"]))

    def test_missing_checkout_is_flagged(self):
        self.assertTrue(roast._parse_status("NOCHECKOUT")["nocheckout"])


class TestCondorAttribution(unittest.TestCase):
    """Condor workers are attributed to the step whose dask scheduler they serve.

    Spooling overwrites the submit directory, so the surviving identifier is the scheduler
    address in the worker's arguments, which the step log records when it starts one.
    """

    OUT = "\n".join([
        "STEP|MakeMixedData|exit=0|tmux=0|10 of 10|done",
        "CONDOR|MakeMixedData|tcp://1.2.3.4:10001|1|40",
        "CONDOR|MakeMixedData|tcp://1.2.3.4:10001|2|10",
        "CONDOR|?|tcp://9.9.9.9:10099|1|1000",
    ])

    def test_jobs_land_under_their_step(self):
        st = roast._parse_status(self.OUT)
        self.assertEqual(len(st["condor"]["MakeMixedData"]), 2)
        self.assertIn("?", st["condor"])

    def test_states_are_summed_per_scheduler(self):
        st = roast._parse_status(self.OUT)
        row = roast._condor_row(st["condor"]["MakeMixedData"])
        self.assertIn("50 workers", row)          # 40 idle + 10 running
        self.assertIn("40 idle", row)
        self.assertIn("10 running", row)

    def test_one_worker_is_singular(self):
        self.assertIn("1 worker ", roast._condor_row([{"sched": "-", "state": "2", "n": "1"}]))

    def test_held_jobs_are_flagged(self):
        row = roast._condor_row([{"sched": "-", "state": "5", "n": "7"}])
        self.assertIn("HELD", row)
        self.assertIn("\033[31m", row)           # held work needs to catch the eye

    def test_unknown_scheduler_is_not_printed_as_a_dash(self):
        self.assertNotIn("-", roast._condor_row([{"sched": "-", "state": "1", "n": "3"}]).split("3 idle")[-1])


class TestSlurmRowsSupersede(unittest.TestCase):
    """A retried rule must show the attempt that replaced the failure, not the failure.

    Snakemake resubmits failed rules and people retry jobs by hand, so the scheduler holds
    several job ids per rule; listing them all made a fixed rule look broken.
    """

    LIVE = ("jid", "rule", "state", "el", "lim", "node", "cpus", "mem", "tres", "tail")
    DONE = ("jid", "rule", "state", "el", "rss")

    def live(self, **kw):
        return dict({k: "" for k in self.LIVE}, **kw)

    def done(self, **kw):
        return dict({k: "" for k in self.DONE}, **kw)

    def render(self, live, done):
        return "\n".join(roast._slurm_rows(live, done))

    def test_latest_finished_attempt_wins(self):
        out = self.render([], [self.done(jid="41090", rule="rule_train", state="FAILED"),
                               self.done(jid="41095", rule="rule_train", state="COMPLETED")])
        self.assertIn("41095", out)
        self.assertNotIn("41090", out)
        self.assertIn("after 1 failed attempt", out)

    def test_a_live_attempt_supersedes_finished_ones(self):
        out = self.render([self.live(jid="41100", rule="rule_train", state="RUNNING")],
                          [self.done(jid="41090", rule="rule_train", state="FAILED")])
        self.assertIn("41100", out)
        self.assertNotIn("41090", out)

    def test_an_unretried_failure_is_still_reported(self):
        out = self.render([], [self.done(jid="41099", rule="rule_analyze", state="FAILED")])
        self.assertIn("41099", out)
        self.assertIn("FAILED", out)

    def test_other_rules_are_untouched(self):
        out = self.render([], [self.done(jid="41090", rule="rule_train", state="FAILED"),
                               self.done(jid="41095", rule="rule_train", state="COMPLETED"),
                               self.done(jid="41096", rule="rule_evaluate", state="COMPLETED")])
        self.assertIn("41096", out)
        self.assertIn("evaluate", out)

    def test_rule_prefix_is_stripped(self):
        out = self.render([], [self.done(jid="1", rule="rule_plot_weights", state="COMPLETED")])
        self.assertIn("plot_weights", out)
        self.assertNotIn("rule_plot_weights", out)


@unittest.skipIf(BASH is None or shutil.which("tac") is None, "needs bash and tac (GNU coreutils)")
class TestStatusScriptBehaviour(unittest.TestCase):
    """The status script runs on the host; execute it here against a fake checkout.

    "running" must mean a live snakemake driver, not merely "no exit file yet":
    a driver killed by a node reboot or by oomd used to read as running forever.
    """

    def classify(self, log=None, exit_code=None):
        r = fake_roast()
        with tempfile.TemporaryDirectory() as d:
            if log is not None:
                (Path(d) / "logs").mkdir()
                (Path(d) / "logs" / "B.log").write_text(log)
                if exit_code is not None:
                    (Path(d) / "logs" / "B.exit").write_text(f"{exit_code}\n")
            script = roast._status_script(r, d, r["steps"], "cmslpc")
            res = subprocess.run([BASH], input=script, text=True, capture_output=True, cwd=d)
            for line in res.stdout.splitlines():
                if line.startswith("STEP|"):
                    return line.split("|")[2]
        return None

    def test_not_started(self):
        self.assertEqual(self.classify(), "not started")

    def test_finished_reports_its_exit_code(self):
        self.assertEqual(self.classify(log="=== roast x step B start now ===\ndone\n", exit_code=0), "exit=0")
        self.assertEqual(self.classify(log="=== roast x step B start now ===\nboom\n", exit_code=1), "exit=1")

    def test_dead_driver_after_a_failed_job_is_an_error_not_running(self):
        log = ("=== roast x step B start now ===\n"
               "Error in rule analysis_dataset:\n"
               "WorkflowError:\nAt least one job did not complete successfully.\n")
        self.assertEqual(self.classify(log=log), "error")

    def test_dead_driver_with_no_error_is_stalled(self):
        self.assertEqual(self.classify(log="=== roast x step B start now ===\nquietly gone\n"), "stalled")

    def test_only_the_latest_run_segment_is_inspected(self):
        # An old failure followed by a clean restart must not colour the current run.
        log = ("=== roast x step B start old ===\nWorkflowError:\n"
               "=== roast x step B exit 1 old ===\n"
               "=== roast x step B start now ===\nall good\n")
        self.assertEqual(self.classify(log=log), "stalled")


class TestRoastCommit(unittest.TestCase):
    def test_default_commit_message_empty(self):
        r = fake_roast()
        msg = roast._default_commit_message(r)
        self.assertEqual(msg, f"roast {FAKE_ID}: update manifest and configuration")

    def test_default_commit_message_with_steps_and_publish(self):
        r = fake_roast()
        r["history"] = [
            {"event": "exit", "step": "B", "code": 0},
            {"event": "exit", "step": "C", "code": 0},
        ]
        r["archive"] = {"ok": True, "eos": "root://cmseos.fnal.gov/store/..."}
        r["publish"] = {"ok": True, "url": "https://..."}
        msg = roast._default_commit_message(r)
        self.assertEqual(msg, f"roast {FAKE_ID}: steps B,C done; archived; published")

    def test_cmd_commit_flow(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo, check=True)
            (repo / "run_container").touch()
            (repo / "coffea4bees").mkdir()
            (repo / "initial.txt").write_text("init\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True)

            rid = "mytest_20261015_1234567-abcdef0"
            rdir = repo / "roasts" / rid
            rdir.mkdir(parents=True)
            manifest = fake_roast()
            manifest["id"] = rid
            (rdir / "roast.json").write_text(json.dumps(manifest))

            (repo / "unrelated.txt").write_text("do not commit\n")

            orig_root, orig_roasts = roast.ROOT, roast.ROASTS
            try:
                roast.ROOT = repo
                roast.ROASTS = repo / "roasts"

                # 1. Dry run
                args = argparse.Namespace(id=rid, message=None, push=False, remote="origin", dry_run=True)
                roast.cmd_commit(args)
                status = subprocess.run(["git", "status", "--porcelain", "--", f"roasts/{rid}"], cwd=repo, check=True, capture_output=True, text=True).stdout
                self.assertIn(f"roasts/{rid}", status)

                # 2. Real commit with custom message
                args = argparse.Namespace(id=rid, message="add Phase B", push=False, remote="origin", dry_run=False)
                roast.cmd_commit(args)

                log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
                self.assertEqual(log, f"roast {rid}: add Phase B")

                status2 = subprocess.run(["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True).stdout
                self.assertNotIn("roasts/", status2)
                self.assertIn("?? unrelated.txt", status2)

                # 3. Calling commit again reports nothing to commit
                roast.cmd_commit(args)

            finally:
                roast.ROOT = orig_root
                roast.ROASTS = orig_roasts


class TestNautilusStepWorkers(unittest.TestCase):
    """roast status counts only this roast's step's worker pods in the shared namespace."""

    def test_is_step_worker(self):
        import hashlib
        r = {"id": "HH4b_bkg_syst_x_20261016_216b94a-27afcdb"}
        h = hashlib.sha256(r["id"].encode()).hexdigest()[:6]
        jname = f"roast-hh4b-bkg-syst-x-{h}-bkg-c"

        def pod(name, **labels):
            return {"metadata": {"name": name, "labels": labels}}

        mine = pod(f"smk-{h}-train-1-abc123-qtngz", roast=r["id"], step="BKG_C", app="roast-worker")
        other_roast = pod("smk-aa78bd-train-13-b06b12-wndc5", roast="analysis_ttHbb_other", step="bkg_syst_C")
        other_step = pod(f"smk-{h}-train-1-abc123-zzzzz", roast=r["id"], step="D")
        no_step_label = pod(f"smk-{h}-evaluate-2-def456-aaaaa", roast=r["id"])
        unlabelled_mine = pod(f"smk-{h}-train-3-ghi789-bbbbb")
        unlabelled_other = pod("smk-aa78bd-train-13-b06b12-ccccc")
        orchestrator = pod(f"{jname}-wv7nf", roast=r["id"], step="BKG_C")

        self.assertTrue(roast._is_step_worker(mine, r, "BKG_C", jname))
        self.assertFalse(roast._is_step_worker(other_roast, r, "BKG_C", jname))
        self.assertFalse(roast._is_step_worker(other_step, r, "BKG_C", jname))
        self.assertTrue(roast._is_step_worker(no_step_label, r, "BKG_C", jname))
        self.assertTrue(roast._is_step_worker(unlabelled_mine, r, "BKG_C", jname))
        self.assertFalse(roast._is_step_worker(unlabelled_other, r, "BKG_C", jname))
        self.assertFalse(roast._is_step_worker(orchestrator, r, "BKG_C", jname))


class TestNautilusCodeSync(unittest.TestCase):
    """roast _sync_nautilus_code streams exact code at pinned SHAs and purges ghost files."""

    @patch.object(roast.subprocess, "run")
    @patch.object(roast.subprocess, "Popen")
    @patch.object(roast, "sh")
    def test_sync_nautilus_code_invokes_git_archive_and_clean(self, mock_sh, mock_popen, mock_run):
        mock_popen_instance = MagicMock()
        mock_popen_instance.stdout = MagicMock()
        mock_popen_instance.communicate.return_value = (b"", b"")
        mock_popen_instance.returncode = 0
        mock_popen.return_value = mock_popen_instance

        cfg = {"hosts": {"nautilus": {"namespace": "cms-cmu"}}}
        r = {
            "id": "test_roast_20261024_1111111-2222222",
            "barista": {"sha": "1111111222222223333333444444445555555556"},
            "coffea4bees": {"sha": "2222222333333334444444455555555566666667"},
        }
        ckpt = "/workspace/users/testuser/prod/test_roast"

        with tempfile.TemporaryDirectory() as tmp_root:
            tmp_root_path = Path(tmp_root)
            (tmp_root_path / "src").mkdir(parents=True)
            (tmp_root_path / "coffea4bees").mkdir(parents=True)
            with patch.object(roast, "ROOT", tmp_root_path):
                roast._sync_nautilus_code(cfg, r, ckpt)

        # 1. Verify atomic rename and rm -rf was called on clean_dirs (including src, software, bin, and coffea4bees)
        sh_cmds = [" ".join(call[0][0]) for call in mock_sh.call_args_list]
        for path in [f"{ckpt}/src", f"{ckpt}/software", f"{ckpt}/bin", f"{ckpt}/coffea4bees"]:
            self.assertTrue(any(path in cmd and "rm -rf" in cmd for cmd in sh_cmds), f"{path} was not cleaned")

        # 2. Verify git archive was called for barista with pinned sha shipping repo (excluding roasts)
        barista_archive_call = mock_popen.call_args_list[0]
        args_barista = barista_archive_call[0][0]
        self.assertEqual(args_barista[:3], ["git", "archive", "--format=tar.gz"])
        self.assertIn(r["barista"]["sha"], args_barista)
        self.assertIn(":!roasts", args_barista)

        # 3. Verify tar -xzf was run for barista via kubectl Popen
        barista_tar_call = mock_popen.call_args_list[1]
        args_tar1 = barista_tar_call[0][0]
        self.assertIn("tar", args_tar1)
        self.assertIn("-xzf", args_tar1)
        self.assertIn(ckpt, args_tar1)

        # 4. Verify git archive was called for coffea4bees with pinned sha
        c4b_archive_call = mock_popen.call_args_list[2]
        args_c4b = c4b_archive_call[0][0]
        self.assertEqual(args_c4b[:3], ["git", "archive", "--format=tar.gz"])
        self.assertIn(r["coffea4bees"]["sha"], args_c4b)

        # 5. Verify tar -xzf was run for coffea4bees via kubectl Popen
        c4b_tar_call = mock_popen.call_args_list[3]
        args_tar2 = c4b_tar_call[0][0]
        self.assertIn("tar", args_tar2)
        self.assertIn("-xzf", args_tar2)
        self.assertIn(f"{ckpt}/coffea4bees", args_tar2)

        self.assertEqual(len(mock_popen.call_args_list), 4)
        mock_run.assert_not_called()

    @patch.object(roast.subprocess, "run")
    @patch.object(roast.subprocess, "Popen")
    @patch.object(roast, "sh")
    def test_sync_nautilus_code_skips_coffea4bees_when_not_present(self, mock_sh, mock_popen, mock_run):
        mock_popen_instance = MagicMock()
        mock_popen_instance.stdout = MagicMock()
        mock_popen_instance.communicate.return_value = (b"", b"")
        mock_popen_instance.returncode = 0
        mock_popen.return_value = mock_popen_instance

        cfg = {"hosts": {"nautilus": {"namespace": "cms-cmu"}}}
        r = {
            "id": "test_roast_20261024_1111111-2222222",
            "barista": {"sha": "1111111222222223333333444444445555555556"},
            "coffea4bees": {"sha": "2222222333333334444444455555555566666667"},
        }
        ckpt = "/workspace/users/testuser/prod/test_roast"

        with tempfile.TemporaryDirectory() as tmp_root:
            tmp_root_path = Path(tmp_root)
            (tmp_root_path / "src" / "tools").mkdir(parents=True)
            with patch.object(roast, "ROOT", tmp_root_path):
                roast._sync_nautilus_code(cfg, r, ckpt)

        # Barista is synced (1 git archive + 1 tar Popen = 2 calls), coffea4bees is skipped
        self.assertEqual(len(mock_popen.call_args_list), 2)
        mock_run.assert_not_called()


class TestSummaryRoastIndexHtml(unittest.TestCase):
    def test_generate_roast_index_html(self):
        r = fake_roast()
        r["analysis"] = "HH4b"
        r["publish"] = {"ok": True, "ts": "2026-10-24 12:00:00"}
        pages = [
            "output/nominal_run3/PhaseB/plots/index.html",
            "output/nominal_run3/PhaseB/cutflow_Run3_2024.html",
            "output/nominal_run3/PhaseC/summary.html",
            "output/nominal_run3/PhaseC_4_FvT_closure/plots_FvT_closure/index.html",
            "output/nominal_run3/PhaseC_4_FvT_closure/plots_ttbar_MC_vs_d3/index.html",
            "output/nominal_run3/PhaseF_1_analysis/plots_SvB_MA/index.html",
            "output/nominal_run3/PhaseF_1_analysis/hist_crosscheck_ttHbb.html",
            "output/nominal_run3/PhaseF_1_analysis/cutflow_crosscheck_ttHbb.html",
        ]
        html_out = roast.generate_roast_index_html(r, pages)
        self.assertIn(r["id"], html_out)
        self.assertIn("PhaseB", html_out)
        self.assertIn("cutflow_Run3_2024", html_out)
        self.assertIn("summary.html", html_out)
        self.assertIn("barista", html_out)
        self.assertIn("coffea4bees", html_out)
        # Galleries section & cards
        self.assertIn("Key Visual Plot Galleries", html_out)
        self.assertIn("FvT Closure Gallery", html_out)
        self.assertIn("ttbar MC vs d3 (4b) Gallery", html_out)
        # Featured Primary Analysis Results (Analysis & SvB Plots Gallery replaces Cutflow Cross-Check)
        self.assertIn("Analysis &amp; SvB Plots Gallery", html_out)
        self.assertIn("Open Gallery ↗", html_out)
        self.assertIn("Histogram Cross-Check (F vs C.4)", html_out)
        self.assertNotIn("Cutflow Cross-Check (F vs C.4)", html_out)
        primary_block = html_out.split("Primary Analysis Results", 1)[1].split("Key Visual Plot Galleries", 1)[0]
        self.assertIn("plots_SvB_MA/index.html", primary_block)
        self.assertNotIn("cutflow_crosscheck_ttHbb.html", primary_block)
        self.assertIn("cutflow_crosscheck_ttHbb.html", html_out)
        # Open by default details
        self.assertIn('<details class="card" open style="margin-top: 1rem;">', html_out)
        self.assertIn("roast.json", html_out)
        self.assertIn("config.yml", html_out)
        self.assertIn("badge-success", html_out)
        self.assertIn("Published", html_out)

    def test_generate_roast_index_html_jcm_galleries(self):
        r = fake_roast()
        r["analysis"] = "ttHbb"
        r["publish"] = {"ok": True, "ts": "2026-11-24 12:00:00"}
        pages = [
            "output/ttHbb/PhaseB_1_computeJCM/JCM_2024_v2/index.html",
            "output/ttHbb/PhaseB_1_computeJCM/plots_wJCM/index.html",
            "output/ttHbb/computeJCM/JCM_2024_v2/index.html",
            "output/ttHbb/computeJCM/plots_noJCM/index.html",
            "output/ttHbb_bkg_syst/bkg_syst_A_1_mixed_jcm/JCM_mixeddata/index.html",
            "output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/index.html",
            "output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/test_v0_closure/plots/index.html",
            "output/mix/M3/JCM_mixeddata/index.html",
            "output/mvd/V1/JCM_mixeddata_tight/index.html",
            "output/Run3/jcm/index.html",
        ]
        html_out = roast.generate_roast_index_html(r, pages)
        self.assertIn("JCM Fit Plots Gallery", html_out)
        self.assertIn("JCM Validation Gallery (wJCM)", html_out)
        self.assertIn("Pre-JCM Plots Gallery (noJCM)", html_out)
        self.assertIn("JCM Fit Plots Gallery (JCM_mixeddata)", html_out)
        self.assertIn("Subsample JCM Fit Plots Gallery", html_out)
        self.assertIn("Subsample JCM Closure Gallery", html_out)
        self.assertIn("JCM Fit Plots Gallery (JCM_mixeddata_tight)", html_out)
        for tag in ("Phase B.1", "Stage A.1", "Stage B.1", "Stage M.3", "Stage V.1"):
            self.assertIn(tag, html_out)
        for p in pages:
            self.assertIn(p, html_out)

    def test_generate_roast_index_html_phase_cd_and_f_cleanup(self):
        r = fake_roast()
        r["analysis"] = "ttHbb"
        r["publish"] = {"ok": True, "ts": "2026-11-24 12:00:00"}
        pages = [
            "output/ttHbb/PhaseC_FvT/training_summary.html",
            "output/ttHbb/PhaseC_FvT/plots/index.html",
            "output/ttHbb/PhaseC_FvT/plots/analyze/index.html",
            "output/ttHbb/PhaseC_FvT/plots/analyze/HCR/index_group_1.html",
            "output/ttHbb/PhaseC_4_FvT_closure/plots_ttbar_MC_vs_d3/index.html",
            "output/ttHbb/PhaseD_SvB/plots/index.html",
            "output/ttHbb/PhaseD_SvB/plots/analyze/index.html",
            "output/ttHbb/PhaseD_SvB_MA/plots/index.html",
            "output/ttHbb/PhaseF_1_analysis/plots_ttbar_MC_vs_d3/index.html",
            "output/ttHbb/PhaseF_1_analysis/plots_ttbar3b_MC_vs_d3/index.html",
        ]
        html_out = roast.generate_roast_index_html(r, pages)
        self.assertIn("FvT Training &amp; Input Plots Gallery", html_out)
        self.assertIn("SvB Training &amp; Input Plots Gallery (PhaseD_SvB)", html_out)
        self.assertIn("SvB Training &amp; Input Plots Gallery (PhaseD_SvB_MA)", html_out)
        self.assertNotIn("PhaseC_FvT Loss &amp; ROC Report", html_out)
        self.assertIn("PhaseD_SvB Loss &amp; ROC Report", html_out)
        self.assertNotIn("PhaseC_FvT diagnostic plots gallery", html_out)
        self.assertNotIn("index_group_1.html", html_out)
        self.assertIn('<div class="featured-tag">Phase F.1</div>', html_out)

    def test_generate_roast_index_html_bkg_syst_cleanup(self):
        r = fake_roast(step_name="BKG_AB")
        r["id"] = "ttHbb_bkg_syst_declib16nc_20261113_aaaaaaa-bbbbbbb"
        r["analysis"] = "ttHbb"
        r["steps"] = [
            {"name": "BKG_AB", "host": "cmslpc", "snakefile": "coffea4bees/workflows/Snakefile_bkg_syst_AB.smk", "targets": "", "extra": ""},
            {"name": "BKG_C4", "host": "cmslpc", "snakefile": "coffea4bees/workflows/Snakefile_bkg_syst_C_4_closure.smk", "targets": "", "extra": ""},
        ]
        r["publish"] = {"ok": True, "ts": "2026-11-25 12:00:00"}
        pages = [
            "logs/BKG_AB_summary.txt",
            "logs/BKG_C4_rulegraph.svg",
            "logs/BKG_C4_summary.txt",
            f"roasts/{r['id']}/index.html",
            f"output/{r['id']}/bkg_syst_A_3_process_subsamples/validation/plots/index.html",
            f"output/{r['id']}/bkg_syst_B_1_computeJCM/index.html",
            f"output/{r['id']}/bkg_syst_B_1_computeJCM/test_v0_closure/plots/index.html",
            f"output/{r['id']}/bkg_syst_B_1_computeJCM/test_v0_closure/cutflow_noJCM.html",
            f"output/{r['id']}/bkg_syst_B_1_computeJCM/test_v0_closure/cutflow_wJCM.html",
            f"output/{r['id']}/bkg_syst_C_FvT/training_summary.html",
            f"output/{r['id']}/bkg_syst_C_FvT/models/mix_0/yields.html",
            f"output/{r['id']}/bkg_syst_C_FvT/models/mix_0/plots/index.html",
            f"output/{r['id']}/bkg_syst_C_FvT/models/mix_0/plots/analyze/index.html",
            f"output/{r['id']}/bkg_syst_C_FvT/models/mix_0/plots/analyze/HCR/index_group_1.html",
            f"output/{r['id']}/bkg_syst_C_4_closure/cutflow_FvT_closure.html",
            f"output/{r['id']}/bkg_syst_C_4_closure/ttbar_MC_vs_d3_cutflow.html",
            f"output/{r['id']}/bkg_syst_C_4_closure/plots_FvT_closure/index.html",
            f"output/{r['id']}/bkg_syst_F_1_analysis/hist_crosscheck_bkg_syst_F_1.html",
            f"output/{r['id']}/bkg_syst_F_1_analysis/plots/gallery.html",
            f"output/{r['id']}/bkg_syst_F_2_run_two_stage_closure/closure_summary.html",
            f"output/{r['id']}/bkg_syst_F_2_run_two_stage_closure/summary_SvB.html",
            f"output/{r['id']}/bkg_syst_F_3_stats/summary.html",
            f"output/{r['id']}/bkg_syst_F_4_stats_mixeddata/summary.html",
        ]

        saved_roasts, tmp_roasts = roast.ROASTS, Path(tempfile.mkdtemp())
        roast.ROASTS = tmp_roasts
        self.addCleanup(lambda: (setattr(roast, "ROASTS", saved_roasts), shutil.rmtree(tmp_roasts)))
        (tmp_roasts / r["id"]).mkdir()
        (tmp_roasts / r["id"] / "config.yml").write_text(
            "phase_e_fvt:\n  plot_inputs: false\n  plot_weights: false\n"
        )

        html_out = roast.generate_roast_index_html(r, pages)

        primary_block = html_out.split("Primary Analysis Results", 1)[1].split("Key Visual Plot Galleries", 1)[0]
        self.assertIn('<div class="featured-tag">Stage C</div>', primary_block)
        self.assertIn("FvT Training Summary (16 Models)", primary_block)
        self.assertIn("Cross-sample AUCs, loss curves, and overtraining evaluation metrics", primary_block)
        self.assertIn('<div class="featured-tag">Stage F.1</div>', primary_block)
        self.assertIn("Histogram Cross-Check (F vs C.4)", primary_block)
        self.assertIn("match Stage C.4", primary_block)
        self.assertNotIn("match Phase C.4", primary_block)
        self.assertIn("Analysis &amp; SvB Plots Gallery", primary_block)
        self.assertIn("bkg_syst_F_1_analysis/plots/gallery.html", primary_block)
        self.assertIn("Open Gallery ↗", primary_block)

        gallery_block = html_out.split("Key Visual Plot Galleries", 1)[1].split("FvT Subsample Models", 1)[0]
        self.assertIn("Subsample Validation Plots Gallery", gallery_block)
        self.assertIn('<div class="featured-tag">Stage A.3</div>', gallery_block)
        self.assertIn("Subsample JCM Fit Plots Gallery", gallery_block)
        self.assertIn("Subsample JCM Closure Gallery", gallery_block)
        self.assertEqual(gallery_block.count('<div class="featured-tag">Stage B.1</div>'), 2)

        models_block = html_out.split("FvT Subsample Models", 1)[1].split("Stage C — FvT Classifier", 1)[0]
        self.assertNotIn("Group Breakdown", models_block)
        self.assertNotIn("Training Plots", models_block)
        self.assertNotIn("Plots ↗", models_block)
        self.assertNotIn("index_group_1.html", models_block)
        self.assertIn("Yields ↗", models_block)
        self.assertIn("Loss & ROC ↗", models_block)

        # Duplicate featured dashboards/galleries are excluded from Stage A / Stage F / Stage B / Stage C boxes
        self.assertNotIn("Stage F —", html_out)
        self.assertNotIn("Stage A —", html_out)
        self.assertNotIn("bkg_syst_F_1_analysis plots gallery", html_out)
        self.assertIn("Cutflow noJCM", html_out)
        self.assertIn("Cutflow wJCM", html_out)
        self.assertIn("Cutflow FvT Closure", html_out)
        self.assertIn("ttbar MC vs d3 Cutflow", html_out)
        self.assertNotIn("Interactive Results &amp; Galleries", html_out)
        self.assertIn('href="logs/BKG_C4_rulegraph.svg"', html_out)
        self.assertIn('href="logs/BKG_AB_summary.txt"', html_out)

        # When plot_inputs is enabled in config.yml, the Training Plots column is retained
        (tmp_roasts / r["id"] / "config.yml").write_text(
            "phase_e_fvt:\n  plot_inputs: true\n  plot_weights: false\n"
        )
        html_with_plots = roast.generate_roast_index_html(r, pages)
        models_with_plots = html_with_plots.split("FvT Subsample Models", 1)[1].split("Stage C — FvT Classifier", 1)[0]
        self.assertIn("Training Plots", models_with_plots)
        self.assertIn("Plots ↗", models_with_plots)

        ps = roast.copy_settings("publish", CFG, r)
        copy_sh = roast._copy_script(r, "~/prod/x/barista", "root://eosuser.cern.ch", "/eos/user/u/www/r", ps)
        self.assertIn("!/^roasts\\//", copy_sh)

    def test_copy_script_dedups_intra_output_symlinks_only(self):
        import re
        import subprocess

        r = fake_roast()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext = root / "external_stage"
            ext.mkdir(parents=True)
            (ext / "ext.html").write_text("ext")
            canon_dir = root / "output" / "ttHbb" / "PhaseC_4_FvT_closure"
            (canon_dir / "plots").mkdir(parents=True)
            (canon_dir / "a.html").write_text("canon")
            (canon_dir / "plots" / "a.png").write_text("canon-png")
            os.symlink("PhaseC_4_FvT_closure", root / "output" / "ttHbb" / "FvT_closure")
            os.symlink(str(ext), root / "output" / "ttHbb" / "linked_ext")
            impacts_dir = root / "output" / "ttHbb" / "PhaseF_2_stats" / "impacts"
            impacts_dir.mkdir(parents=True)
            (impacts_dir / "datacard_impacts_page1.png").write_text("impacts")
            os.symlink("datacard_impacts_page1.png", impacts_dir / "datacard_impacts.png")

            ps = {"include": ["*.html", "*.png"], "exclude": [], "max_mb": 0}
            script = roast._copy_script(
                r, str(root), "root://eosuser.cern.ch", "/eos/user/u/www/r", ps, dry_run=True
            )
            m = re.search(r"python3 -c '(\nimport os, sys.*?)' \"\$LIST\"", script, re.S)
            self.assertIsNotNone(m)
            dedup_py = m.group(1)
            list_file = root / "files.txt"
            res = subprocess.check_output(
                ["bash", "-c", 'find -L output -type f \\( -name "*.html" -o -name "*.png" \\) -print | sort -u > "$1"', "_", str(list_file)],
                cwd=root,
                text=True,
            )
            subprocess.check_call(["python3", "-c", dedup_py, str(list_file)], cwd=root)
            kept = set(list_file.read_text().splitlines())
            self.assertEqual(
                kept,
                {
                    "output/ttHbb/PhaseC_4_FvT_closure/a.html",
                    "output/ttHbb/PhaseC_4_FvT_closure/plots/a.png",
                    "output/ttHbb/linked_ext/ext.html",
                    "output/ttHbb/PhaseF_2_stats/impacts/datacard_impacts_page1.png",
                    "output/ttHbb/PhaseF_2_stats/impacts/datacard_impacts.png",
                },
            )


class TestSyncNautilusPublishMode(unittest.TestCase):
    @patch.object(roast, "_ensure_storage_helper")
    @patch.object(roast.subprocess, "Popen")
    def test_sync_nautilus_excludes_heavy_data_in_publish_mode(self, mock_popen, mock_ensure_helper):
        p1_mock = MagicMock()
        p1_mock.stdout = MagicMock()
        p2_mock = MagicMock()
        p2_mock.returncode = 0
        p2_mock.communicate.return_value = (b"", b"")
        mock_popen.side_effect = [p1_mock, p2_mock]

        r = fake_roast()
        r["hosts"]["nautilus"] = {"checkout": "/workspace/users/u/barista"}
        r["hosts"]["cmslpc"] = {"checkout": "/uscms_data/d3/u/barista"}

        roast._sync_nautilus_to_host(CFG, r, "cmslpc", publish_mode=True)

        k8s_call = mock_popen.call_args_list[0][0][0]
        self.assertIn("-czf", k8s_call)
        self.assertIn("--exclude", k8s_call)
        self.assertIn("*.pt", k8s_call)
        self.assertIn("*.root", k8s_call)
        self.assertIn("*.parquet", k8s_call)

        ssh_call = mock_popen.call_args_list[1][0][0]
        self.assertIn("ssh", ssh_call)
        self.assertTrue(any("tar -xzf" in arg for arg in ssh_call))


class TestNautilusRenderOnly(unittest.TestCase):
    def setUp(self):
        self._saved_roasts = roast.ROASTS
        self._tmp = Path(tempfile.mkdtemp())
        roast.ROASTS = self._tmp
        self.addCleanup(lambda: (setattr(roast, "ROASTS", self._saved_roasts), shutil.rmtree(self._tmp)))

        self.r = fake_roast()
        self.r["steps"] = [
            {"name": "BKG_C", "host": "nautilus", "snakefile": "coffea4bees/workflows/Snakefile_bkg_syst_C.smk", "targets": "", "extra": ""},
        ]
        rdir = self._tmp / self.r["id"]
        rdir.mkdir()
        (rdir / "config.yml").write_text("label: test\noutput_path: output/test/\n")
        self.r["config"]["sha256"] = roast.sha256_file(rdir / "config.yml")
        (rdir / "roast.json").write_text(json.dumps(self.r))

        self.cfg = copy.deepcopy(CFG)
        self.cfg["hosts"]["nautilus"] = {
            "user": "testuser",
            "namespace": "cms-cmu",
            "base": "/workspace/users/testuser/prod",
            "reference": "/workspace/users/testuser/barista",
            "cores": 16,
        }

    @patch.object(roast, "sh")
    @patch.object(roast, "_ensure_storage_helper")
    @patch.object(roast, "_sync_nautilus_code")
    def test_checkout_nautilus_render_only_skips_kubectl(self, mock_sync, mock_helper, mock_sh):
        ckpt = f"/workspace/users/testuser/prod/{self.r['id']}/barista"
        roast._checkout_nautilus(self.cfg, self.r, ckpt, host="nautilus", render_only=True)

        mock_sh.assert_not_called()
        mock_helper.assert_not_called()
        mock_sync.assert_not_called()

        saved = json.loads((self._tmp / self.r["id"] / "roast.json").read_text())
        self.assertEqual(saved["hosts"]["nautilus"]["checkout"], ckpt)
        self.assertEqual(saved["history"][-1]["event"], "checkout")
        self.assertEqual(saved["history"][-1]["host"], "nautilus")

    @patch.object(roast, "sh")
    @patch.object(roast, "_ensure_storage_helper")
    @patch.object(roast, "_push_nautilus_proxy")
    @patch.object(roast, "_sync_nautilus_code")
    def test_submit_nautilus_render_only_renders_manifest_and_updates_roast(
        self, mock_sync, mock_proxy, mock_helper, mock_sh
    ):
        ckpt = f"/workspace/users/testuser/prod/{self.r['id']}/barista"
        self.r["hosts"]["nautilus"] = {"checkout": ckpt, "checked_out": "2026-12-12 10:00:00"}
        step = self.r["steps"][0]
        args = argparse.Namespace(
            id=self.r["id"], step="BKG_C", cores=16, extra="", targets="",
            dry_run=False, test=False, render_only=True,
        )

        roast._submit_nautilus(self.cfg, self.r, step, ckpt, 16, args, resume=False, targets="", host="nautilus")

        mock_sh.assert_not_called()
        mock_helper.assert_not_called()
        mock_proxy.assert_not_called()
        mock_sync.assert_not_called()

        manifest_path = self._tmp / self.r["id"] / "job_BKG_C.yaml"
        self.assertTrue(manifest_path.is_file())
        manifest_text = manifest_path.read_text()
        self.assertIn("namespace: cms-cmu", manifest_text)
        # Self-bootstrapping: starts in /workspace, creates checkout dir, fetches pinned archives if missing, unpacks config/roast.json
        self.assertIn("workingDir: /workspace", manifest_text)
        self.assertIn(f"mkdir -p {ckpt}/logs {ckpt}/roasts/{self.r['id']}", manifest_text)
        self.assertIn("[bootstrap] fetching barista", manifest_text)
        self.assertIn("[bootstrap] fetching coffea4bees", manifest_text)
        self.assertIn("base64.b64decode", manifest_text)
        # Verify NRP 20% resource rule: requests match limits (cpu 2, memory 4Gi)
        self.assertIn('limits:\n            cpu: "2"\n            memory: "4Gi"\n          requests:\n            cpu: "2"\n            memory: "4Gi"', manifest_text)

        saved = json.loads((self._tmp / self.r["id"] / "roast.json").read_text())
        runs = saved["steps"][0]["runs"]
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["namespace"], "cms-cmu")
        self.assertEqual(runs[0]["job_name"], roast._k8s_job_name(self.r, step))
        self.assertEqual(runs[0]["config_sha256"], self.r["config"]["sha256"][:12])


class TestDetectAnalysisAndChannels(unittest.TestCase):
    def test_default_is_hh4b(self):
        self.assertEqual(roast.detect_analysis(), "HH4b")
        self.assertEqual(roast.detect_analysis(r={}), "HH4b")

    def test_explicit_analysis_in_roast(self):
        self.assertEqual(roast.detect_analysis(r={"analysis": "ttHbb"}), "ttHbb")
        self.assertEqual(roast.detect_analysis(r={"analysis": "HH4b_lowpt"}), "HH4b_lowpt")

    def test_channel_in_roast_config_dict(self):
        self.assertEqual(roast.detect_analysis(r={"config": {"channel": "HH4b_lowpt"}}), "HH4b_lowpt")
        self.assertEqual(roast.detect_analysis(r={"config": {"analysis": "ttHbb"}}), "ttHbb")

    def test_heuristics_from_label_or_id(self):
        self.assertEqual(roast.detect_analysis(label="run3_lowpt_nominal"), "HH4b_lowpt")
        self.assertEqual(roast.detect_analysis(r={"id": "roast_tthbb_20260101_aaaa-bbbb"}), "ttHbb")
        self.assertEqual(roast.detect_analysis(r={"label": "nominal_hh4b"}), "HH4b")

    def test_cernbox_paths_templated_and_channels(self):
        eos, url = roast.cernbox_paths(CFG, analysis="HH4b_lowpt")
        self.assertIn("HH4b_lowpt", eos)
        self.assertIn("HH4b_lowpt", url)

    def test_checkout_path_templated(self):
        r = fake_roast()
        r["analysis"] = "HH4b_lowpt"
        ckpt = roast.checkout_path(CFG, r, "cmslpc")
        self.assertIn("nobackup/HH4b_lowpt/prod", ckpt)


class TestAutoDiscoveryDashboardSafetyNet(unittest.TestCase):
    def test_unregistered_summary_dashboard_is_featured(self):
        r = fake_roast()
        pages = [
            "output/nominal_run3/PhaseC/custom_fvt_divergence_summary.html",
        ]
        html_out = roast.generate_roast_index_html(r, pages)
        self.assertIn("Custom Fvt Divergence Summary", html_out)
        self.assertIn("Auto-discovered", html_out)

    def test_upstream_roasts_are_linked(self):
        """Upstream roasts' published pages are linked, including an upstream's own upstream."""
        saved, tmp = roast.ROASTS, Path(tempfile.mkdtemp())
        roast.ROASTS = tmp
        self.addCleanup(lambda: (setattr(roast, "ROASTS", saved), shutil.rmtree(tmp)))

        def manifest(rid, pages, upstream=()):
            (tmp / rid).mkdir()
            (tmp / rid / "roast.json").write_text(json.dumps({
                "id": rid, "inputs": {"upstream": [{"id": u} for u in upstream]},
                "publish": {"url": f"https://web.example/prod/{rid}/", "pages": pages}}))

        manifest("up_jcm", ["output/x/computeJCM/plots_wJCM/index.html", "roasts/up_jcm/index.html"])
        manifest("up_fvt", [
            "output/FvT_ttHbb_stitched/yields.html",
            "output/SvB_ttHbb_stitched/yields.html",
            "output/SvB_MA_ttHbb_stitched/plots/index.html",
            "output/SvB_ttHbb_stitched/plots/index.html",
            "output/x/FvT_closure/cutflow_FvT_closure.html",
        ], upstream=["up_jcm"])
        r = fake_roast()
        r["inputs"] = {"upstream": [{"id": "up_fvt"}, {"id": "not_here"}],
                       "refs": {"FvT": {"url": "u", "roast": "up_fvt"}}}

        ups = roast.upstream_published(r)
        self.assertEqual([u["id"] for u in ups], ["up_fvt", "not_here", "up_jcm"])
        self.assertEqual((ups[0]["refs"], ups[2]["via"]), (["FvT"], "up_fvt"))
        self.assertEqual(ups[2]["pages"], ["output/x/computeJCM/plots_wJCM/index.html"])

        html_out = roast.generate_roast_index_html(r, [])
        self.assertIn("Upstream Roasts", html_out)
        self.assertIn('href="https://web.example/prod/up_fvt/output/x/FvT_closure/cutflow_FvT_closure.html"', html_out)
        self.assertIn('href="https://web.example/prod/up_jcm/output/x/computeJCM/plots_wJCM/index.html"', html_out)
        self.assertIn("FvT_ttHbb_stitched / yields", html_out)
        self.assertIn("SvB_ttHbb_stitched / yields", html_out)
        self.assertIn("SvB_MA_ttHbb_stitched / plots gallery", html_out)
        self.assertIn("SvB_ttHbb_stitched / plots gallery", html_out)
        self.assertIn("not published", html_out)
        self.assertNotIn("Upstream Roasts", roast.generate_roast_index_html(fake_roast(), []))


class TestRegistryCopySettings(unittest.TestCase):
    def test_publish_settings_incorporate_registry_extras(self):
        r = fake_roast()
        ps = roast.copy_settings("publish", CFG, r)
        # Should include classifier_inputs exclude from workflows.yml
        self.assertTrue(any("classifier_inputs" in ex for ex in ps["exclude"]))


# ---------------------------------------------------------------------------
# CERN lxplus as a roast host
# ---------------------------------------------------------------------------
LXPLUS_HC = {
    "ssh": "u@lxplus.cern.ch", "prod_root": "/afs/cern.ch/work/u/user/{analysis}/prod",
    "reference": "/afs/cern.ch/work/u/user/barista", "cores": 8,
    "env": {"XDG_CACHE_HOME": "/tmp/$USER/xdg_cache", "PIXI_CACHE_DIR": "/tmp/$USER/pixi_cache",
            "BARISTA_LXPLUS_SITE": "/afs/cern.ch/work/u/user/barista/.lxplus_site"},
}
CFG_LXPLUS = {
    "hosts": {**CFG["hosts"], "lxplus": LXPLUS_HC},
    "cernbox": CFG["cernbox"],
    "eos": {"url": "root://eoscms.cern.ch", "path": "/eos/cms/store/group/g/user/{analysis}_prod"},
}


def lxplus_roast(step_name="B"):
    r = fake_roast(step_name=step_name)
    r["steps"][0]["host"] = "lxplus"
    r["hosts"] = {"lxplus": {"checkout": f"/afs/cern.ch/work/u/user/HH4b/prod/{FAKE_ID}/barista",
                             "ssh": "u@lxplus954.cern.ch"}}
    return r


class TestLxplusPhaseHosts(unittest.TestCase):
    """`roast new --lxplus` puts the whole chain on lxplus; the other flags keep their meaning."""

    def host(self, ph, registry_host, **flags):
        return roast._phase_host(argparse.Namespace(**flags), ph, registry_host)

    def test_every_phase_moves_to_lxplus(self):
        for ph, registry_host in (("A", "cmslpc"), ("B", "cmslpc"), ("C", "falcon"), ("C4", "cmslpc"),
                                  ("D", "falcon"), ("F", "cmslpc"), ("BKG_C", "falcon")):
            with self.subTest(phase=ph):
                self.assertEqual(self.host(ph, registry_host, lxplus=True), "lxplus")

    def test_other_hosts_are_left_alone(self):
        # a phase the registry puts on a kubernetes or HPC host was put there on purpose
        self.assertEqual(self.host("X", "nautilus", lxplus=True), "nautilus")

    def test_without_the_flag_nothing_changes(self):
        self.assertEqual(self.host("B", "cmslpc"), "cmslpc")
        self.assertEqual(self.host("C", "falcon"), "falcon")
        self.assertEqual(self.host("C", "falcon", bridges2=True), "bridges2")
        self.assertEqual(self.host("C", "falcon", cmslpc=True), "cmslpc")
        self.assertEqual(self.host("B", "cmslpc", bridges2=True), "cmslpc")

    def test_new_has_the_flag(self):
        self.assertIn("--lxplus", self.help_of("new"))
        self.assertIn("--no-port-check", self.help_of("checkout"))

    @staticmethod
    def help_of(cmd):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            roast.main([cmd, "--help"])
        return buf.getvalue()


class TestLxplusSsh(unittest.TestCase):
    def test_cern_targets_delegate_the_kerberos_ticket(self):
        opts = " ".join(roast.ssh_opts("u@lxplus954.cern.ch"))
        self.assertIn("GSSAPIAuthentication=yes", opts)
        self.assertIn("GSSAPIDelegateCredentials=yes", opts)     # no ticket on the far side, no AFS
        self.assertIn("StrictHostKeyChecking=accept-new", opts)  # a node the alias picked, never seen before
        self.assertIn("BatchMode=yes", opts)

    def test_other_targets_are_unchanged(self):
        for target in ("u@cmslpc307.fnal.gov", "u@falcon.phys.cmu.edu", ""):
            with self.subTest(target=target):
                opts = " ".join(roast.ssh_opts(target))
                self.assertNotIn("GSSAPI", opts)
                self.assertNotIn("StrictHostKeyChecking", opts)

    def test_git_pushes_to_cern_use_the_same_options(self):
        args = roast._git_ssh_args("u@lxplus954.cern.ch")
        self.assertEqual(args[0], "-c")
        self.assertTrue(args[1].startswith("core.sshCommand=ssh "))
        self.assertIn("GSSAPIDelegateCredentials=yes", args[1])
        self.assertEqual(roast._git_ssh_args("u@cmslpc307.fnal.gov"), [])

    def test_control_sockets_stay_off_afs(self):
        # AFS cannot hold unix sockets: with roast run from lxplus itself every ssh would fail
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"HOME": "/afs/cern.ch/user/u/user", "XDG_RUNTIME_DIR": tmp}):
                d = roast._ssh_control_dir()
            self.assertEqual(d, Path(tmp) / "roast-ssh")
            with patch.dict(os.environ, {"HOME": "/afs/cern.ch/user/u/user"}):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                d = roast._ssh_control_dir()
            self.assertFalse(str(d).startswith("/afs/"))
            with patch.dict(os.environ, {"HOME": tmp}):
                self.assertEqual(roast._ssh_control_dir(), Path(tmp) / ".ssh")

    def test_lxplus_is_a_gateway_host(self):
        # checkout records the node the round-robin alias handed out, as it does for cmslpc
        self.assertIn("lxplus", roast.GATEWAY_HOSTS)
        self.assertIn("cmslpc", roast.GATEWAY_HOSTS)
        r = lxplus_roast()
        self.assertEqual(roast.roast_ssh(CFG_LXPLUS, r, "lxplus"), "u@lxplus954.cern.ch")


class TestLxplusServiceHost(unittest.TestCase):
    """EOS listings, deletions and the grid proxy are handled from cmslpc, or from lxplus when
    that is where the roast (or the whole setup) lives."""

    def test_cmslpc_stays_the_default(self):
        self.assertEqual(roast.service_host(CFG), "cmslpc")
        self.assertEqual(roast.service_host(CFG_LXPLUS), "cmslpc")
        self.assertEqual(roast.service_host({"hosts": {}}), "cmslpc")

    def test_lxplus_when_it_is_the_only_one_set_up(self):
        cfg = json.loads(json.dumps(roast.DEFAULT_CONFIG))
        cfg["hosts"]["lxplus"]["ssh"] = "u@lxplus.cern.ch"        # cmslpc left as the <user> template
        self.assertEqual(roast.service_host(cfg), "lxplus")

    def test_template_hosts_are_not_contacted_for_the_proxy(self):
        cfg = json.loads(json.dumps(roast.DEFAULT_CONFIG))
        cfg["hosts"]["lxplus"]["ssh"] = "u@lxplus.cern.ch"
        cfg["hosts"]["lxplus"]["reference"] = "/afs/x/barista"
        self.assertTrue(roast._host_is_template(cfg["hosts"]["cmslpc"]))
        self.assertTrue(roast._host_is_template(cfg["hosts"]["nautilus"]))
        self.assertFalse(roast._host_is_template(cfg["hosts"]["lxplus"]))
        asked = []

        def fake_run(prefix, script, input=None):
            asked.append(" ".join(str(x) for x in prefix))
            return subprocess.CompletedProcess([], 1, b"", b"")
        with patch.object(roast, "_proxy_run", fake_run), contextlib.redirect_stdout(io.StringIO()):
            roast._proxy_check_others(cfg, "lxplus")
        self.assertEqual(asked, [])          # nothing but templates besides the source

    def test_the_host_a_roast_is_checked_out_on_wins(self):
        self.assertEqual(roast.service_host(CFG_LXPLUS, lxplus_roast()), "lxplus")
        self.assertEqual(roast.service_host(CFG_LXPLUS, fake_roast()), "cmslpc")


class TestEosArea(unittest.TestCase):
    """eos.path is written by `roast init` with an {analysis} placeholder: the workflow, the
    archive, `rm` and an upstream's namespace must all resolve it the same way."""

    def test_placeholder_is_resolved(self):
        self.assertEqual(roast.eos_area(CFG_LXPLUS, "ttHbb"), "/eos/cms/store/group/g/user/ttHbb_prod")
        self.assertEqual(roast.eos_area(CFG_LXPLUS, "HH4b"), "/eos/cms/store/group/g/user/HH4b_prod")

    def test_legacy_paths_follow_the_analysis(self):
        self.assertEqual(roast.eos_area(CFG, "HH4b"), "/store/user/u/HH4b_prod")
        self.assertEqual(roast.eos_area(CFG, "ttHbb"), "/store/user/u/ttHbb_prod")
        self.assertEqual(roast.eos_area(CFG, "HH4b_lowpt"), "/store/user/u/HH4b_lowpt_prod")

    def test_unset_or_template(self):
        self.assertEqual(roast.eos_area({"eos": {}}, "HH4b"), "")
        self.assertEqual(roast.eos_area({}, "HH4b"), "")
        self.assertEqual(roast.eos_area(roast.DEFAULT_CONFIG, "HH4b"), "")

    def test_workflow_and_upstream_agree(self):
        r = lxplus_roast()
        r["analysis"] = "ttHbb"
        prod = roast.user_paths(CFG_LXPLUS, r)["eos_prod"]
        self.assertEqual(prod, "root://eoscms.cern.ch//eos/cms/store/group/g/user/ttHbb_prod")
        self.assertEqual(roast._norm_url(roast._roast_eos(CFG_LXPLUS, r)), roast._norm_url(f"{prod}/{FAKE_ID}"))
        self.assertNotIn("{analysis}", roast._roast_eos(CFG_LXPLUS, r))


class TestLxplusScripts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rdir = roast.roast_dir(FAKE_ID)
        cls.rdir.mkdir(parents=True, exist_ok=True)
        (cls.rdir / "config.yml").write_text('label: "CI"\noutput_path: "output/CI/"\n')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.rdir, ignore_errors=True)

    def test_generated_bash_parses(self):
        r = lxplus_roast()
        ck = r["hosts"]["lxplus"]["checkout"]
        scripts = {
            "run script": roast._run_script(CFG_LXPLUS, r, r["steps"][0], ck, 8, "", False),
            "status script": roast._status_script(r, ck, r["steps"], "lxplus"),
            "tmux server": roast._lxplus_tmux_server_script(roast._tmux_session(r)),
            "credential refresh": roast._lxplus_refresh_script(),
            "port check": roast._lxplus_port_script(ck),
            "condor status": roast._LXPLUS_CONDOR_STATUS,
            "checkout": roast._checkout_script(LXPLUS_HC, r, ck),
        }
        for name, script in scripts.items():
            with self.subTest(script=name):
                ok, msg = bash_ok(script, name)
                self.assertTrue(ok, msg)

    def test_tmux_command_per_host(self):
        self.assertEqual(roast._tmux("lxplus"), "tmux -L roast")
        for host in ("cmslpc", "falcon", "bridges2", ""):
            self.assertEqual(roast._tmux(host), "tmux")

    def test_tmux_server_is_started_outside_the_login_session(self):
        s = roast._lxplus_tmux_server_script("roast_x")
        self.assertIn("systemd-run --user --scope", s)       # survives KillUserProcesses at logout
        self.assertIn("pagsh -c", s)                         # own PAG ...
        self.assertIn("aklog", s)                            # ... with its own AFS token
        self.assertIn("enable-linger", s)
        self.assertIn("tmux -L roast new-session -d -s roast_x -n hub", s)
        self.assertNotRegex(s, r"(?m)^\s*tmux (?!-L roast)")  # never the user's own tmux server

    def test_refresh_renews_the_afs_token_inside_the_server(self):
        s = roast._lxplus_refresh_script()
        self.assertIn("tmux -L roast run-shell -b 'aklog", s)
        self.assertIn("klist -s", s)
        self.assertIn("WARNING", s)

    def test_status_script_uses_the_roast_tmux_server_and_keeps_it_alive(self):
        r = lxplus_roast()
        s = roast._status_script(r, r["hosts"]["lxplus"]["checkout"], r["steps"], "lxplus")
        self.assertIn("tmux -L roast list-windows", s)
        self.assertNotRegex(s, r"\(tmux list-windows")
        self.assertIn("run-shell -b 'aklog", s)
        self.assertIn("condor_q", s)
        self.assertNotIn("squeue", s)

    def test_other_hosts_keep_their_status_script(self):
        for host in ("cmslpc", "falcon"):
            with self.subTest(host=host):
                r = fake_roast(host=host)
                s = roast._status_script(r, "~/prod/x/barista", r["steps"], host)
                self.assertNotIn("-L roast", s)
                self.assertNotIn("aklog", s)
                self.assertIn("(tmux list-windows", s)

    def test_run_script_exports_the_host_environment(self):
        r = lxplus_roast()
        s = roast._run_script(CFG_LXPLUS, r, r["steps"][0], r["hosts"]["lxplus"]["checkout"], 8, "", False)
        self.assertIn('export XDG_CACHE_HOME="/tmp/$USER/xdg_cache"', s)
        self.assertIn('export PIXI_CACHE_DIR="/tmp/$USER/pixi_cache"', s)
        self.assertIn('export BARISTA_LXPLUS_SITE="/afs/cern.ch/work/u/user/barista/.lxplus_site"', s)
        self.assertLess(s.index("export XDG_CACHE_HOME"), s.index("./run_container snakemake"))
        # eos_prod on CERN EOS, from the roast config
        self.assertIn("eos_prod=root://eoscms.cern.ch//eos/cms/store/group/g/user/HH4b_prod", s)

    def test_hosts_without_env_export_nothing(self):
        r = fake_roast()
        s = roast._run_script(CFG, r, r["steps"][0], "~/prod/x/barista", 8, "", False)
        self.assertNotIn("XDG_CACHE_HOME", s)
        self.assertEqual(roast._host_env_line(CFG["hosts"]["cmslpc"]), "")

    def test_env_values_expand_on_the_host(self):
        line = roast._host_env_line({"env": {"A_CACHE_DIR": "/tmp/$ROAST_T/c a", "B": 'x"y`z'}})
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run([BASH, "-c", line + '; printf "%s|%s" "$A_CACHE_DIR" "$B"; test -d "$A_CACHE_DIR"'],
                                 env={**os.environ, "ROAST_T": os.path.basename(tmp), "TMPDIR": "/tmp"},
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout, f"/tmp/{os.path.basename(tmp)}/c a|x\"y`z")

    def test_bad_env_name_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            roast._host_env_line({"env": {"A; rm -rf x": "1"}})

    def test_port_script_reports_the_state_of_the_node(self):
        s = roast._lxplus_port_script("/afs/x/barista")
        self.assertIn("./run_container lxplus-check 8786", s)
        self.assertIn("lxplus_portcheck_${NODE}_8786", s)
        self.assertIn('echo "PORT|$NODE|taken"', s)        # held by somebody else's scheduler
        self.assertIn('echo "PORT|$NODE|own"', s)          # held by this user's dask daemon

    def _pick(self, verdicts, gateway_nodes):
        """Run _lxplus_usable_node with canned answers: {node: verdict}, and the gateway's picks."""
        asked = []

        def fake(target, script, check=True, capture=True):
            node = target.split("@")[-1].split(".")[0]
            asked.append(node)
            return subprocess.CompletedProcess([], 0, f"PORT|{node}|{verdicts[node]}\n", "")
        pool = lambda gw: [n + ".cern.ch" for n in gateway_nodes]      # noqa: E731
        with patch.object(roast, "ssh_run", fake), patch.object(roast, "_gateway_nodes", pool), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                return roast._lxplus_usable_node("u@lxplus.cern.ch", "u@lxplus963.cern.ch", "/afs/x/barista"), asked, err
            except SystemExit:
                return None, asked, err

    def test_a_working_node_is_kept(self):
        for verdict in ("open", "own", "unknown"):
            with self.subTest(verdict=verdict):
                target, asked, _ = self._pick({"lxplus963": verdict}, ["lxplus963"])
                self.assertEqual(target, "u@lxplus963.cern.ch")
                self.assertEqual(asked, ["lxplus963"])

    def test_a_node_that_cannot_host_the_scheduler_is_replaced(self):
        for verdict in ("blocked", "taken"):
            with self.subTest(verdict=verdict):
                target, asked, err = self._pick({"lxplus963": verdict, "lxplus954": "open"},
                                                ["lxplus963", "lxplus954"])
                self.assertEqual(target, "u@lxplus954.cern.ch")
                self.assertEqual(asked, ["lxplus963", "lxplus954"])
                self.assertIn("lxplus963", err.getvalue())

    def test_pool_nodes_come_from_the_dns(self):
        # asking the alias over ssh keeps landing on one node; the DNS knows the whole set
        infos = [(None, None, None, None, (ip, 22)) for ip in ("188.184.1.1", "188.184.1.2", "188.184.1.1")]
        names = {"188.184.1.1": "lxplus901.cern.ch", "188.184.1.2": "lxplus902.cern.ch"}
        with patch.object(roast.socket, "getaddrinfo", lambda *a, **k: infos), \
                patch.object(roast.socket, "gethostbyaddr", lambda ip: (names[ip], [], [ip])):
            self.assertEqual(sorted(roast._gateway_nodes("u@lxplus.cern.ch")), ["lxplus901.cern.ch", "lxplus902.cern.ch"])

        def no_dns(*a, **k):
            raise OSError("no network")
        with patch.object(roast.socket, "getaddrinfo", no_dns):
            self.assertEqual(roast._gateway_nodes("u@lxplus.cern.ch"), [])

    def test_no_working_node_is_an_error(self):
        target, asked, err = self._pick({"lxplus963": "blocked", "lxplus964": "taken"},
                                        ["lxplus964", "lxplus963"])
        self.assertIsNone(target)
        self.assertIn("no usable lxplus node", err.getvalue())
        self.assertIn("--no-port-check", err.getvalue())


class TestLxplusMove(unittest.TestCase):
    """A later checkout can land on another node; the roast follows, unless a step is running."""

    def test_leave_script(self):
        r = lxplus_roast()
        s = roast._leave_node_script(r, "lxplus")
        ok, msg = bash_ok(s, "leave node")
        self.assertTrue(ok, msg)
        self.assertIn(f"snakemake.*roasts/{FAKE_ID}/config.yml", s)
        self.assertIn("tmux -L roast kill-session -t", s)
        self.assertLess(s.index("pgrep"), s.index("kill-session"))      # never under a running step

    def test_a_running_step_keeps_the_roast_where_it_is(self):
        r = lxplus_roast()

        def busy(target, script, check=True, capture=True):
            return subprocess.CompletedProcess([], 3, "", "a snakemake driver of this roast is still running")
        with patch.object(roast, "ssh_run", busy), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                roast._leave_node(r, "lxplus", "u@lxplus954.cern.ch", "u@lxplus999.cern.ch")
        self.assertIn("lxplus954", err.getvalue())
        self.assertEqual(r["history"], [])

    def test_an_idle_or_dead_node_is_left(self):
        for rc in (0, 255):
            with self.subTest(returncode=rc):
                r = lxplus_roast()

                def idle(target, script, check=True, capture=True):
                    return subprocess.CompletedProcess([], rc, "", "")
                with patch.object(roast, "ssh_run", idle), contextlib.redirect_stderr(io.StringIO()):
                    roast._leave_node(r, "lxplus", "u@lxplus954.cern.ch", "u@lxplus999.cern.ch")
                self.assertEqual(r["history"][-1]["event"], "repin")


class TestRemoveRoastDirectory(unittest.TestCase):
    """What goes with a roast's directory: its detached pixi environment and its tmux session."""

    def make(self, tmp, env_name="snakemake-analysis-1234567890", link_to="envs"):
        top = Path(tmp) / "prod" / FAKE_ID
        (top / "barista" / ".pixi").mkdir(parents=True)
        (top / "barista" / "runner.py").write_text("x")
        env = Path(tmp) / "pixi_envs" / env_name
        (env / "envs" / "default" / "bin").mkdir(parents=True)
        (env / "envs" / "default" / "bin" / "python").write_text("x")
        (env / "other").mkdir()
        (top / "barista" / ".pixi" / "envs").symlink_to(env / link_to)
        return top, env

    def run_rm(self, top, **kw):
        return subprocess.run([BASH, "-s"], input=roast._rm_tree_script(str(top), **kw), text=True, capture_output=True)

    def test_detached_environment_goes_with_the_roast(self):
        with tempfile.TemporaryDirectory() as tmp:
            top, env = self.make(tmp)
            res = self.run_rm(top)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse(top.exists())
            self.assertFalse(env.exists())
            self.assertTrue(env.parent.is_dir())          # the area of the environments itself stays
            self.assertIn("removed detached pixi environment", res.stdout)

    def test_a_link_to_anything_else_is_not_followed(self):
        # not a directory called "envs", or not inside a <name>-<hash> directory: leave it alone
        for kw in ({"link_to": "other"}, {"env_name": "shared"}):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as tmp:
                top, env = self.make(tmp, **kw)
                res = self.run_rm(top)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertFalse(top.exists())
                self.assertTrue((env / "envs" / "default" / "bin" / "python").exists())

    def test_plain_checkout_without_detached_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp) / "prod" / FAKE_ID
            (top / "barista" / ".pixi" / "envs" / "default").mkdir(parents=True)
            res = self.run_rm(top)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse(top.exists())

    def test_tmux_session_is_closed_on_the_right_server(self):
        r = lxplus_roast()
        s = roast._rm_tree_script("/afs/x/prod/" + FAKE_ID, "lxplus", r)
        self.assertIn(f"tmux -L roast kill-session -t {roast._tmux_session(r)}", s)
        s = roast._rm_tree_script("~/prod/" + FAKE_ID, "cmslpc", fake_roast())
        self.assertIn(f"tmux kill-session -t {roast._tmux_session(fake_roast())}", s)
        self.assertNotIn("kill-session", roast._rm_tree_script("~/prod/" + FAKE_ID))
        for script in (s, roast._rm_tree_script("/afs/x y/prod/" + FAKE_ID, "lxplus", r)):
            ok, msg = bash_ok(script, "rm tree")
            self.assertTrue(ok, msg)


class TestLxplusQueue(unittest.TestCase):
    """The queue view of an lxplus roast: its dask workers and its GPU jobs, nothing else."""

    def run_status(self, queue_lines, logs):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "barista"
            (ck / "logs").mkdir(parents=True)
            for name, text in logs.items():
                (ck / "logs" / f"{name}.log").write_text(text)
            bindir = Path(tmp) / "bin"
            bindir.mkdir()
            data = Path(tmp) / "queue.txt"
            data.write_text("".join(l.replace("CK", str(ck)) + "\n" for l in queue_lines))
            fake = bindir / "condor_q"
            fake.write_text(f"#!/bin/bash\ncat {shlex.quote(str(data))}\n")
            fake.chmod(0o755)
            res = subprocess.run([BASH, "-c", roast._LXPLUS_CONDOR_STATUS], cwd=ck, capture_output=True, text=True,
                                 env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"})
            self.assertEqual(res.returncode, 0, res.stderr)
            return sorted(res.stdout.split())

    QUEUE = [
        # ClusterId, JobStatus, Iwd, Arguments
        "100\t2\t/pool/spool/1\tdask worker tcp://188.184.1.2:8786 --nthreads 1",
        "101\t2\t/pool/spool/2\tdask worker tcp://188.184.1.2:8786 --nthreads 1",
        "102\t1\t/pool/spool/3\tdask worker tcp://188.184.1.2:8786 --nthreads 1",
        "103\t4\t/pool/spool/4\tdask worker tcp://188.184.1.2:8786 --nthreads 1",   # completed, still listed
        "200\t2\tCK\tjobscript.sh",                                                  # GPU job of step C
        "201\t1\tCK\tjobscript.sh",
        "300\t2\t/afs/cern.ch/work/u/user/other/jobs\ttrain_condor.sh",              # the user's own job
        "400\t2\t/pool/spool/9\tdask worker tcp://188.184.9.9:8786",                 # another roast's workers
    ]
    LOGS = {
        "B": "INFO Connecting to shared Dask scheduler at tcp://188.184.1.2:8786...\n",
        "C": "[lxplus_condor_submit] rule 'train' job 3 -> HTCondor cluster 200 (1 GPU, x.sub)\n"
             "[lxplus_condor_submit] rule 'evaluate' job 4 -> HTCondor cluster 201 (1 GPU, y.sub)\n",
    }

    def test_jobs_are_attributed_to_their_step(self):
        out = self.run_status(self.QUEUE, self.LOGS)
        self.assertIn("CONDOR|B|tcp://188.184.1.2:8786|2|2", out)
        self.assertIn("CONDOR|B|tcp://188.184.1.2:8786|1|1", out)
        self.assertIn("CONDOR|C|gpu|2|1", out)
        self.assertIn("CONDOR|C|gpu|1|1", out)

    def test_unrelated_and_completed_jobs_are_left_out(self):
        out = self.run_status(self.QUEUE, self.LOGS)
        self.assertFalse([l for l in out if "train_condor" in l or "|4|" in l], out)
        self.assertEqual(len([l for l in out if l.startswith("CONDOR|B|") or l.startswith("CONDOR|C|")]), 4)
        # workers of a scheduler no local log names belong to a roast this checkout cannot see
        self.assertIn("CONDOR|?|tcp://188.184.9.9:8786|2|1", out)

    def test_empty_queue_is_not_an_error(self):
        self.assertEqual(self.run_status([], self.LOGS), [])

    def test_gpu_jobs_are_summed_and_named(self):
        groups = [{"sched": "gpu", "state": "2", "n": "1"}, {"sched": "gpu", "state": "2", "n": "1"},
                  {"sched": "gpu", "state": "1", "n": "3"}]
        row = roast._condor_row(groups)
        self.assertIn("5 rule jobs", row)
        self.assertIn("2 running", row)
        self.assertIn("3 idle", row)
        self.assertNotIn("workers", row)
        one = roast._condor_row([{"sched": "tcp://1.2.3.4:8786", "state": "2", "n": "7"}])
        self.assertIn("7 workers", one)
        self.assertIn("tcp://1.2.3.4:8786", one)

    def test_status_output_is_parsed(self):
        st = roast._parse_status("STEP|C|running|tmux=1||last line\nCONDOR|C|gpu|2|1\nCONDOR|C|gpu|1|2\n")
        self.assertEqual(len(st["condor"]["C"]), 2)
        self.assertIn("3 rule jobs", roast._condor_row(st["condor"]["C"]))


class TestLxplusInit(unittest.TestCase):
    def init(self, *argv):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            with patch.object(roast, "CONFIG_PATH", path), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(roast, "SSH_CONTROL_DIR", Path(tmp) / "cm"):
                roast.main(["init", *argv])
            return json.loads(path.read_text())

    def test_lxplus_user_fills_the_host(self):
        cfg = self.init("--lxplus-user", "jdoe", "--lxplus-reference", "/afs/cern.ch/work/j/jdoe/barista",
                        "--eos-path", "/eos/cms/store/group/g/jdoe/{analysis}_prod")
        hc = cfg["hosts"]["lxplus"]
        self.assertEqual(hc["ssh"], "jdoe@lxplus.cern.ch")
        self.assertEqual(hc["prod_root"], "/afs/cern.ch/work/j/jdoe/{analysis}/prod")
        self.assertEqual(hc["reference"], "/afs/cern.ch/work/j/jdoe/barista")
        self.assertEqual(hc["env"]["BARISTA_LXPLUS_SITE"], "/afs/cern.ch/work/j/jdoe/barista/.lxplus_site")
        self.assertEqual(cfg["eos"], {"url": "root://eoscms.cern.ch", "path": "/eos/cms/store/group/g/jdoe/{analysis}_prod"})
        self.assertEqual(roast.service_host(cfg), "lxplus")
        self.assertEqual(roast.user_paths(cfg, analysis="ttHbb")["eos_prod"],
                         "root://eoscms.cern.ch//eos/cms/store/group/g/jdoe/ttHbb_prod")

    def test_node_work_and_site_options(self):
        cfg = self.init("--lxplus-user", "jdoe", "--lxplus-node", "lxplus954", "--lxplus-work", "/eos/user/j/jdoe/roast/",
                        "--lxplus-reference", "/eos/user/j/jdoe/barista", "--lxplus-site", "/afs/cern.ch/user/j/jdoe/.barista/lxplus_site")
        hc = cfg["hosts"]["lxplus"]
        self.assertEqual(hc["ssh"], "jdoe@lxplus954.cern.ch")
        self.assertEqual(hc["prod_root"], "/eos/user/j/jdoe/roast/{analysis}/prod")
        self.assertEqual(hc["env"]["BARISTA_LXPLUS_SITE"], "/afs/cern.ch/user/j/jdoe/.barista/lxplus_site")

    def test_with_cmslpc_the_fnal_archive_is_kept(self):
        cfg = self.init("--cmslpc-user", "jdoe", "--lxplus-user", "jdoe", "--lxplus-reference", "/afs/x/barista")
        self.assertEqual(cfg["eos"]["url"], "root://cmseos.fnal.gov")
        self.assertEqual(cfg["eos"]["path"], "/store/user/jdoe/{analysis}_prod")
        self.assertEqual(roast.service_host(cfg), "cmslpc")

    def test_checkout_path_follows_the_analysis(self):
        cfg = self.init("--lxplus-user", "jdoe", "--lxplus-reference", "/afs/x/barista")
        r = lxplus_roast()
        r["analysis"] = "ttHbb"
        self.assertEqual(roast.checkout_path(cfg, r, "lxplus"), f"/afs/cern.ch/work/j/jdoe/ttHbb/prod/{FAKE_ID}/barista")

    def test_default_config_has_the_host(self):
        hc = roast.DEFAULT_CONFIG["hosts"]["lxplus"]
        self.assertIn("lxplus.cern.ch", hc["ssh"])
        self.assertIn("env", hc)

    def test_corenet_ref_read_and_checkout_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "software").mkdir()
            (root / "software" / "corenet_ref.txt").write_text("6c260c3428891376c41cb5e01d5c3171544df507\n")
            self.assertEqual(roast._read_corenet_ref(root), "6c260c3428891376c41cb5e01d5c3171544df507")

            r = lxplus_roast()
            r["corenet_ref"] = "6c260c3428891376c41cb5e01d5c3171544df507"
            script = roast._checkout_script({"reference": "/ref/barista"}, r, "/ckpt/barista")
            self.assertIn(".corenet/6c260c3428891376c41cb5e01d5c3171544df507", script)
            self.assertIn("https://github.com/cms-cmu/CoReNet/archive/6c260c3428891376c41cb5e01d5c3171544df507.tar.gz", script)


class TestRoastSynthesis(unittest.TestCase):
    """Synthesis slide deck resolution, rendering, and index integration."""

    def test_glob_star_does_not_cross_slash(self):
        rs = roast.roast_synthesis
        pat = "**/PhaseF_1_analysis/plots_*/inclusive/RunII/region_SB/selJets_n.png"
        self.assertTrue(rs.match_path_glob(
            "output/ttHbb/PhaseF_1_analysis/plots_foo/inclusive/RunII/region_SB/selJets_n.png",
            pat,
        ))
        self.assertFalse(rs.match_path_glob(
            "output/ttHbb/PhaseF_1_analysis/plots_foo/Bkg4b_from_d3/inclusive/RunII/region_SB/selJets_n.png",
            pat,
        ))

    def test_resolve_skips_missing_phases_and_renders_html(self):
        rs = roast.roast_synthesis
        spec = {
            "analysis": "ttHbb",
            "slides": [
                {
                    "id": "missing_phase",
                    "phase": "Phase B",
                    "title": "JCM Closure",
                    "plots": [{"label": "nJets", "glob": "**/PhaseB*/**/selJets_n.png"}],
                },
                {
                    "id": "stats_inclusive",
                    "phase": "Phase F2",
                    "title": "Combine Fit",
                    "subtitle": "Post-fit check",
                    "plots": [
                        {"label": "Pre-fit", "glob": "**/PhaseF_2_stats/inclusive/**/prefit.png"},
                        {"label": "Post-fit", "glob": "**/PhaseF_2_stats/inclusive/**/fit_s.png"},
                    ],
                    "summary_link": "**/PhaseF_2_stats/summary.html",
                },
            ],
        }
        r = {
            "id": FAKE_ID,
            "label": "ttHbb_test",
            "analysis": "ttHbb",
            "owner": "tester",
            "created": "2026-12-17 10:00:00",
            "publish": {"ok": True, "ts": "2026-12-17 10:05:00", "url": "https://example.cern.ch/r/"},
        }
        plots = [
            "output/ttHbb/PhaseF_2_stats/inclusive/postfit/plots/prefit.png",
            "output/ttHbb/PhaseF_2_stats/inclusive/postfit/plots/fit_s.png",
        ]
        pages = ["output/ttHbb/PhaseF_2_stats/summary.html"]
        syn = rs.resolve_synthesis(r, spec, plots, pages)
        self.assertEqual(len(syn["slides"]), 1)
        self.assertEqual(syn["slides"][0]["id"], "stats_inclusive")
        self.assertEqual(len(syn["slides"][0]["plots"]), 2)
        self.assertEqual(syn["slides"][0]["summary_link"], "output/ttHbb/PhaseF_2_stats/summary.html")

        deck_html = rs.generate_synthesis_html(syn)
        self.assertIn("Combine Fit", deck_html)
        self.assertIn("compareInput", deck_html)
        self.assertIn("@media print", deck_html)

        idx_html = roast.generate_roast_index_html(r, pages, synthesis=syn)
        self.assertIn("🎞️ Synthesis", idx_html)
        self.assertIn("synthesis.html", idx_html)
        self.assertIn("postfit/plots/fit_s.png", idx_html)

    def test_load_synthesis_spec_from_explicit_path(self):
        rs = roast.roast_synthesis
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom_syn.json"
            p.write_text('{"analysis":"HH4b","slides":[{"id":"s1","plots":[]}]}')
            loaded = rs.load_synthesis_spec(Path(tmp), "HH4b", explicit_path=p)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["analysis"], "HH4b")


class TestAllOnNautilusAndK8sPublishArchive(unittest.TestCase):
    def test_phase_host_all_on_nautilus_vs_nautilus(self):
        args_all = argparse.Namespace(all_on="nautilus", lxplus=False, delta=False, bridges2=False, nautilus=False, gcp=False, cmslpc=False)
        for ph, orig in [("A", "cmslpc"), ("B", "cmslpc"), ("C", "falcon"), ("C4", "cmslpc"), ("D", "falcon"), ("F", "cmslpc"), ("BKG_AB", "cmslpc"), ("BKG_C", "falcon"), ("BKG_F", "cmslpc")]:
            self.assertEqual(roast._phase_host(args_all, ph, orig), "nautilus")

        args_gpu_only = argparse.Namespace(all_on=None, lxplus=False, delta=False, bridges2=False, nautilus=True, gcp=False, cmslpc=False)
        self.assertEqual(roast._phase_host(args_gpu_only, "B", "cmslpc"), "cmslpc")
        self.assertEqual(roast._phase_host(args_gpu_only, "C", "falcon"), "nautilus")
        self.assertEqual(roast._phase_host(args_gpu_only, "BKG_F", "cmslpc"), "cmslpc")

    def test_cmd_new_all_on_clash_dies(self):
        args = argparse.Namespace(config="foo.yml", all_on="nautilus", nautilus=True, lxplus=False, delta=False, bridges2=False, gcp=False, cmslpc=False)
        with patch.object(roast, "load_config", return_value={}):
            with self.assertRaises(SystemExit):
                roast.cmd_new(args)

    def test_submit_nautilus_cpu_step_exports_nautilus_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            r_id = "test_cpu_20261217_aaaaaaa-bbbbbbb"
            rdir = tmp_path / r_id
            rdir.mkdir()
            (rdir / "config.yml").write_text("output_path: output/test/\n")
            r = {
                "id": r_id,
                "label": "test_cpu",
                "barista": {"sha": "a" * 40, "origin": "https://example/barista.git"},
                "coffea4bees": {"sha": "b" * 40, "origin": "https://example/coffea4bees.git"},
                "config": {"sha256": roast.sha256_file(rdir / "config.yml")},
                "hosts": {"nautilus": {"checkout": "/workspace/users/u/prod/r/barista"}},
                "steps": [{"name": "BKG_F", "host": "nautilus", "snakefile": "coffea4bees/workflows/Snakefile_bkg_syst_F.smk"}],
            }
            (rdir / "roast.json").write_text(json.dumps(r))
            cfg = {"hosts": {"nautilus": {"namespace": "cms-cmu", "user": "u"}}, "user": "u"}
            args = argparse.Namespace(id=r_id, step="BKG_F", cores=16, extra="-n --config test=true", targets="", dry_run=True, test=True, render_only=True)
            with patch.object(roast, "ROASTS", tmp_path):
                roast._submit_nautilus(cfg, r, r["steps"][0], r["hosts"]["nautilus"]["checkout"], 16, args, resume=False, host="nautilus")
            manifest = (rdir / "job_BKG_F.yaml").read_text()
            self.assertIn("export NAUTILUS_ALL=true", manifest)
            self.assertIn("-n --config test=true", manifest)

    def test_publish_and_archive_nautilus_only_roast(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            r_id = "test_pub_20261217_aaaaaaa-bbbbbbb"
            rdir = tmp_path / r_id
            rdir.mkdir()
            r = {
                "id": r_id,
                "label": "test_pub",
                "analysis": "HH4b",
                "hosts": {"nautilus": {"checkout": "/workspace/users/u/prod/r/barista"}},
                "steps": [{"name": "B", "host": "nautilus", "snakefile": "coffea4bees/workflows/Snakefile_PhaseB.smk"}],
                "history": [],
            }
            (rdir / "roast.json").write_text(json.dumps(r))
            cfg = {
                "cern_user": "u",
                "eos": {"url": "root://cmseos.fnal.gov", "path": "/store/user/u/HH4b_prod"},
                "hosts": {"nautilus": {"namespace": "cms-cmu", "user": "u"}},
            }
            copy_calls = []

            def fake_copy_job(_cfg, _r, host, script, suffix, stdin_text=None, timeout=900):
                copy_calls.append((host, suffix, stdin_text is not None, script))
                return subprocess.CompletedProcess([], 0, "PAGE: output/plots/index.html\n", "")

            with (
                patch.object(roast, "ROASTS", tmp_path),
                patch.object(roast, "load_config", return_value=cfg),
                patch.object(roast, "load_roast", return_value=r),
                patch.object(roast, "save_roast"),
                patch.object(roast, "write_docs"),
                patch.object(roast, "write_index"),
                patch.object(roast, "_refresh_cernbox_analysis_index"),
                patch.object(roast, "_run_nautilus_copy_job", side_effect=fake_copy_job),
                patch.object(roast, "sh", return_value=subprocess.CompletedProcess([], 0, "output/plots/p1.png\n", "")),
            ):
                pub_args = argparse.Namespace(
                    id=r_id, host=None, docs_only=False, category=None, analysis="HH4b",
                    include_test=False, with_pdfs=False, dry_run=False, jobs=4, synthesis=None,
                )
                roast.cmd_publish(pub_args)
                arch_args = argparse.Namespace(
                    id=r_id, host=None, include_test=False, dry_run=False, jobs=4,
                )
                roast.cmd_archive(arch_args)

            suffixes = [c[1] for c in copy_calls]
            self.assertIn("publish", suffixes)
            self.assertIn("pubdoc", suffixes)
            self.assertIn("archive", suffixes)
            self.assertTrue(any("root://eosuser.cern.ch" in c[3] for c in copy_calls if c[1] == "publish"))
            self.assertTrue(any("root://cmseos.fnal.gov" in c[3] for c in copy_calls if c[1] == "archive"))


class TestBkgCSharding(unittest.TestCase):
    def test_parse_subsample_spec(self):
        self.assertEqual(roast._parse_subsample_spec("0-7"), list(range(8)))
        self.assertEqual(roast._parse_subsample_spec("8-15"), list(range(8, 16)))
        self.assertEqual(roast._parse_subsample_spec("0,2,4"), [0, 2, 4])
        self.assertEqual(roast._parse_subsample_spec("0-2, 5, 10-11"), [0, 1, 2, 5, 10, 11])
        self.assertEqual(roast._parse_subsample_spec("3 1 2 1"), [1, 2, 3])
        with self.assertRaises(ValueError):
            roast._parse_subsample_spec("")
        with self.assertRaises(ValueError):
            roast._parse_subsample_spec("7-3")
        with self.assertRaises(ValueError):
            roast._parse_subsample_spec("abc")

    def test_subsample_slug(self):
        self.assertEqual(roast._subsample_slug(list(range(8))), "0-7")
        self.assertEqual(roast._subsample_slug(list(range(8, 16))), "8-15")
        self.assertTrue(roast._subsample_slug([0, 2, 4]).startswith("s"))

    def test_nautilus_shard_manifest_names_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / FAKE_ID
            rdir.mkdir()
            (rdir / "config.yml").write_text("label: citest\n")
            r = fake_roast(host="falcon", step_name="BKG_C")
            r["hosts"] = {
                "nautilus": {"checkout": "/workspace/prod/citest"},
                "gcp": {"checkout": "/workspace/prod/citest"},
            }
            step = r["steps"][0]
            step["host"] = "nautilus"
            step["snakefile"] = "coffea4bees/workflows/Snakefile_bkg_syst_C.smk"
            args = argparse.Namespace(
                extra='--config subsample_indices="0 1 2 3 4 5 6 7" pilot_gate=false',
                dry_run=False, test=False, render_only=True,
            )
            cfg = copy.deepcopy(CFG)
            cfg["hosts"]["nautilus"] = {"namespace": "cms-cmu", "profile": "software/snakemake/profiles/nautilus"}
            cfg["hosts"]["gcp"] = {"namespace": "cms-cmu", "profile": "software/snakemake/profiles/gcp"}
            with patch.object(roast, "roast_dir", return_value=rdir), \
                 patch.object(roast, "save_roast"), \
                 patch.object(roast, "info"):
                roast._submit_nautilus(cfg, r, step, "/workspace/prod/citest", 4, args, False,
                                       host="nautilus", shard_tag="nautilus_0-7", shard_indices=list(range(8)))
                roast._submit_nautilus(cfg, r, step, "/workspace/prod/citest", 4, args, False,
                                       host="gcp", shard_tag="gcp_8-15", shard_indices=list(range(8, 16)))
            self.assertTrue((rdir / "job_BKG_C_nautilus_0-7.yaml").is_file())
            self.assertTrue((rdir / "job_BKG_C_gcp_8-15.yaml").is_file())
            self.assertIn("nautilus_0-7", step["shards"])
            self.assertIn("gcp_8-15", step["shards"])
            self.assertEqual(step["shards"]["nautilus_0-7"]["subsamples"], list(range(8)))
            self.assertEqual(step["shards"]["gcp_8-15"]["subsamples"], list(range(8, 16)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

