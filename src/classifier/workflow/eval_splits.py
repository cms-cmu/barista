"""
Split evaluation for the classifier workflow (``eval_splits`` in the workflow config).

:func:`split_workflow` derives one split's evaluate.yml from the full one: the split's dataset
options replace those of every dataset module, and the IO output moves to ``<output>/split_<name>``.
It needs only yaml/shlex, since snakemake runs it on the submit host (the NRP orchestrator image has
no barista dependencies).

``python -m src.classifier.workflow.eval_splits <split output dir> ...`` sums the split friend trees
(``result.json@@analysis.0.merged``) into ``<output>/result.json`` with the same layout, so the
consumers of a split evaluation read it exactly like an unsplit one.
"""

from __future__ import annotations

import copy
import posixpath
import shlex

SPLIT_PREFIX = "split_"
RESULT = "result.json"


def _flag(opt) -> str | None:
    if isinstance(opt, str):
        tokens = shlex.split(opt)
        if tokens and tokens[0].startswith("-"):
            return tokens[0]
    return None


def _extract_year_eras(config: dict, common_path: str | None = None) -> dict[str, list[str]]:
    """Extract {year: [eras]} from classifier_setting, common.yml, or config['year_eras']."""
    import os
    import yaml

    def _from_settings(settings) -> dict[str, list[str]]:
        for entry in settings or []:
            if isinstance(entry, dict) and entry.get("module") == "cms.CollisionData":
                for opt in entry.get("option") or []:
                    if isinstance(opt, dict) and isinstance(opt.get("eras"), dict):
                        return {str(y): [str(e) for e in es] for y, es in opt["eras"].items() if es}
        return {}

    eras = _from_settings(config.get("classifier_setting"))
    if eras:
        return eras
    if common_path and os.path.exists(common_path):
        try:
            with open(common_path) as f:
                common_cfg = yaml.safe_load(f) or {}
            eras = _from_settings(common_cfg.get("setting"))
            if eras:
                return eras
        except Exception:
            pass
    ye = config.get("year_eras")
    if isinstance(ye, dict) and ye:
        return {str(y): [str(e) for e in es] for y, es in ye.items() if es}
    return {}


def _eval_has_mc(config: dict, eval_wf_path: str | None = None) -> bool:
    """Return True if the evaluate workflow loads MC datasets (accepts --mc-processes).

    The workflow looked at is the one being run: the top-level ``eval_workflow`` if there is one,
    else the ``eval_workflow`` of the nested per-model blocks (Phase D runs several models from
    one config), else the file at ``eval_wf_path``. The nested blocks must not be consulted when
    a top-level workflow exists: a full analysis config carries the SvB blocks during Phase C
    too, and counting them gave the data-only FvT evaluation an ``MC`` split with nothing in it,
    which fails.
    """
    import os
    import yaml

    wfs = [config.get("eval_workflow")]
    wfs = [w for w in wfs if isinstance(w, dict)]
    if not wfs:
        for val in config.values():
            if isinstance(val, dict) and isinstance(val.get("eval_workflow"), dict):
                wfs.append(val["eval_workflow"])
    if not wfs and eval_wf_path and os.path.exists(eval_wf_path):
        try:
            with open(eval_wf_path) as f:
                loaded = yaml.safe_load(f) or {}
                if isinstance(loaded, dict):
                    wfs = [loaded]
        except Exception:
            pass
    for wf in wfs:
        for ds in wf.get("dataset") or []:
            if not isinstance(ds, dict):
                continue
            mod = str(ds.get("module", ""))
            opts = [str(o) for o in (ds.get("option") or [])]
            if any("--mc-processes" in o for o in opts):
                return True
            if any(tok in mod for tok in ("SvB", "ttHbb", "EvalBackground")):
                return True
    return False


def default_eval_splits(
    config: dict,
    common_path: str | None = None,
    eval_wf_path: str | None = None,
    max_eras_per_split: int = 2,
) -> dict[str, dict]:
    """Return eval_splits for a workflow config, auto-splitting by year/era (+ MC) by default.

    - Explicit ``eval_splits: {...}`` in config is returned unchanged.
    - Explicit ``eval_splits: false`` or ``test: true`` disables splitting (returns ``{}``).
    - Otherwise, splits detector data by year (and chunks years with >3 eras into groups of
      ``max_eras_per_split`` using year-qualified ``year:era`` keys so splits never overlap)
      plus one ``MC`` split when the evaluate dataset includes MC.
    """
    explicit = config.get("eval_splits")
    if explicit is False:
        return {}
    if isinstance(explicit, dict) and explicit:
        return explicit
    if config.get("test", False):
        return {}

    year_eras = _extract_year_eras(config, common_path=common_path)
    if not year_eras:
        return {}

    has_mc = _eval_has_mc(config, eval_wf_path=eval_wf_path)
    splits: dict[str, dict] = {}
    for year, eras in year_eras.items():
        if len(eras) <= 3:
            ov = {"--data-eras": [f"{year}:{e}" for e in eras]}
            if has_mc:
                ov["--mc-processes"] = ""
            splits[f"y{year}"] = ov
        else:
            for i in range(0, len(eras), max_eras_per_split):
                chunk = eras[i : i + max_eras_per_split]
                tag = "_".join(chunk)
                ov = {"--data-eras": [f"{year}:{e}" for e in chunk]}
                if has_mc:
                    ov["--mc-processes"] = ""
                splits[f"y{year}_{tag}"] = ov
    if has_mc:
        splits["MC"] = {"--data-source": ""}
    return splits


def override_options(options: list, overrides: dict) -> list:
    """Replace each flag in ``overrides`` in a module option list.

    A value of ``None`` removes the flag, ``""`` passes it with no values, a list passes each item.
    """
    options = [o for o in (options or []) if _flag(o) not in overrides]
    for flag, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = " ".join(shlex.quote(str(v)) for v in value)
        options.append(f"{flag} {value}".rstrip())
    return options


def _template_mapping(template_str: str) -> dict:
    import yaml

    mapping = yaml.safe_load("{" + template_str + "}") if template_str else {}
    return {str(k): str(v) for k, v in (mapping or {}).items()}


def split_workflow(wf: dict, name: str, overrides: dict, template_str: str = "") -> tuple[dict, str]:
    """Return ``(split evaluate workflow, split output dir)`` for split ``name``."""
    wf = copy.deepcopy(wf)
    datasets = wf.get("dataset") or []
    if not datasets:
        raise ValueError("evaluate workflow has no dataset modules to split")
    for module in datasets:
        module["option"] = override_options(module.get("option"), overrides or {})

    mapping = _template_mapping(template_str)
    out_dir = None
    for setting in wf.get("setting") or []:
        if setting.get("module") != "IO":
            continue
        for opt in setting.get("option") or []:
            if isinstance(opt, dict) and "output" in opt:
                base = str(opt["output"]).format(**mapping).rstrip("/")
                out_dir = posixpath.join(base, f"{SPLIT_PREFIX}{name}")
                opt["output"] = out_dir
    if out_dir is None:
        raise ValueError("evaluate workflow has no IO output setting to split")
    if "{" in out_dir or "}" in out_dir:
        raise ValueError(f"unresolved template field in the IO output: {out_dir}")
    return wf, out_dir


def combine(split_dirs: list[str], output_dir: str | None = None) -> str:
    """Sum the split friend trees into ``<output>/result.json``; return its path."""
    import json
    import logging
    from functools import reduce
    import operator as op

    import fsspec

    from src.data_formats.root import Friend
    from src.utils.json import DefaultEncoder

    split_dirs = [d.rstrip("/") for d in split_dirs]
    if output_dir is not None:
        base = output_dir.rstrip("/")
    else:
        bases = {posixpath.dirname(d) for d in split_dirs}
        if len(bases) != 1 or not all(posixpath.basename(d).startswith(SPLIT_PREFIX) for d in split_dirs):
            raise ValueError(f"split outputs must be <output>/{SPLIT_PREFIX}<name> of one output: {split_dirs}")
        base = bases.pop()

    results, friends = [], []
    for d in split_dirs:
        with fsspec.open(posixpath.join(d, RESULT), "rt") as f:
            result = json.load(f)
        friend = Friend.from_json(result["analysis"][0]["merged"])
        logging.info(f"{d}: {friend.name} {friend.n_entries} entries, {friend.n_fragments} fragments")
        results.append(result)
        friends.append(friend)
    # Friend.__add__ checks the names and branches; the chunks must not overlap
    merged = reduce(op.add, friends)
    n_split = sum(f.n_entries for f in friends)
    if merged.n_entries != n_split:
        raise ValueError(f"splits overlap: {merged.n_entries} merged entries vs {n_split} in the splits")

    combined = {
        "analysis": [{"merged": merged}],
        "predictions": [p for r in results for p in (r.get("predictions") or [])],
        "splits": [posixpath.join(d, RESULT) for d in split_dirs],
    }
    out = posixpath.join(base, RESULT)
    with fsspec.open(out, "wt") as f:
        f.write(json.dumps(combined, cls=DefaultEncoder))
    logging.info(f"{out}: {merged.name} {merged.n_entries} entries from {len(split_dirs)} splits")
    return out


if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Combine split evaluation friend trees.")
    parser.add_argument("split_dirs", nargs="+", help="Split output directories containing result.json")
    parser.add_argument("--output", "-o", default=None, help="Target output directory for combined result.json")
    args = parser.parse_args()
    print(combine(args.split_dirs, output_dir=args.output))
