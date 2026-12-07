"""Shared recursive `base:` configuration loader and merger.

Single source of truth imported by:
  - src/tools/roast.py
  - src/tools/validate_config.py
  - coffea4bees/workflows/scripts/validate_config.py
  - coffea4bees/workflows/scripts/ci_workflow_dryrun.py
  - coffea4bees/workflows/helpers/resolve_base.smk

Kept stdlib-only at module import time (PyYAML is imported lazily) so `roast.py`
continues to run PyYAML-free for commands that do not load layered configs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_module_list(val) -> bool:
    """True when `val` is a non-empty list of `{module: <str>, ...}` dicts with unique module names."""
    if not isinstance(val, list) or not val:
        return False
    seen = set()
    for item in val:
        if not isinstance(item, dict):
            return False
        mod = item.get("module")
        if not isinstance(mod, str) or not mod or mod in seen:
            return False
        seen.add(mod)
    return True


def _merge_module_lists(base_list: list[dict], over_list: list[dict]) -> list[dict]:
    """Merge two module-keyed lists by `module` name, preserving base order."""
    over_by_mod = {item["module"]: item for item in over_list}
    used = set()
    out = []
    for item in base_list:
        mod = item["module"]
        if mod in over_by_mod:
            out.append(merge_config(item, over_by_mod[mod]))
            used.add(mod)
        else:
            out.append(item)
    for item in over_list:
        if item["module"] not in used:
            out.append(item)
    return out


def merge_config(base: dict, over: dict) -> dict:
    """Recursive dict merge (`over` wins).

    - Dicts merge recursively.
    - Non-empty lists of unique `{module: <str>, ...}` dicts merge by `module` name.
    - All other lists and scalars are replaced wholesale.
    """
    out = dict(base)
    for k, v in over.items():
        cur = out.get(k)
        if isinstance(v, dict) and isinstance(cur, dict):
            out[k] = merge_config(cur, v)
        elif _is_module_list(cur) and _is_module_list(v):
            out[k] = _merge_module_lists(cur, v)
        else:
            out[k] = v
    return out


def has_base_key(obj) -> bool:
    """Return True if any dict inside `obj` contains a `base` key."""
    if isinstance(obj, dict):
        if "base" in obj:
            return True
        return any(has_base_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_base_key(x) for x in obj)
    return False


def resolve_base_path(base: str, current_path: Path, root: Path) -> Path:
    """Resolve a `base:` path against `root`, `current_path.parent`, or workflow config dirs."""
    candidates = [
        root / base,
        current_path.parent / base,
        root / "coffea4bees/workflows/config" / base,
        root / "workflows/config" / base,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"{current_path}: base config '{base}' not found (checked: {searched})")


def _set_blame_tree(blame: dict[str, str], obj, source: str, prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                _set_blame_tree(blame, v, source, p)
            else:
                blame[p] = source
    elif prefix:
        blame[prefix] = source


def _merge_blame(base_blame: dict[str, str], over_blame: dict[str, str], merged_obj, prefix: str = "") -> dict[str, str]:
    out = dict(base_blame)
    for k, v in over_blame.items():
        out[k] = v
    return out


def _resolve_node(
    obj,
    current_path: Path,
    root: Path,
    seen: tuple[Path, ...],
    chain: list[dict],
    chain_seen: set[Path],
    yaml_mod,
    source_label: str,
    blame: dict[str, str] | None,
    prefix: str = "",
):
    if isinstance(obj, list):
        return [
            _resolve_node(x, current_path, root, seen, chain, chain_seen, yaml_mod, source_label, None)
            for x in obj
        ]
    if not isinstance(obj, dict):
        if blame is not None and prefix:
            blame[prefix] = source_label
        return obj

    work = dict(obj)
    base_val = work.pop("base", None)
    merged_bases: dict = {}
    bases_blame: dict[str, str] = {}

    if base_val is not None:
        if isinstance(base_val, str):
            bases = [base_val]
        elif isinstance(base_val, list):
            bases = list(base_val)
        else:
            raise ValueError(f"{current_path}: invalid `base:` value {base_val!r} (expected string or list)")

        for b in bases:
            if not isinstance(b, str):
                raise ValueError(f"{current_path}: invalid `base:` entry {b!r} (expected string)")
            base_path = resolve_base_path(b, current_path, root)
            b_blame: dict[str, str] | None = {} if blame is not None else None
            b_dict = _load_into(base_path, root, seen, chain, chain_seen, yaml_mod, b_blame)
            rpath = base_path.resolve()
            if rpath not in chain_seen:
                chain_seen.add(rpath)
                chain.append({"source": str(b), "path": rpath, "sha256": sha256_file(base_path)})
            merged_bases = merge_config(merged_bases, b_dict)
            if blame is not None and b_blame is not None:
                for bk, bv in b_blame.items():
                    full_k = f"{prefix}.{bk}" if prefix else bk
                    bases_blame[full_k] = bv

    self_blame: dict[str, str] | None = {} if blame is not None else None
    resolved_self = {}
    for k, v in work.items():
        p = f"{prefix}.{k}" if prefix else str(k)
        resolved_self[k] = _resolve_node(
            v, current_path, root, seen, chain, chain_seen, yaml_mod, source_label, self_blame, p
        )

    merged = merge_config(merged_bases, resolved_self) if merged_bases else resolved_self
    if blame is not None:
        for bk, bv in bases_blame.items():
            blame[bk] = bv
        if self_blame is not None:
            for sk, sv in self_blame.items():
                blame[sk] = sv
    return merged


def _load_into(
    path: Path,
    root: Path,
    seen: tuple[Path, ...],
    chain: list[dict],
    chain_seen: set[Path],
    yaml_mod,
    blame: dict[str, str] | None,
) -> dict:
    rpath = path.resolve()
    if rpath in seen:
        cycle = " -> ".join(str(p) for p in (*seen, path))
        raise ValueError(f"config base cycle: {cycle}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml_mod.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected mapping at root, got {type(cfg).__name__}")
    try:
        src_label = str(rpath.relative_to(root.resolve()))
    except ValueError:
        src_label = str(path)
    return _resolve_node(cfg, path, root, (*seen, rpath), chain, chain_seen, yaml_mod, src_label, blame)


def resolve_layered_config(
    path: Path,
    root: Path,
    seen: tuple[Path, ...] = (),
    track_blame: bool = False,
):
    """Load a workflow config and recursively resolve top-level and nested `base:` references.

    Returns `(merged_dict, chain)` or `(merged_dict, chain, blame)` if `track_blame=True`.
    `chain` is a list of `{"source": str, "path": Path, "sha256": str}`, innermost first.
    """
    import yaml

    chain: list[dict] = []
    chain_seen: set[Path] = set()
    blame: dict[str, str] | None = {} if track_blame else None
    merged = _load_into(path, root, seen, chain, chain_seen, yaml, blame)
    if track_blame:
        return merged, chain, blame
    return merged, chain


def resolve_dict_in_place(cfg: dict, root: Path, label: str = "<config>") -> list[dict]:
    """Resolve any `base:` keys inside an already-loaded dict `cfg` in-place (for Snakemake)."""
    if not has_base_key(cfg):
        return []
    import yaml

    chain: list[dict] = []
    chain_seen: set[Path] = set()
    resolved = _resolve_node(dict(cfg), root / label, root, (), chain, chain_seen, yaml, label, None)
    cfg.clear()
    cfg.update(resolved)
    return chain
