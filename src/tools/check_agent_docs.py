#!/usr/bin/env python3
"""Verify that backticked repository paths in AGENTS.md and docs/agents/*.md exist.

Usage:
    python3 src/tools/check_agent_docs.py
    python3 src/tools/check_agent_docs.py --root /path/to/barista

Exits 0 if all referenced paths resolve, or 1 if any are missing.
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

EXTENSIONS = (".py", ".sh", ".smk", ".yml", ".yaml", ".md", ".json", ".sbatch")
URL_PREFIXES = ("http://", "https://", "gitlab.cern.ch/", "root://", "eos://")

# Runtime-generated, personal, or CI-emitted paths not checked into git
NON_TRACKED_PATHS = {
    "proxy/x509_proxy",
    "output/",
    "GEMINI.md",
    "coffea4bees-ci.yml",
    "bbreww-ci.yml",
    "subprojects-ci.yml",
    "barista/",
    "barista/coffea4bees/",
    "snakemake_runner.yaml",
}


def iter_target_files(root: Path, coffea4bees_root: Path) -> list[Path]:
    files = [
        root / "AGENTS.md",
        coffea4bees_root / "AGENTS.md",
    ]
    for p in sorted(glob.glob(str(root / "docs/agents/*.md"))):
        files.append(Path(p))
    return [f for f in files if f.exists()]


def expand_braces(token: str) -> list[str]:
    """Expand bash-style {a,b} brace expressions into all combinations."""
    match = re.search(r"\{([^{}]+)\}", token)
    if not match:
        return [token]
    prefix = token[: match.start()]
    suffix = token[match.end() :]
    options = [opt.strip() for opt in match.group(1).split(",")]
    results = []
    for opt in options:
        results.extend(expand_braces(f"{prefix}{opt}{suffix}"))
    return results


def clean_token(raw: str) -> str:
    tok = raw.strip("`'\",;:()[]{}")
    if tok.startswith("@"):
        tok = tok[1:]
    tok = re.sub(r"(#L\d+(-\d+)?|:\d+)$", "", tok)
    return tok


def looks_like_repo_path(token: str) -> bool:
    if not token:
        return False
    if "<" in token or ">" in token or "*" in token:
        return False
    if token.startswith(URL_PREFIXES):
        return False
    if token.startswith("/") or token.startswith("~/"):
        return False
    if token.startswith("-") and not token.startswith("./"):
        return False
    if token.startswith(".") and "/" not in token:
        return False
    if token in NON_TRACKED_PATHS:
        return False
    return "/" in token or token.endswith(EXTENSIONS)


def extract_dir_prefixes(
    tokens: list[str], root: Path, coffea4bees_root: Path, extra_bases: list[Path]
) -> list[Path]:
    """Extract directory prefixes from tokens (including wildcard prefixes like dir/foo_*.py)."""
    dirs: list[Path] = []
    bases = [root, coffea4bees_root] + extra_bases
    for tok in tokens:
        if "/" not in tok:
            continue
        if "<" in tok or ">" in tok or "*" in tok:
            prefix = re.split(r"[<>*]", tok, maxsplit=1)[0]
            if "/" not in prefix:
                continue
            rel = prefix.rsplit("/", 1)[0]
        else:
            rel = tok
        rel = rel.lstrip("./") if rel.startswith("./") else rel
        if not rel:
            continue
        for base in bases:
            candidate = base / rel
            if candidate.is_dir() and candidate not in dirs:
                dirs.append(candidate)
            elif candidate.parent != base and candidate.parent.is_dir() and candidate.parent not in dirs:
                dirs.append(candidate.parent)
    return dirs


def resolve_path(
    token: str, source_file: Path, root: Path, coffea4bees_root: Path, context_dirs: list[Path]
) -> bool:
    rel = token.lstrip("./") if token.startswith("./") else token
    if not rel:
        return True

    candidates = [
        root / rel,
        coffea4bees_root / rel,
        source_file.parent / rel,
    ]
    for d in context_dirs:
        candidates.append(d / rel)
        if d.name == "roasts":
            if any((sub / rel).exists() for sub in d.iterdir() if sub.is_dir()):
                return True

    return any(c.exists() for c in candidates)


def check_paths(root: Path) -> int:
    coffea4bees_root = root / "coffea4bees"
    missing: list[tuple[Path, int, str]] = []

    for md_file in iter_target_files(root, coffea4bees_root):
        text = md_file.read_text(encoding="utf-8")
        heading_dirs: list[Path] = []
        section_dirs: list[Path] = []
        file_dirs: list[Path] = []
        in_fence = False

        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                raw_tokens = [clean_token(t) for t in stripped.split()]
                for d in extract_dir_prefixes(raw_tokens, root, coffea4bees_root, section_dirs + heading_dirs):
                    if d not in section_dirs:
                        section_dirs.append(d)
                    if d not in file_dirs:
                        file_dirs.append(d)
                continue

            spans = [m.group(1) for m in re.finditer(r"`([^`\n]+)`", line)]
            line_tokens: list[str] = []
            for span in spans:
                for raw_tok in span.split():
                    tok = clean_token(raw_tok)
                    if tok:
                        line_tokens.extend(expand_braces(tok))

            if stripped.startswith("#"):
                heading_dirs = extract_dir_prefixes(line_tokens, root, coffea4bees_root, file_dirs)
                if stripped.startswith("## "):
                    section_dirs = list(heading_dirs)
            else:
                for d in extract_dir_prefixes(line_tokens, root, coffea4bees_root, heading_dirs + section_dirs):
                    if d not in section_dirs:
                        section_dirs.append(d)
                    if d not in file_dirs:
                        file_dirs.append(d)

            line_dirs = extract_dir_prefixes(line_tokens, root, coffea4bees_root, heading_dirs + section_dirs)
            context_dirs = list(dict.fromkeys(line_dirs + heading_dirs + section_dirs + file_dirs))

            for tok in line_tokens:
                if not looks_like_repo_path(tok):
                    continue
                if not resolve_path(tok, md_file, root, coffea4bees_root, context_dirs):
                    missing.append((md_file, lineno, tok))

    if missing:
        print(f"Found {len(missing)} missing path(s):")
        for md_file, lineno, tok in missing:
            rel_md = md_file.relative_to(root)
            print(f"  {rel_md}:{lineno}: {tok}")
        return 1

    print("All checked handbook paths exist.")
    return 0


def main() -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root, help="Path to barista repository root")
    args = parser.parse_args()
    return check_paths(args.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
