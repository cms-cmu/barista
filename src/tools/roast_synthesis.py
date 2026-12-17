"""Synthesis slide deck builder for `bin/roast publish`.

Stdlib-only helper that resolves a declarative per-analysis JSON slide manifest
against the published plot files of a roast, emits:
  - synthesis.json  (machine-readable manifest for cross-roast comparison)
  - synthesis.html  (standalone interactive deck with Print/PDF + Compare mode)
  - inline HTML card + CSS/JS snippet for embedding into roast index.html
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX-style path glob supporting ``**``, ``*``, and ``?``.

    Unlike ``fnmatch``, single ``*`` does not cross ``/``, while ``**`` matches
    across path separators (and ``**/`` matches zero or more directories).
    """
    pat = pattern.lstrip("./")
    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            out.append("(?:.+/)?")
            i += 3
        elif pat[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def match_path_glob(path: str, pattern: str) -> bool:
    """Return True if *path* matches POSIX glob *pattern*."""
    return bool(_glob_to_regex(pattern).match(path.lstrip("./")))


def load_synthesis_spec(
    repo_root: Path,
    analysis: str,
    explicit_path: str | Path | None = None,
) -> dict | None:
    """Locate and load the JSON synthesis slide spec for *analysis*."""
    candidates: list[Path] = []
    if explicit_path:
        p = Path(explicit_path)
        candidates.append(p if p.is_absolute() else repo_root / p)

    if analysis:
        cfg_dirs = [
            repo_root / "coffea4bees" / "workflows" / "config",
            repo_root / "bbreww" / "workflows" / "config",
            repo_root / "src" / "workflows",
        ]
        # Exact analysis name first, then base prefix (e.g. HH4b_lowpt -> HH4b)
        names = [analysis]
        if "_" in analysis:
            names.append(analysis.split("_", 1)[0])
        for d in cfg_dirs:
            for name in names:
                candidates.append(d / f"synthesis_{name}.json")
                candidates.append(d / f"synthesis_{name.lower()}.json")

    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("slides"), list):
                    data["_source"] = str(cand)
                    return data
            except Exception:
                continue
    return None


def resolve_synthesis(
    roast: dict,
    spec: dict,
    plot_files: list[str],
    pages: list[str] | None = None,
) -> dict:
    """Resolve *spec* slide globs against *plot_files* and *pages*."""
    sorted_plots = sorted(set(p.lstrip("./") for p in plot_files if p))
    sorted_pages = sorted(set(p.lstrip("./") for p in (pages or []) if p))

    resolved_slides: list[dict] = []
    for idx, raw in enumerate(spec.get("slides", []), start=1):
        if not isinstance(raw, dict):
            continue
        slide_id = str(raw.get("id") or f"slide_{idx}")
        slide_plots: list[dict] = []
        seen_paths: set[str] = set()
        for entry in raw.get("plots", []):
            if isinstance(entry, str):
                label, glob_pat = Path(entry).stem, entry
            elif isinstance(entry, dict):
                glob_pat = str(entry.get("glob") or entry.get("path") or "")
                label = str(entry.get("label") or Path(glob_pat).stem)
            else:
                continue
            if not glob_pat:
                continue
            rx = _glob_to_regex(glob_pat)
            matched = next((p for p in sorted_plots if rx.match(p)), None)
            if matched and matched not in seen_paths:
                seen_paths.add(matched)
                slide_plots.append({"label": label, "path": matched})

        if not slide_plots:
            continue

        summary_link = ""
        raw_link = str(raw.get("summary_link") or "").strip()
        if raw_link:
            rx_link = _glob_to_regex(raw_link)
            summary_link = next((p for p in sorted_pages if rx_link.match(p)), "")

        resolved_slides.append(
            {
                "id": slide_id,
                "phase": str(raw.get("phase") or ""),
                "title": str(raw.get("title") or slide_id),
                "subtitle": str(raw.get("subtitle") or ""),
                "summary_link": summary_link,
                "plots": slide_plots,
            }
        )

    pub = roast.get("publish") or {}
    return {
        "schema_version": 1,
        "roast_id": str(roast.get("id", "")),
        "label": str(roast.get("label", "")),
        "analysis": str(roast.get("analysis") or spec.get("analysis") or ""),
        "owner": str(roast.get("owner", "")),
        "created": str(roast.get("created", "")),
        "published": str(pub.get("ts", "")),
        "url": str(pub.get("url", "")),
        "slides": resolved_slides,
    }


def _safe_json_for_script(obj: dict) -> str:
    """Serialize *obj* to JSON safe to embed inside an HTML ``<script>`` tag."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def render_inline_synthesis_card(synthesis: dict | None) -> tuple[str, str, str]:
    """Return ``(card_html, extra_css, extra_js)`` for embedding in ``index.html``."""
    if not synthesis or not synthesis.get("slides"):
        return "", "", ""

    slides = synthesis["slides"]
    n_slides = len(slides)

    pills_html = []
    for i, sl in enumerate(slides):
        phase = html.escape(sl.get("phase", ""))
        title = html.escape(sl.get("title", f"Slide {i+1}"))
        active = " active" if i == 0 else ""
        prefix = f"{phase}: " if phase else ""
        pills_html.append(
            f'<button type="button" class="syn-pill{active}" data-idx="{i}" '
            f'title="{prefix}{title}">{i+1}. {title}</button>'
        )

    slides_html = []
    for i, sl in enumerate(slides):
        phase = html.escape(sl.get("phase", ""))
        title = html.escape(sl.get("title", ""))
        subtitle = html.escape(sl.get("subtitle", ""))
        summary_link = sl.get("summary_link", "")
        plots = sl.get("plots", [])
        cols_cls = (
            "syn-grid-1"
            if len(plots) == 1
            else ("syn-grid-3" if len(plots) == 3 else "syn-grid-2")
        )
        phase_badge = f'<span class="badge badge-analysis">{phase}</span> ' if phase else ""
        link_html = (
            f'<a href="{html.escape(summary_link)}" class="pill-link" target="_blank">Open Source Summary ↗</a>'
            if summary_link
            else ""
        )
        plot_items = []
        for pl in plots:
            pl_label = html.escape(pl.get("label", ""))
            pl_path = html.escape(pl.get("path", ""))
            plot_items.append(
                f"""
                <figure class="syn-fig">
                    <div class="syn-img-wrap" data-src="{pl_path}" data-caption="{pl_label}">
                        <img src="{pl_path}" alt="{pl_label}" loading="lazy">
                    </div>
                    <figcaption>
                        <span>{pl_label}</span>
                        <a href="{pl_path}" target="_blank" class="syn-open-raw" title="Open full-resolution image">↗</a>
                    </figcaption>
                </figure>"""
            )
        active = " active" if i == 0 else ""
        slides_html.append(
            f"""
            <div class="syn-slide{active}" data-idx="{i}">
                <div class="syn-slide-head">
                    <div>
                        <div class="syn-slide-title">{phase_badge}{title}</div>
                        {f'<div class="syn-slide-sub">{subtitle}</div>' if subtitle else ''}
                    </div>
                    <div class="syn-slide-links">{link_html}</div>
                </div>
                <div class="syn-grid {cols_cls}">
                    {''.join(plot_items)}
                </div>
            </div>"""
        )

    card_html = f"""
    <div class="card syn-card" style="margin-bottom: 1.5rem;">
        <div class="card-header" style="flex-wrap: wrap; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <h2>🎞️ Synthesis</h2>
                <span class="chip chip-accent" id="synCounter">Slide 1 / {n_slides}</span>
            </div>
            <div class="syn-toolbar">
                <button type="button" class="syn-nav-btn" id="synPrev" title="Previous slide">← Prev</button>
                <button type="button" class="syn-nav-btn" id="synNext" title="Next slide">Next →</button>
                <a href="synthesis.html" class="pill-link" target="_blank">Full Deck ↗</a>
                <a href="synthesis.html#compare" class="pill-link" target="_blank">Compare ⇄</a>
                <a href="synthesis.html?print=1" class="pill-link" target="_blank">Print / PDF</a>
            </div>
        </div>
        <div class="syn-pills" id="synPills">
            {''.join(pills_html)}
        </div>
        <div class="card-body syn-stage">
            {''.join(slides_html)}
        </div>
    </div>
    <div class="syn-lightbox" id="synLightbox" aria-hidden="true">
        <div class="syn-lb-inner">
            <div class="syn-lb-bar">
                <span id="synLbCaption"></span>
                <div style="display:flex; gap:8px; align-items:center;">
                    <a id="synLbRaw" href="#" target="_blank" class="pill-link">Open image ↗</a>
                    <button type="button" class="syn-nav-btn" id="synLbClose">✕ Close</button>
                </div>
            </div>
            <img id="synLbImg" src="" alt="">
        </div>
    </div>"""

    extra_css = """
        .syn-toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
        .syn-nav-btn {
            padding: 3px 10px;
            border-radius: 4px;
            border: 1px solid var(--line);
            background: #ffffff;
            color: var(--fg);
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
        }
        .syn-nav-btn:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
        .syn-pills {
            display: flex;
            gap: 6px;
            padding: 10px 18px;
            background: #f8fafc;
            border-bottom: 1px solid var(--line);
            overflow-x: auto;
        }
        .syn-pill {
            flex: 0 0 auto;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid var(--line);
            background: #ffffff;
            color: var(--muted);
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            white-space: nowrap;
        }
        .syn-pill:hover { border-color: #93c5fd; color: var(--fg); }
        .syn-pill.active { background: var(--accent); border-color: var(--accent); color: #ffffff; font-weight: 600; }
        .syn-slide { display: none; }
        .syn-slide.active { display: block; }
        .syn-slide-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 14px;
        }
        .syn-slide-title { font-size: 15.5px; font-weight: 700; color: var(--fg); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .syn-slide-sub { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
        .syn-grid { display: grid; gap: 14px; }
        .syn-grid-1 { grid-template-columns: minmax(0, 760px); justify-content: center; }
        .syn-grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .syn-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        @media (max-width: 900px) { .syn-grid-2, .syn-grid-3 { grid-template-columns: 1fr; } }
        .syn-fig {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
            background: #ffffff;
            display: flex;
            flex-direction: column;
        }
        .syn-img-wrap {
            padding: 8px;
            background: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: zoom-in;
            min-height: 220px;
        }
        .syn-img-wrap img { max-width: 100%; max-height: 360px; height: auto; object-fit: contain; display: block; }
        .syn-fig figcaption {
            padding: 7px 10px;
            border-top: 1px solid var(--line);
            background: #fafbfc;
            font-size: 12px;
            font-weight: 600;
            color: var(--fg);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }
        .syn-open-raw { color: var(--accent); text-decoration: none; font-weight: 700; }
        .syn-lightbox {
            display: none;
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.82);
            z-index: 1000;
            align-items: center;
            justify-content: center;
            padding: 24px;
        }
        .syn-lightbox.open { display: flex; }
        .syn-lb-inner {
            background: #ffffff;
            border-radius: 10px;
            max-width: 94vw;
            max-height: 92vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            box-shadow: 0 20px 50px rgba(0,0,0,0.35);
        }
        .syn-lb-bar {
            padding: 10px 14px;
            border-bottom: 1px solid var(--line);
            background: #f8fafc;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            font-size: 13px;
            font-weight: 600;
        }
        #synLbImg { max-width: 92vw; max-height: 82vh; object-fit: contain; padding: 12px; background: #ffffff; }
    """

    extra_js = """
        (function() {
            const slides = Array.from(document.querySelectorAll('.syn-slide'));
            const pills = Array.from(document.querySelectorAll('.syn-pill'));
            const counter = document.getElementById('synCounter');
            if (!slides.length) return;
            let idx = 0;
            function show(n) {
                idx = (n + slides.length) % slides.length;
                slides.forEach((s, i) => s.classList.toggle('active', i === idx));
                pills.forEach((p, i) => p.classList.toggle('active', i === idx));
                if (counter) counter.textContent = `Slide ${idx + 1} / ${slides.length}`;
                if (pills[idx]) pills[idx].scrollIntoView({ behavior: 'smooth', inline: 'nearest', block: 'nearest' });
            }
            const prev = document.getElementById('synPrev');
            const next = document.getElementById('synNext');
            if (prev) prev.addEventListener('click', () => show(idx - 1));
            if (next) next.addEventListener('click', () => show(idx + 1));
            pills.forEach(p => p.addEventListener('click', () => show(Number(p.dataset.idx))));

            const lb = document.getElementById('synLightbox');
            const lbImg = document.getElementById('synLbImg');
            const lbCap = document.getElementById('synLbCaption');
            const lbRaw = document.getElementById('synLbRaw');
            const lbClose = document.getElementById('synLbClose');
            document.querySelectorAll('.syn-img-wrap').forEach(el => {
                el.addEventListener('click', () => {
                    if (!lb || !lbImg) return;
                    lbImg.src = el.dataset.src || '';
                    if (lbCap) lbCap.textContent = el.dataset.caption || '';
                    if (lbRaw) lbRaw.href = el.dataset.src || '#';
                    lb.classList.add('open');
                });
            });
            function closeLb() { if (lb) lb.classList.remove('open'); }
            if (lbClose) lbClose.addEventListener('click', closeLb);
            if (lb) lb.addEventListener('click', e => { if (e.target === lb) closeLb(); });
            document.addEventListener('keydown', e => {
                if (e.key === 'Escape') closeLb();
            });
        })();
    """

    return card_html, extra_css, extra_js


def generate_synthesis_html(synthesis: dict) -> str:
    """Generate standalone ``synthesis.html`` presentation deck with Print/PDF and Compare mode."""
    rid = html.escape(str(synthesis.get("roast_id", "")))
    label = html.escape(str(synthesis.get("label", "")))
    analysis = html.escape(str(synthesis.get("analysis", "")))
    data_json = _safe_json_for_script(synthesis)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Synthesis — {rid}</title>
    <style>
        :root {{
            --bg: #f1f5f9;
            --card: #ffffff;
            --fg: #0f172a;
            --muted: #64748b;
            --line: #e2e8f0;
            --accent: #2563eb;
            --accent-soft: #eff6ff;
            --compare-accent: #7c3aed;
            --compare-soft: #f5f3ff;
            --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: var(--bg);
            color: var(--fg);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }}
        .topbar {{
            position: sticky;
            top: 0;
            z-index: 20;
            background: #ffffff;
            border-bottom: 1px solid var(--line);
            padding: 10px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .brand {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 700;
            background: var(--accent-soft);
            color: var(--accent);
            border: 1px solid #bfdbfe;
            font-family: var(--mono);
        }}
        .badge-cmp {{
            background: var(--compare-soft);
            color: var(--compare-accent);
            border-color: #ddd6fe;
        }}
        .brand-title {{ font-size: 14px; font-weight: 700; }}
        .brand-sub {{ font-size: 12px; color: var(--muted); }}
        .controls {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
        .btn {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 5px 11px;
            border-radius: 6px;
            border: 1px solid var(--line);
            background: #ffffff;
            color: var(--fg);
            font-size: 12.5px;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
        }}
        .btn:hover {{ border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }}
        .btn-primary {{ background: var(--accent); border-color: var(--accent); color: #ffffff; }}
        .btn-primary:hover {{ background: #1d4ed8; color: #ffffff; }}
        .counter {{ font-size: 12.5px; font-weight: 700; color: var(--muted); padding: 0 6px; font-family: var(--mono); }}

        .compare-bar {{
            display: none;
            background: var(--compare-soft);
            border-bottom: 1px solid #ddd6fe;
            padding: 10px 20px;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .compare-bar.open {{ display: flex; }}
        .compare-bar input {{
            flex: 1 1 320px;
            max-width: 560px;
            padding: 6px 10px;
            border: 1px solid #c4b5fd;
            border-radius: 6px;
            font-size: 13px;
            font-family: var(--mono);
            background: #ffffff;
        }}
        .compare-status {{ font-size: 12.5px; color: var(--compare-accent); font-weight: 500; }}

        .pillbar {{
            background: #fafbfc;
            border-bottom: 1px solid var(--line);
            padding: 8px 20px;
            display: flex;
            gap: 6px;
            overflow-x: auto;
        }}
        .pill {{
            flex: 0 0 auto;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid var(--line);
            background: #ffffff;
            color: var(--muted);
            font-size: 12px;
            cursor: pointer;
            white-space: nowrap;
        }}
        .pill.active {{ background: var(--accent); border-color: var(--accent); color: #ffffff; font-weight: 600; }}

        main {{
            flex: 1;
            width: 100%;
            max-width: 1460px;
            margin: 18px auto;
            padding: 0 20px 24px;
        }}
        .slide {{
            display: none;
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 22px 26px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        }}
        .slide.active {{ display: block; }}
        body.overview-mode .slide {{ display: block; margin-bottom: 20px; }}
        .slide-head {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 12px;
            flex-wrap: wrap;
            padding-bottom: 14px;
            margin-bottom: 16px;
            border-bottom: 1px solid var(--line);
        }}
        .slide-title {{ font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
        .slide-sub {{ font-size: 13px; color: var(--muted); margin-top: 4px; }}
        .slide-meta {{ font-size: 11.5px; color: var(--muted); font-family: var(--mono); margin-top: 2px; }}

        .plot-grid {{ display: grid; gap: 16px; }}
        .grid-1 {{ grid-template-columns: minmax(0, 860px); justify-content: center; }}
        .grid-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .grid-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        @media (max-width: 900px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}

        .fig {{
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
            background: #ffffff;
            display: flex;
            flex-direction: column;
        }}
        .fig-body {{
            padding: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: zoom-in;
            min-height: 240px;
        }}
        .fig-body img {{ max-width: 100%; max-height: 440px; height: auto; object-fit: contain; display: block; }}
        .fig-cap {{
            padding: 7px 11px;
            border-top: 1px solid var(--line);
            background: #fafbfc;
            font-size: 12.5px;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }}

        .cmp-pair {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 16px;
            padding: 12px;
            border: 1px solid var(--line);
            border-radius: 10px;
            background: #fafbfc;
        }}
        .cmp-pair-title {{
            grid-column: 1 / -1;
            font-size: 13.5px;
            font-weight: 700;
            color: var(--fg);
        }}
        .cmp-missing {{
            min-height: 220px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--muted);
            font-style: italic;
            font-size: 13px;
            background: #f8fafc;
        }}

        .lightbox {{
            display: none;
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.85);
            z-index: 100;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }}
        .lightbox.open {{ display: flex; }}
        .lb-box {{
            background: #ffffff;
            border-radius: 10px;
            max-width: 95vw;
            max-height: 94vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .lb-head {{
            padding: 10px 14px;
            border-bottom: 1px solid var(--line);
            background: #f8fafc;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 14px;
            font-size: 13px;
            font-weight: 600;
        }}
        #lbImg {{ max-width: 93vw; max-height: 84vh; object-fit: contain; padding: 10px; }}

        @media print {{
            @page {{ size: landscape; margin: 8mm; }}
            body {{ background: #ffffff; }}
            .topbar, .compare-bar, .pillbar, .lightbox, .no-print {{ display: none !important; }}
            main {{ max-width: none; margin: 0; padding: 0; }}
            .slide {{
                display: block !important;
                border: none;
                box-shadow: none;
                border-radius: 0;
                padding: 4mm 6mm;
                break-after: page;
                page-break-after: always;
            }}
            .slide:last-child {{ break-after: auto; page-break-after: auto; }}
            .fig-body {{ min-height: 0; padding: 4px; }}
            .fig-body img {{ max-height: 66mm; }}
            .grid-1 .fig-body img {{ max-height: 135mm; }}
        }}
    </style>
</head>
<body>
    <div class="topbar">
        <div class="brand">
            <a href="index.html" class="btn">← Roast Index</a>
            <span class="badge">{analysis}</span>
            <div>
                <div class="brand-title">{rid}</div>
                <div class="brand-sub">{label}</div>
            </div>
        </div>
        <div class="controls">
            <button type="button" class="btn" id="btnPrev" title="Previous (←)">← Prev</button>
            <span class="counter" id="slideCounter">1 / 1</span>
            <button type="button" class="btn" id="btnNext" title="Next (→)">Next →</button>
            <button type="button" class="btn" id="btnOverview" title="Toggle all slides (G)">▦ All Slides</button>
            <button type="button" class="btn" id="btnCompare" title="Compare against another roast">⇄ Compare</button>
            <button type="button" class="btn btn-primary" id="btnPrint" title="Print or Save as PDF">🖨 Print / PDF</button>
            <a href="synthesis.json" class="btn" target="_blank">JSON</a>
        </div>
    </div>

    <div class="compare-bar" id="compareBar">
        <strong style="font-size:13px;">Compare with roast:</strong>
        <input type="text" id="compareInput" placeholder="Enter sibling roast ID (e.g. ttHbb_...) or URL to synthesis.json">
        <button type="button" class="btn btn-primary" id="btnLoadCompare">Load</button>
        <button type="button" class="btn" id="btnClearCompare">Clear</button>
        <span class="compare-status" id="compareStatus"></span>
    </div>

    <div class="pillbar" id="pillbar"></div>
    <main id="stage"></main>

    <div class="lightbox" id="lightbox">
        <div class="lb-box">
            <div class="lb-head">
                <span id="lbCaption"></span>
                <div style="display:flex; gap:8px;">
                    <a id="lbRaw" href="#" target="_blank" class="btn">Open image ↗</a>
                    <button type="button" class="btn" id="lbClose">✕ Close</button>
                </div>
            </div>
            <img id="lbImg" src="" alt="">
        </div>
    </div>

    <script>
        const BASE = {data_json};
        let CMP = null;
        let CMP_PREFIX = '';
        let currentIdx = 0;

        const stage = document.getElementById('stage');
        const pillbar = document.getElementById('pillbar');
        const counter = document.getElementById('slideCounter');
        const compareBar = document.getElementById('compareBar');
        const compareInput = document.getElementById('compareInput');
        const compareStatus = document.getElementById('compareStatus');

        function esc(s) {{
            return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
        }}

        function buildSlideList() {{
            if (!CMP) {{
                return BASE.slides.map(s => ({{ id: s.id, base: s, cmp: null }}));
            }}
            const cmpById = new Map((CMP.slides || []).map(s => [s.id, s]));
            const used = new Set();
            const merged = BASE.slides.map(s => {{
                const m = cmpById.get(s.id) || null;
                if (m) used.add(s.id);
                return {{ id: s.id, base: s, cmp: m }};
            }});
            for (const s of (CMP.slides || [])) {{
                if (!used.has(s.id)) merged.push({{ id: s.id, base: null, cmp: s }});
            }}
            return merged;
        }}

        function renderFigure(plot, prefix, badgeHtml) {{
            if (!plot) {{
                return `<div class="fig"><div class="cmp-missing">Plot not present in this roast</div></div>`;
            }}
            const src = prefix + plot.path;
            const cap = esc(plot.label || plot.path);
            return `
                <figure class="fig">
                    <div class="fig-body" data-src="${{esc(src)}}" data-caption="${{cap}}">
                        <img src="${{esc(src)}}" alt="${{cap}}" loading="lazy">
                    </div>
                    <figcaption class="fig-cap">
                        <span>${{badgeHtml || ''}} ${{cap}}</span>
                        <a href="${{esc(src)}}" target="_blank" class="no-print" style="color:var(--accent);text-decoration:none;">↗</a>
                    </figcaption>
                </figure>`;
        }}

        function renderAll() {{
            const items = buildSlideList();
            pillbar.innerHTML = '';
            stage.innerHTML = '';
            if (!items.length) {{
                stage.innerHTML = '<div class="slide active"><p>No slides resolved for this roast.</p></div>';
                counter.textContent = '0 / 0';
                return;
            }}
            if (currentIdx >= items.length) currentIdx = 0;

            items.forEach((item, i) => {{
                const ref = item.base || item.cmp;
                const pill = document.createElement('button');
                pill.type = 'button';
                pill.className = 'pill' + (i === currentIdx ? ' active' : '');
                pill.textContent = `${{i + 1}}. ${{ref.title}}`;
                pill.addEventListener('click', () => showSlide(i));
                pillbar.appendChild(pill);

                const sec = document.createElement('section');
                sec.className = 'slide' + (i === currentIdx ? ' active' : '');
                const phaseHtml = ref.phase ? `<span class="badge">${{esc(ref.phase)}}</span>` : '';
                const srcLink = item.base && item.base.summary_link
                    ? `<a href="${{esc(item.base.summary_link)}}" target="_blank" class="btn no-print">Source Summary ↗</a>`
                    : '';

                let bodyHtml = '';
                if (!CMP) {{
                    const plots = (item.base && item.base.plots) || [];
                    const gcls = plots.length === 1 ? 'grid-1' : (plots.length === 3 ? 'grid-3' : 'grid-2');
                    bodyHtml = `<div class="plot-grid ${{gcls}}">${{plots.map(p => renderFigure(p, '', '')).join('')}}</div>`;
                }} else {{
                    const bPlots = (item.base && item.base.plots) || [];
                    const cPlots = (item.cmp && item.cmp.plots) || [];
                    const maxN = Math.max(bPlots.length, cPlots.length);
                    const bTag = `<span class="badge">A: ${{esc(BASE.label || BASE.roast_id)}}</span>`;
                    const cTag = `<span class="badge badge-cmp">B: ${{esc(CMP.label || CMP.roast_id)}}</span>`;
                    const rows = [];
                    for (let k = 0; k < maxN; k++) {{
                        const bp = bPlots[k] || null;
                        const cp = cPlots[k] || null;
                        const slotLabel = (bp && bp.label) || (cp && cp.label) || `Plot ${{k + 1}}`;
                        rows.push(`
                            <div class="cmp-pair">
                                <div class="cmp-pair-title">${{esc(slotLabel)}}</div>
                                ${{renderFigure(bp, '', bTag)}}
                                ${{renderFigure(cp, CMP_PREFIX, cTag)}}
                            </div>`);
                    }}
                    bodyHtml = rows.join('');
                }}

                sec.innerHTML = `
                    <div class="slide-head">
                        <div>
                            <div class="slide-title">${{phaseHtml}} ${{esc(ref.title)}}</div>
                            ${{ref.subtitle ? `<div class="slide-sub">${{esc(ref.subtitle)}}</div>` : ''}}
                            <div class="slide-meta">${{esc(BASE.roast_id)}}${{CMP ? '  vs  ' + esc(CMP.roast_id) : ''}}</div>
                        </div>
                        <div>${{srcLink}}</div>
                    </div>
                    ${{bodyHtml}}`;
                stage.appendChild(sec);
            }});

            stage.querySelectorAll('.fig-body').forEach(el => {{
                el.addEventListener('click', () => openLb(el.dataset.src, el.dataset.caption));
            }});
            updateActive();
        }}

        function updateActive() {{
            const slides = Array.from(stage.querySelectorAll('.slide'));
            const pills = Array.from(pillbar.querySelectorAll('.pill'));
            slides.forEach((s, i) => s.classList.toggle('active', i === currentIdx));
            pills.forEach((p, i) => p.classList.toggle('active', i === currentIdx));
            counter.textContent = `${{currentIdx + 1}} / ${{slides.length}}`;
            if (pills[currentIdx]) pills[currentIdx].scrollIntoView({{ behavior: 'smooth', inline: 'nearest', block: 'nearest' }});
        }}

        function showSlide(n) {{
            const total = stage.querySelectorAll('.slide').length;
            if (!total) return;
            document.body.classList.remove('overview-mode');
            currentIdx = (n + total) % total;
            updateActive();
        }}

        async function loadCompare(rawVal) {{
            const val = (rawVal || '').trim();
            if (!val) return;
            let jsonUrl = val;
            if (!val.endsWith('.json')) {{
                const clean = val.replace(/\\/+$/, '');
                jsonUrl = (clean.includes('/') || clean.startsWith('http')) ? `${{clean}}/synthesis.json` : `../${{clean}}/synthesis.json`;
            }}
            compareStatus.textContent = `Loading ${{jsonUrl}}...`;
            try {{
                const resp = await fetch(jsonUrl);
                if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
                CMP = await resp.json();
                CMP_PREFIX = jsonUrl.slice(0, jsonUrl.lastIndexOf('/') + 1);
                compareStatus.textContent = `Comparing against ${{CMP.roast_id || val}} (${{(CMP.slides || []).length}} slides)`;
                renderAll();
            }} catch (err) {{
                compareStatus.textContent = `Failed to load ${{jsonUrl}}: ${{err.message}}`;
            }}
        }}

        const lb = document.getElementById('lightbox');
        const lbImg = document.getElementById('lbImg');
        const lbCaption = document.getElementById('lbCaption');
        const lbRaw = document.getElementById('lbRaw');
        function openLb(src, cap) {{
            lbImg.src = src || '';
            lbCaption.textContent = cap || '';
            lbRaw.href = src || '#';
            lb.classList.add('open');
        }}
        function closeLb() {{ lb.classList.remove('open'); }}
        document.getElementById('lbClose').addEventListener('click', closeLb);
        lb.addEventListener('click', e => {{ if (e.target === lb) closeLb(); }});

        document.getElementById('btnPrev').addEventListener('click', () => showSlide(currentIdx - 1));
        document.getElementById('btnNext').addEventListener('click', () => showSlide(currentIdx + 1));
        document.getElementById('btnOverview').addEventListener('click', () => document.body.classList.toggle('overview-mode'));
        document.getElementById('btnCompare').addEventListener('click', () => compareBar.classList.toggle('open'));
        document.getElementById('btnPrint').addEventListener('click', () => window.print());
        document.getElementById('btnLoadCompare').addEventListener('click', () => loadCompare(compareInput.value));
        document.getElementById('btnClearCompare').addEventListener('click', () => {{
            CMP = null; CMP_PREFIX = ''; compareInput.value = ''; compareStatus.textContent = ''; renderAll();
        }});
        compareInput.addEventListener('keydown', e => {{ if (e.key === 'Enter') loadCompare(compareInput.value); }});

        document.addEventListener('keydown', e => {{
            if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
            if (e.key === 'Escape') closeLb();
            else if (e.key === 'ArrowRight' || e.key === ' ') {{ e.preventDefault(); showSlide(currentIdx + 1); }}
            else if (e.key === 'ArrowLeft') {{ e.preventDefault(); showSlide(currentIdx - 1); }}
            else if (e.key === 'g' || e.key === 'G') document.body.classList.toggle('overview-mode');
        }});

        renderAll();

        const params = new URLSearchParams(window.location.search);
        if (window.location.hash === '#compare' || params.get('compare')) {{
            compareBar.classList.add('open');
            if (params.get('compare')) {{
                compareInput.value = params.get('compare');
                loadCompare(params.get('compare'));
            }}
        }}
        if (params.get('print') === '1') {{
            setTimeout(() => window.print(), 400);
        }}
    </script>
</body>
</html>
"""
