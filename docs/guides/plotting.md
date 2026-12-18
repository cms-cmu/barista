---
title: Plotting Guide
description: How to make 1D/2D plots, interactive REPL plots, batch galleries, limit plots, and HEPData submissions with src/plotting and coffea4bees/plots.
---

Barista's analysis-agnostic plotting library lives in [`src/plotting/`](../../src/plotting/README.md) (built on `hist` and `mplhep`), with HH4b/ttHbb wrappers in `coffea4bees/plots/`.

## Quick Start

### Interactive Plotting (`iPlot.py`)

Launch an interactive Python REPL inside the analysis container:

```bash
./run_container python -i coffea4bees/plots/iPlot.py hists.coffea -m coffea4bees/plots/metadata/plotsAll.yml
```

Inside the REPL:

```python
ls()                         # list available variables
ls("region")                 # list region axis values
info()                       # print full config summary

plot("v4j.mass", cut="passPreSel", region="SR", doRatio=1, rebin=4, yscale="log")
plot("v4j.mass", cut="passPreSel", region=["SR", "SB"], process="data", doRatio=1)
plot2d("quadJet_selected.lead_vs_subl_m", process="Multijet", cut="failSvB", region="SR")
```

Wildcard matching prints matching variable names without plotting: `plot("canJet*", region="SR")`.

### Batch Plotting (`makePlots.py`)

Generate all configured plots from a `.coffea` histogram file:

```bash
./run_container python coffea4bees/plots/makePlots.py hists.coffea \
    -m coffea4bees/plots/metadata/plotsAll.yml \
    --modifiers coffea4bees/plots/metadata/plotModifiers.yml \
    -o plots/
```

Common flags from [`src/plotting/plots.py`](../../src/plotting/plots.py):

- `-f, --format`: output format(s), comma-separated (default `pdf,png`)
- `--only`: plot only specific histograms
- `--max-plots N`: limit plotting to at most `N` priority physics variables (ignored if `--only` is set; enabled with `N=5` in workflow `test=true` runs)
- `-s, --skip`: skip specific histograms
- `--year`: restrict to a specific year
- `--combine_input_files`: sum histograms across multiple input files instead of overlaying
- `-l, --labelNames`: legend labels when comparing multiple input files

### Static HTML Gallery (`make_gallery.py`)

Build a self-contained `index.html` for a directory of rendered plots (works locally or on CERNBox):

```bash
python src/plotting/make_gallery.py plots/ --title "Run2 Plots" -m coffea4bees/plots/metadata/plotsAll.yml
```

Add `--summary var1 var2` to pin key diagnostic plots at the top (or define a `summary:` list in the plot metadata YAML).

---

## Architecture

[`src/plotting/plots.py`](../../src/plotting/plots.py) separates data extraction from matplotlib rendering:

1. **Data layer** ([`src/plotting/helpers_make_plot_dict.py`](../../src/plotting/helpers_make_plot_dict.py)): extracts `hist.Hist` slices, applies cuts/rebinning/normalization, and builds an intermediate `plot_data` dict (`hists`, `stack`, `ratio`, `kwargs`).
2. **Render layer** ([`src/plotting/helpers_make_plot.py`](../../src/plotting/helpers_make_plot.py)): consumes `plot_data` and `RenderOptions` ([`src/plotting/plot_types.py`](../../src/plotting/plot_types.py)) to draw the matplotlib/mplhep figure.

When any of `cut`, `var`, `process`, `year`, or an `axis_opts` value is a `list` (or multiple input files are passed without `combine_input_files`), `makePlot` routes to overlay mode (`get_plot_dict_from_list`); otherwise it uses stack+config mode (`get_plot_dict_from_config`).

> **Agents:** `axis_opts` can be mutated in-place in some call paths; pass a fresh dict or copy if reusing it across calls. Always run `makePlots.py` and `iPlot.py` inside `./run_container` (and on `cmslpc` for large `.coffea` files).

---

## Reproducing Plots from YAML

Pass `write_yaml=True` to `makePlot` / `make2DPlot` to save the `plot_data` dict alongside the PDF. Re-render without re-loading `.coffea` files using [`src/plotting/plot_from_yaml.py`](../../src/plotting/plot_from_yaml.py):

```bash
./run_container python src/plotting/plot_from_yaml.py \
    --input_yaml_files plots/RunII/passPreSel/region_SR/data/v4j_mass.yaml \
    -o replot/
```

---

## Specialized Plotting Utilities

### Limit Comparison Plots (`make_limit_plot.py`)

Plot expected/observed limits from Combine limit JSON files:

```bash
./run_container python src/plotting/make_limit_plot.py \
    -i limits_a.json limits_b.json \
    -l "Channel A" "Channel B" \
    -o limit_plot.png
```

Add `--stat-only` to omit observed points and `--rlabel` to customize the luminosity label.

### HEPData Conversion (`yaml_to_hepdata.py`)

Convert barista plot YAML files into a HEPData submission directory using the `hepdata` pixi environment (defined in `software/pixi/pixi.toml`):

```bash
pixi run -e hepdata python src/plotting/yaml_to_hepdata.py \
    -o plotsForPaper/hepdata_submission/ \
    coffea4bees/archive/plotsForPaper/SvB_MA_postfitplots_fit_b_138.yaml

pixi run -e hepdata hepdata-validate -d plotsForPaper/hepdata_submission/
tar czf hepdata_submission.tar.gz plotsForPaper/hepdata_submission/
```

### κλ Reweighting & 2D Higgs Mass Plane Overlays

- **κλ reweighting:** Passing `process="HH4b_kl2"` (or any numeric κλ) to `iPlot.plot()` combines the four EFT basis samples (`HH4b_kl0`, `HH4b_kl1`, `HH4b_kl2p45`, `HH4b_kl5`) via `helpers.make_klambda_hist` using the interference matrix in `src/physics/dihiggs/di_higgs.py`.
- **2D SR contours:** `make2DPlot(..., plot_contour=True, plot_leadst_lines=True, plot_sublst_lines=True)` draws the HH/ZH/ZZ signal region ellipses and leading/subleading jet $p_T$ cut lines.

### PDF to PNG & Deployment

- [`src/plotting/pb_pdf_to_png.py`](../../src/plotting/pb_pdf_to_png.py): batch-converts PDFs to PNGs using `pdftocairo`.
- [`src/plotting/pb_deploy_plots.py`](../../src/plotting/pb_deploy_plots.py): copies plots to a target directory with optional recursive PDF-to-PNG conversion.
