# `src/plotting` — Barista Plotting Library

Analysis-agnostic plotting infrastructure built on [hist](https://hist.readthedocs.io) and [mplhep](https://mplhep.readthedocs.io). Used by `coffea4bees` (HH→4b / ttHbb) and other analysis packages that load histograms in the standard coffea format.

## Module Map

```
src/plotting/
├── plots.py                        # Public API: makePlot(), make2DPlot(), load_hists(), parse_args()
├── iPlot_config.py                 # plot_config dataclass ("cfg" threaded through plotting)
├── plot_types.py                   # Typed contracts: RenderOptions, PlotData, HistEntry
├── helpers.py                      # Utilities: colors, ratio math, hist construction, file I/O
├── helpers_make_plot_dict.py       # Data layer: hist.Hist -> plot_data dict
├── helpers_make_plot.py            # Render layer: plot_data dict -> matplotlib figure
├── plot_from_yaml.py               # Re-render plots from saved plot_data YAML files
├── make_gallery.py                 # Build static HTML gallery (index.html) for plot trees
├── make_limit_plot.py              # Plot expected/observed Combine limits from JSON
├── plot_self_coupling_projection.py # Project kappa_lambda 68% CL bounds vs luminosity
├── pb_deploy_plots.py              # Copy plots recursively with optional PDF->PNG conversion
├── pb_pdf_to_png.py                # Batch PDF->PNG conversion via pdftocairo
├── yaml_to_hepdata.py              # Convert plot YAML to HEPData submission format
└── numpy2_pickle_compat.py         # numpy._core alias for unpickling numpy>=2 files under numpy 1.x
```

Analysis packages add a thin wrapper on top (e.g., `coffea4bees/plots/plots.py:load_config_4b`).

## Architecture: Two-Layer Design

```
makePlot(cfg, var, cut, axis_opts, **kwargs)
         │
         ▼
 ┌───────────────────────────────┐
 │  Data layer                   │  helpers_make_plot_dict.py
 │  hist.Hist -> plot_data dict  │
 └───────────┬───────────────────┘
             │  plot_data = {"hists":{}, "stack":{}, "ratio":{}, ...}
             ▼
 ┌───────────────────────────────┐
 │  Render layer                 │  helpers_make_plot.py
 │  plot_data dict -> fig, ax    │
 └───────────────────────────────┘
```

- **Data layer**: handles histogram axes, cuts, processes, years, and stacking rules; extracts arrays into `plot_data`.
- **Render layer**: reads `plot_data` and `RenderOptions` ([`plot_types.py`](plot_types.py)) to drive matplotlib/mplhep.

## The `plot_config` Object (`cfg`)

Defined in [`iPlot_config.py`](iPlot_config.py):

| Attribute | Type | Purpose |
|---|---|---|
| `hists` | `list[dict]` | One entry per input file; each has `hists[var]` (`hist.Hist`) and `categories` |
| `plotConfig` | `dict` | YAML-loaded process/stack/ratio definitions |
| `axisLabelsDict` | `dict` | `{hist_key: {axis_name: [values]}}` populated by `read_axes_and_cuts()` |
| `cutListDict` | `dict` | `{hist_key: [cut_names]}` (boolean axes become cuts) |
| `axisLabels` | `dict` | Alias into `axisLabelsDict[hist_key]` |
| `cutList` | `list` | Alias into `cutListDict[hist_key]` |
| `hist_key` | `str` | Active histogram collection (e.g., `"hists"` or `"hists_ttbar"`), switched via `cfg.set_hist_key(key)` |
| `category_key` | `str` | Derived from `hist_key` (`categories` or `categories_ttbar`) |
| `outputFolder` | `str\|None` | If set, plots are saved under this directory |
| `fileLabels` | `list[str]` | Labels when comparing multiple input files |
| `combine_input_files` | `bool` | If `True`, sum histograms across input files instead of overlaying |

```python
from src.plotting.iPlot_config import plot_config
from src.plotting.plots import load_hists, read_axes_and_cuts

cfg = plot_config()
cfg.plotConfig = load_config_4b("coffea4bees/plots/metadata/plotsAll.yml")
cfg.hists = load_hists(["hists.coffea"])
cfg.axisLabelsDict, cfg.cutListDict = read_axes_and_cuts(
    cfg.hists, cfg.plotConfig, hist_keys=["hists", "hists_ttbar"]
)
cfg.set_hist_key("hists")
```

## Public API (`plots.py`)

- `makePlot(cfg, var, cut, axis_opts, **kwargs) -> (fig, ax)`
- `make2DPlot(cfg, process, var, cut, axis_opts, **kwargs) -> (fig, ax)`

If any of `cut`, `var`, `process`, `year`, or an `axis_opts` value is a `list` (or `len(cfg.hists) > 1` with `not cfg.combine_input_files`), `makePlot` routes to overlay mode (`get_plot_dict_from_list`); otherwise it uses stack+config mode (`get_plot_dict_from_config`).

> **Agents:** `axis_opts` is mutated in-place in some call paths; pass a fresh dict or copy if reusing it.

## Common `kwargs` and `RenderOptions`

See [`plot_types.py`](plot_types.py) for the full `RenderOptions` dataclass:

- **Selection & data**: `process`, `year` (`"RunII"` sums all years), `rebin` (int), `var_over_ride` (dict), `hist_key_list` (list), `labels` (list), `fileLabels` (list)
- **Scaling & normalization**: `norm` (`bool`), `add_flow` (`bool`), `yscale` (`"log"`), `xscale` (`"log"`), `xlim`, `ylim`, `zlim` (2D)
- **Uniform bins**: `uniform_bins` (`bool`), `uniform_bins_tick_step` (`int`), `uniform_bins_fontsize` (`int`)
- **Ratio panel**: `doRatio` (`bool`, aliases `ratio`/`do_ratio`), `rlim` (default `(0, 2)`), `rlabel` (default `"Ratio"`), `ratio_line_value` (default `1.0`)
- **Labels & output**: `xlabel`, `ylabel`, `legend`, `legend_loc`, `legend_order`, `legend_fontsize`, `CMSText`, `year_str`, `do_title`, `title` (2D), `text` (dict), `outputFolder`, `fmt` (default `"pdf"` in `RenderOptions`, `"pdf,png"` in `init_arg_parser()`), `dpi`, `write_yaml`, `debug`
- **2D overlays**: `full`, `plot_contour`, `hh4b_sr_params`, `plot_leadst_lines`, `plot_sublst_lines`, `plot_ttHbb_sr`, `ttHbb_sr_params`, `shapes`

## CLI Utilities

### Batch & Interactive Plotting (`coffea4bees/plots/`)

```bash
# Interactive REPL
./run_container python -i coffea4bees/plots/iPlot.py hists.coffea -m coffea4bees/plots/metadata/plotsAll.yml

# Batch plots
./run_container python coffea4bees/plots/makePlots.py hists.coffea \
    -m coffea4bees/plots/metadata/plotsAll.yml \
    --modifiers coffea4bees/plots/metadata/plotModifiers.yml \
    -o plots/
```

### Static HTML Gallery (`make_gallery.py`)

```bash
python src/plotting/make_gallery.py plots/ --title "Plots" -m coffea4bees/plots/metadata/plotsAll.yml
```

### Re-plot from YAML (`plot_from_yaml.py`)

```bash
./run_container python src/plotting/plot_from_yaml.py --input_yaml_files plot_data.yaml -o replot/
```

### Limit Comparison (`make_limit_plot.py`)

```bash
./run_container python src/plotting/make_limit_plot.py \
    -i limits_a.json limits_b.json -l "Label A" "Label B" -o limit_plot.png
```

### HEPData Export (`yaml_to_hepdata.py`)

```bash
pixi run -e hepdata python src/plotting/yaml_to_hepdata.py \
    -o plotsForPaper/hepdata_submission/ \
    coffea4bees/archive/plotsForPaper/SvB_MA_postfitplots_fit_b_138.yaml
pixi run -e hepdata hepdata-validate -d plotsForPaper/hepdata_submission/
```

## HH→4b Overlays & κλ Reweighting

- **2D SR contours**: `plot_border_SR()` draws the four elliptic SR contours in `(m_lead, m_subl)` around `(127.5, 122.5)` (HH), `(127.5, 89.18)` / `(92.82, 122.5)` (ZH), and `(92.82, 89.18)` (ZZ), with `plot_leadst_lines()` and `plot_sublst_lines()` for jet $p_T$ cuts.
- **κλ reweighting**: passing `process="HH4b_kl2"` (or any numeric κλ) invokes `helpers.make_klambda_hist` using the EFT basis samples (`HH4b_kl0`, `HH4b_kl1`, `HH4b_kl2p45`, `HH4b_kl5`) and `src/physics/dihiggs/di_higgs.py`.

## Known Limitations

- `read_axes_and_cuts` skips axes with `extent > 20`; variable-bin axes used as category axes are ignored.
- Legacy `hist.axis.IntCategory` region/tag axes require a `codes` mapping in `plotConfig`.
