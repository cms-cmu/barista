import os
import sys
import hist
import yaml
import copy
import argparse
import src.plotting.numpy2_pickle_compat  # noqa: F401  numpy._core alias for unpickling numpy>=2 files under numpy 1.x
from coffea.util import load
import src.plotting.iPlot_config as cfg
import src.plotting.helpers as plot_helpers
import src.plotting.helpers_make_plot_dict as plot_helpers_make_plot_dict
import src.plotting.helpers_make_plot as plot_helpers_make_plot
from src.plotting.plot_types import RenderOptions
from dataclasses import fields as _dataclass_fields

def init_arg_parser():

    parser = argparse.ArgumentParser(description='plots', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(dest="inputFile",
                        default='hists.pkl', nargs='+',
                        help='Input File. Default: hists.pkl')

    parser.add_argument('-l', '--labelNames', dest="fileLabels",
                        default=["fileA", "fileB"], nargs='+',
                        help='label Names when more than one input file')

    parser.add_argument('-o', '--outputFolder', default=None,
                        help='Folder for output folder. Default: plots/')

    parser.add_argument('-m', '--metadata', dest="metadata",
                        default="coffea4bees/plots/metadata/plotsAll.yml",
                        help='Metadata file.')

    parser.add_argument('--modifiers', dest="modifiers",
                        default="coffea4bees/plots/metadata/plotModifiers.yml",
                        help='Metadata file.')

    parser.add_argument('--only', dest="list_of_hists",
                        default=[], nargs='+',
                        help='If given only plot these hists')

    parser.add_argument('--max-plots', dest="max_plots",
                        type=int, default=None,
                        help='Maximum number of variables to plot (prioritizes key physics variables; ignored if --only is set).')

    parser.add_argument('-s', '--skip', dest="skip_hists",
                        default=[], nargs='+',
                        help='Name of hists to skip')


    parser.add_argument('-f', '--format', dest="fmt", default="pdf,png",
                        help='Output format(s), comma-separated (e.g. pdf, png, or pdf,png)')
    parser.add_argument('--doTest', action="store_true", help='Metadata file.')
    parser.add_argument('--debug', action="store_true", help='')
    parser.add_argument('--signal', action="store_true", help='')
    parser.add_argument('--year',   help='')
    parser.add_argument('--combine_input_files', action="store_true", help='')
    parser.add_argument('--category', default=None,
                        help='Optional hist category selector (e.g. nominal, lowpt). '
                             'Default None lets the caller plot all categories.')

    return parser


def parse_args():

    parser = init_arg_parser()

    args = parser.parse_args()
    return args


#def init_config(args):
#    cfg.plotConfig = load_config_bbWW(args.metadata)
#    cfg.outputFolder = args.outputFolder
#    cfg.combine_input_files = args.combine_input_files
#    cfg.plotModifiers = yaml.safe_load(open(args.modifiers, 'r'))
#
#    if cfg.outputFolder:
#        if not os.path.exists(cfg.outputFolder):
#            os.makedirs(cfg.outputFolder)
#
#    cfg.hists = load_hists(args.inputFile)
#    cfg.fileLabels = args.fileLabels
#    cfg.axisLabels, cfg.cutList = read_axes_and_cuts(cfg.hists, cfg.plotConfig)
#
#    return cfg


# ---------------------------------------------------------------------------
# Single normalization map: strip underscores + lowercase every input key,
# look up here to get the canonical RenderOptions field name.
#
# Auto-populated from RenderOptions fields so camelCase / snake_case /
# mixed-case variants (addFlow, do_ratio, yScale, …) are covered for free.
# Explicit entries handle abbreviations and genuinely different root words
# where stripping alone isn't enough (ratio→doRatio, normalize→norm, …).
# Keys are already stripped+lowercased; values are canonical field names.
# ---------------------------------------------------------------------------
_RENDER_FIELDS: frozenset = frozenset(f.name for f in _dataclass_fields(RenderOptions))
_NORMALIZE_MAP: dict = {
    name.lower().replace('_', ''): name
    for name in _RENDER_FIELDS
}
_NORMALIZE_MAP.update({
    # norm
    'normalize':       'norm',
    'normalise':       'norm',
    'normalized':      'norm',
    'normalised':      'norm',
    # add_flow
    'flow':            'add_flow',
    # uniform_bins
    'uniform':         'uniform_bins',
    # outputFolder
    'outdir':          'outputFolder',
    'outputdir':       'outputFolder',
    # doRatio  ('ratio' ≠ 'doratio' after stripping)
    'ratio':           'doRatio',
    # rlim
    'ratiolim':        'rlim',
    'ratiolimits':     'rlim',
    # rlabel
    'ratiolabel':      'rlabel',
    # legend  ('dolegend' ≠ 'legend' after stripping)
    'dolegend':        'legend',
    # legend_loc
    'legendlocation':  'legend_loc',
    # write_yaml  ('save' ≠ 'write' after stripping)
    'saveyaml':        'write_yaml',
    # fmt  ('format'/'output' ≠ 'fmt' after stripping)
    'format':          'fmt',
    'outputformat':    'fmt',
    # blind
    'blinding':        'blind',
})


def _normalize_kwargs(kwargs: dict) -> dict:
    """Fold kwarg aliases into canonical RenderOptions names (in-place).

    Strips underscores and lowercases each key, then looks it up in
    _NORMALIZE_MAP.  Covers camelCase, snake_case, mixed-case, and explicit
    abbreviations (ratio→doRatio, normalize→norm, …) in a single pass.
    """
    for key in list(kwargs):
        canonical = _NORMALIZE_MAP.get(key.lower().replace('_', ''))
        if canonical is not None and key != canonical:
            kwargs.setdefault(canonical, kwargs.pop(key))
    return kwargs


def _is_axis_opts_list(axis_opts):
    return any(isinstance(v, list) for v in axis_opts.values())


def makePlot(cfg, var='selJets.pt',
             cut=None, axis_opts={"region":"SR"}, **kwargs):
    r"""
    Takes Options:

       debug    : False,
       var      : 'selJets.pt',
       cut      : None,
       axis_opts : dict ({"region":"SR"})

       plotting opts
        'doRatio'  : bool (True, unless a single process is given, then False)
        'rebin'    : int (1),
    """

    _normalize_kwargs(kwargs)
    process = kwargs.get("process", None)
    year    = kwargs.get("year", "RunII")
    debug   = kwargs.get("debug", False)
    if debug: print(f"In makePlot kwargs={kwargs}")

    if "doRatio" not in kwargs and process is not None:
        n_process = len(process) if isinstance(process, list) else 1
        if n_process == 1:
            kwargs["doRatio"] = False

    if (isinstance(cut, list) and process is not None) or _is_axis_opts_list(axis_opts) or (len(cfg.hists) > 1 and not cfg.combine_input_files) or (isinstance(var, list)) or (isinstance(process, list)) or (isinstance(year, list)):
        try:
            if debug: print(f"makePlot: getting plot data from list")
            plot_data =  plot_helpers_make_plot_dict.get_plot_dict_from_list(cfg=cfg, var=var, cut=cut, axis_opts=axis_opts, **kwargs)
            if debug: print(f"makePlot got plot data")
            return plot_helpers_make_plot.make_plot_from_dict(plot_data)
        except ValueError as e:
            raise ValueError(e)

    elif not cut:
        plot_data = plot_helpers_make_plot_dict.get_plot_dict_from_config(cfg=cfg, var=var, cut=None, axis_opts=axis_opts, **kwargs)
        return plot_helpers_make_plot.make_plot_from_dict(plot_data)

    if debug: print(f"makePlot: getting plot data from config")
    plot_data = plot_helpers_make_plot_dict.get_plot_dict_from_config(cfg=cfg, var=var, cut=cut, axis_opts=axis_opts,  **kwargs)
    return plot_helpers_make_plot.make_plot_from_dict(plot_data)



def make2DPlot(cfg, process, var='selJets.pt',
               cut=None, axis_opts={"region":"SR"}, **kwargs):
    r"""
    Takes Options:

       process  : str or list of str. With a list of 2+ processes:
                    doRatio=True (default)  -> one map of the ratio
                                               second/first process
                    doRatio=False           -> processes are summed into one map
       debug    : False,
       var      : 'selJets.pt',
       year     : "2017",
       cut      : None,
       axis_opts : dict ({"region":"SR"})

       plotting opts
        'rebin'    : int (1),
    """

    _normalize_kwargs(kwargs)
    year    = kwargs.get("year", "RunII")
    debug   = kwargs.get("debug", False)
    if debug: print(f"In make2DPlot kwargs={kwargs}")

    # Note: a list of processes is intentionally excluded here. For a 2D plot,
    # get_plot_dict_from_config ratios them (doRatio=True, the default) or sums
    # them into one combined map (doRatio=False), rather than overlaying them.
    if (isinstance(cut, list)) or _is_axis_opts_list(axis_opts) or (len(cfg.hists) > 1 and not cfg.combine_input_files) or (isinstance(var, list)) or (isinstance(year, list)):
        try:
            plot_data =  plot_helpers_make_plot_dict.get_plot_dict_from_list(cfg=cfg, var=var, cut=cut, axis_opts=axis_opts, process=process, do2d=True, **kwargs)
            return plot_helpers_make_plot.make_plot_from_dict(plot_data, do2d=True)
        except ValueError as e:
            raise ValueError(e)

    plot_data = plot_helpers_make_plot_dict.get_plot_dict_from_config(cfg=cfg, var=var, cut=cut, axis_opts=axis_opts, process=process, do2d=True, **kwargs)

    #
    # Make the plot
    #
    return plot_helpers_make_plot.make_plot_from_dict(plot_data, do2d=True)


def load_hists(input_hists):
    hists = []
    for _inFile in input_hists:
        hists.append(load(_inFile))

    return hists


def read_axes_and_cuts(hists, plotConfig, hist_keys=['hists']):

    axisLabelsDict = {}
    cutListDict = {}

    for hk in hist_keys:

        axisLabelsDict[hk] = {}
        cutListDict[hk] = []

        axisLabelsDict[hk]["var"] = hists[0][hk].keys()
        var1 = list(hists[0][hk].keys())[0]

        for a in hists[0][hk][var1].axes:
            axisName = a.name

            if axisName == var1:
                continue

            if isinstance(a, hist.axis.Boolean):
                cutListDict[hk].append(axisName)
                continue

            if a.extent > 20:
                continue   # HACK to skip the variable bins FIX

            axisLabelsDict[hk][axisName] = []

            for iBin in range(a.extent):

                value = a.value(iBin)

                axisLabelsDict[hk][axisName].append(value)

    return axisLabelsDict, cutListDict


def print_cfg(cfg):


    for hk in cfg.axisLabelsDict.keys():

        print(f"Hist key... {hk}")

        print("\tCuts...")
        for c in cfg.cutListDict[hk]:
            print(f"\t\t{c}")


        for axis, values in cfg.axisLabelsDict[hk].items():
            if axis in ["var","process"]:
                continue
            print(f"\t{axis}:")
            for v in values:
                print(f"\t\t{v}")

        print("Processes...")
        for key, values in cfg.plotConfig.items():
            if key in ["hists", "stack"]:
                for _key, _ in values.items():
                    print(f"\t\t{_key}")
