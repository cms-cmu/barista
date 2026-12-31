"""Plot histograms given as arrays (bin edges + counts) with the standard plotting code.

For workflow study scripts whose histograms are not coffea `hist` objects (e.g. numpy counts from a
report): builds the same plot dictionary that makePlot writes with write_yaml and renders it with
helpers_make_plot.make_plot_from_dict, so these plots share the style of every other plot (CMS label,
fonts, axis labels) and can be replotted from their YAML with plot_from_yaml.py.

    from src.plotting.plot_arrays import plot_1d_arrays
    plot_1d_arrays([{"name": "boost", "label": "with boost", "values": counts, "edges": edges}],
                   var="matchDist", out_dir="study/", xlabel="Match distance", yscale="log")
"""
import numpy as np

from src.plotting.helpers_make_plot import make_plot_from_dict

_COLORS = ["#1f4e9c", "#e42536", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#7f7f7f"]


def plot_1d_arrays(entries, *, var, out_dir, xlabel, ylabel="Entries", year="Run3", yscale=None, fmt="png",
                   density=False, write_yaml=True, **kwargs):
    """entries: list of dicts with name, label, values (counts per bin), edges (len(values)+1);
    optional variances (default: values), histtype (default step), edgecolor / fillcolor.
    Writes <out_dir>/<year>/<var>[_logy].<fmt> (and the .yaml) through make_plot_from_dict."""
    hists = {}
    for i, e in enumerate(entries):
        values = np.asarray(e["values"], dtype=float)
        variances = np.asarray(e.get("variances", values), dtype=float)
        edges = np.asarray(e["edges"], dtype=float)
        if density and values.sum() > 0:
            norm = values.sum() * np.diff(edges)
            values, variances = values / norm, variances / norm ** 2
        color = e.get("edgecolor", _COLORS[i % len(_COLORS)])
        hists[e["name"]] = {
            "label": e.get("label", e["name"]), "name": e["name"], "process": e["name"],
            "histtype": e.get("histtype", "step"), "edgecolor": color, "fillcolor": e.get("fillcolor", color),
            "values": values.tolist(), "variances": variances.tolist(),
            "centers": (0.5 * (edges[1:] + edges[:-1])).tolist(), "edges": edges.tolist(),
            "x_label": xlabel, "under_flow": 0.0, "over_flow": 0.0,
        }
    opts = {"outputFolder": out_dir, "fmt": fmt, "doRatio": False, "legend": True, "ylabel": ylabel,
            "xlabel": xlabel, "year": year, "write_yaml": write_yaml}
    if yscale:
        opts["yscale"] = yscale
    opts.update(kwargs)
    plot_data = {"hists": hists, "stack": {}, "ratio": {}, "var": var, "file_name": var, "cut": None,
                 "axis_opts": {}, "kwargs": opts}
    return make_plot_from_dict(plot_data)
