# Vendored from the CMS BTV examples library (cms-analysis-corrections, BTV/examples/lib),
# copied on 2026-12-10. Keep in sync with upstream: do not change the logic here.
# Only change with respect to upstream: the import path of btag_sf.
import os
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from src.physics.objects.btv_tools.btag_sf import _ABSETA_EDGES, _PT_EDGES

# ---------------------------------------------------------------------------
# CMS-recommended color palettes
# https://cms-analysis.docs.cern.ch/guidelines/plotting/colors/#categorical-data-eg-1d-stackplots
# ---------------------------------------------------------------------------
CMAP_6 = hep.styles.cms.cmap_petroff
CMAP_10 = [
    "#3f90da",
    "#ffa90e",
    "#bd1f01",
    "#94a4a2",
    "#832db6",
    "#a96b59",
    "#e76300",
    "#b9ac70",
    "#717581",
    "#92dadd",
]
COLOR_ALIASES = {
    "CMS_blue":       CMAP_10[0],
    "CMS_orange":     CMAP_10[1],
    "CMS_red":        CMAP_10[2],
    "CMS_gray":       CMAP_10[3],
    "CMS_purple":     CMAP_10[4],
    "CMS_brown":      CMAP_10[5],
    "CMS_dark_orange": CMAP_10[6],
    "CMS_beige":      CMAP_10[7],
    "CMS_dark_gray":  CMAP_10[8],
    "CMS_light_blue": CMAP_10[9],
}

_FLAVOR_LABELS = {0: "light-jets", 4: "c-jets", 5: "b-jets"}

# WP color order matches produce_btag_eff_plots.py: orange, blue, red, purple, light-blue
_WP_COLORS = [
    COLOR_ALIASES["CMS_orange"],
    COLOR_ALIASES["CMS_blue"],
    COLOR_ALIASES["CMS_red"],
    COLOR_ALIASES["CMS_purple"],
    COLOR_ALIASES["CMS_light_blue"],
]

# Legend/text placement per flavor:
#   light / c  — efficiency is low  → legend upper-left, info text upper-right
#   b          — efficiency is high → legend lower-left, info text lower-right
_LEGEND_CFG = {
    0: ("upper left", 0.97, 0.97, "top",    "right"),
    4: ("upper left", 0.97, 0.97, "top",    "right"),
    5: ("lower left", 0.97, 0.03, "bottom", "right"),
}


def plot_btagging_efficiency(efficiency_map, working_points, btag_algo, sample, outdir):
    """
    Plot b-tagging efficiency vs jet pT for every (flavor, eta bin) combination.

    For each (flavor, eta bin) pair a single figure is produced with one curve
    per working point, mirroring the style of plotBtagEffiControl from
    produce_btag_eff_plots.py.  Plots are saved directly into *outdir*
    (which is created if it does not exist).

    Parameters
    ----------
    efficiency_map : correctionlib.Correction
        Compiled efficiency correction with call signature
        ``efficiency_map.evaluate(wp, flav, abseta, pt)``.
    working_points : list[str]
        WP names ordered loosest to tightest, e.g. ``["L", "M", "T"]``.
    btag_algo : str
        NanoAOD discriminator branch name used for axis/file labelling.
    sample : str
        Sample description used for the info text on each plot.
    outdir : str
        Directory into which PNG files are written.
        File names follow the pattern::

            btaggingEfficiency_<algo>_<flavor>_eta_<lo>_<hi>.png
    """
    os.makedirs(outdir, exist_ok=True)

    pt_edges = np.array(_PT_EDGES)
    abseta_edges = np.array(_ABSETA_EDGES)
    pt_centers = 0.5 * (pt_edges[:-1] + pt_edges[1:])
    pt_xerr = 0.5 * (pt_edges[1:] - pt_edges[:-1])

    for flav, flav_label in _FLAVOR_LABELS.items():
        leg_loc, tx, ty, tva, tha = _LEGEND_CFG[flav]
        for ieta in range(len(abseta_edges) - 1):
            eta_lo = abseta_edges[ieta]
            eta_hi = abseta_edges[ieta + 1]
            abseta_center = 0.5 * (eta_lo + eta_hi)

            fig, ax = plt.subplots(figsize=(8, 6))

            for iwp, wp in enumerate(working_points):
                color = _WP_COLORS[iwp % len(_WP_COLORS)]
                eff_vals = np.array([
                    efficiency_map.evaluate(wp, int(flav), float(abseta_center), float(pt))
                    for pt in pt_centers
                ])
                ax.errorbar(
                    pt_centers,
                    eff_vals,
                    xerr=pt_xerr,
                    label=f"WP {wp}",
                    marker="o",
                    markersize=6,
                    color=color,
                    linestyle="none",
                    capsize=3,
                )

            ax.set_xlim(pt_edges[0], pt_edges[-1])
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel(r"$p_T^{\mathrm{jet}}$ [GeV]", fontsize=13)
            ax.set_ylabel("Efficiency", fontsize=13)
            ax.set_title(
                r"$|\eta^{\mathrm{jet}}|$"
                + f" $\\in [{eta_lo:.3f},\\,{eta_hi:.3f}]$",
                fontsize=12,
            )
            ax.legend(loc=leg_loc, fontsize=12)
            ax.text(
                tx, ty,
                f"{sample}\n{flav_label}\n{btag_algo}",
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment=tva,
                horizontalalignment=tha,
            )

            fig.tight_layout()
            safe_flav = flav_label.replace("-", "_")
            fname = os.path.join(
                outdir,
                f"btaggingEfficiency_{btag_algo}_{safe_flav}"
                f"_eta_{eta_lo:.3f}_{eta_hi:.3f}.png",
            )
            fig.savefig(fname, dpi=150)
            plt.close(fig)
            print(f"Efficiency plot saved to: {fname}")
