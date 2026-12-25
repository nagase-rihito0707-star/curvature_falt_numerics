"""Render the five manuscript figures and their CSV data from computed curves."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np


LAMBDAS = (0.0, 0.25)
COLORS = ("#DE4E5B", "#3363B7", "#4294A3")
SCALE = 2.0
MIN_YMAX = 1.3059868093911275
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7*SCALE, "axes.labelsize": 7*SCALE,
    "xtick.labelsize": 6*SCALE, "ytick.labelsize": 6*SCALE,
    "legend.fontsize": 5.5*SCALE, "axes.linewidth": .7*SCALE,
}
MOVING_STYLE = {
    **STYLE, "mathtext.fontset": "custom", "mathtext.rm": "STIXGeneral",
    "mathtext.it": "STIXGeneral:style=italic",
    "mathtext.bf": "STIXGeneral:style=italic:weight=bold",
    "mathtext.fallback": "stix",
}


def _save(figure, output_dir, stem, padding=.02):
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        figure.savefig(output_dir/f"{stem}.{suffix}", dpi=220,
                       bbox_inches="tight", pad_inches=padding, metadata=metadata)
    plt.close(figure)


def _ticks(axis, scale=SCALE):
    axis.minorticks_on()
    axis.tick_params(which="major", direction="in", top=True, right=True,
                     length=3*scale, width=.7*scale, pad=3)
    axis.tick_params(which="minor", direction="in", top=True, right=True,
                     length=1.5*scale, width=.6*scale)


def _times(pair):
    times = pair[0]["t"]
    if any(not np.array_equal(result["t"], times) for result in pair):
        raise ValueError("Both panels must use the same times.")
    return times


def _epr_pair(pair, output_dir, stem, ymax, *, static=False, vertical=False):
    times = _times(pair)
    shape, size = ((2, 1), (3.85, 5.6)) if vertical else ((1, 2), (7.7, 2.8))
    figure, axes = plt.subplots(*shape, figsize=size)
    keys = ("E", "upper") if static else ("E", "upper", "corollary")
    labels = ("MN excess", "Thm. 1" if static else "Thm. 2", "Cor. 1")
    columns, names = [times], ["t"]
    for axis, result, lam in zip(axes, pair, LAMBDAS):
        axis.plot(times, result["HK"], color="#888888", linestyle="-",
                  linewidth=1.1*SCALE, label="MN housekeeping", zorder=0)
        for index, (key, label) in enumerate(zip(keys, labels)):
            axis.plot(times, result[key], color=COLORS[index],
                      linestyle=("-", ":", "-.")[index],
                      linewidth=(1.4, 1.05, .75)[index]*SCALE,
                      label=label, zorder=2+index)
        # Preserve the data-column order and headers used by each figure.
        export_keys = ("HK", "total") + keys if vertical else keys + ("HK", "total")
        for key in export_keys:
            columns.append(result[key])
            name = "hk" if vertical and key == "HK" else key
            names.append(f"lambda={lam:g}:{name}")
        axis.set(xlim=(0, times[-1]), ylim=(0 if vertical else -.015*ymax, ymax),
                 xlabel=r"$t$", ylabel=r"$\mathrm{EPR},\ \mathrm{bounds}$")
        axis.set_title(rf"$\lambda={lam:g}$", fontsize=7*SCALE, pad=3)
        _ticks(axis)
        handles, legend_labels = axis.get_legend_handles_labels()
        axis.legend(handles[1:]+handles[:1], legend_labels[1:]+legend_labels[:1],
                    frameon=False, loc="best" if vertical else "upper right",
                    handlelength=2.4, handletextpad=.4, borderaxespad=.2, labelspacing=.2)
    figure.tight_layout(pad=.3, **({"h_pad": .65} if vertical else {"w_pad": 1}))
    _save(figure, output_dir, stem)
    np.savetxt(output_dir/f"{stem}.csv", np.column_stack(columns), delimiter=",",
               header=",".join(names), comments="")


def _paths(pair, output_dir):
    """Plot means and the supplied trap centre; colour encodes elapsed time."""
    times = _times(pair)
    center = np.asarray(pair[0]["center"])
    if center.shape != (len(times), 2):
        raise ValueError("The trap center must have shape (len(times), 2).")
    stem = "02_2_MN_rotating_trap_trajectories"
    style_scale, scale = 1.5, 1.5*SCALE
    with mpl.rc_context({key: mpl.rcParams[key]*style_scale for key in (
            "font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
            "legend.fontsize", "axes.linewidth")}):
        cmap = LinearSegmentedColormap.from_list("time_red_blue", COLORS[:2])
        norm = Normalize(times[0], times[-1])
        figure, axes = plt.subplots(1, 2, figsize=(7.7, 4.0))
        extent = np.abs(np.concatenate([center] + [r["mean"] for r in pair])).max()+.12
        arc_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
        spacing = max(2*extent/65, 1e-8)*style_scale**2
        selected = np.r_[True, np.diff(np.floor(arc_length/spacing)) > 0]
        for axis, result, lam in zip(axes, pair, LAMBDAS):
            path = result["mean"]
            segments = np.stack((path[:-1], path[1:]), axis=1)
            collection = LineCollection(segments, cmap=cmap, norm=norm,
                                        linewidth=1.4*scale, capstyle="round", zorder=2)
            collection.set_array(.5*(times[:-1]+times[1:]))
            axis.add_collection(collection)
            # Sample the centre only for drawing dots; export every time point.
            axis.scatter(center[selected, 0], center[selected, 1], c=times[selected],
                         cmap=cmap, norm=norm, s=(1.25*scale)**2, linewidths=0, zorder=3)
            for xy in (center, path):
                axis.scatter(xy[[0, -1], 0], xy[[0, -1], 1], c=COLORS[:2],
                             s=(2.3*scale)**2, edgecolor="white",
                             linewidth=.35*style_scale, zorder=4)
            axis.set(xlim=(-extent, extent), ylim=(-extent, extent),
                     xlabel=r"$x$", ylabel=r"$y$")
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(rf"$\lambda={lam:g}$", fontsize=7*scale, pad=5)
            _ticks(axis, scale)
        handles = [Line2D([], [], color=".2", linestyle=":", lw=1.5*scale,
                          label=r"Trap center $\mathbf{c}_t$"),
                   Line2D([], [], color=".2", linestyle="-", lw=1.4*scale,
                          label=r"Mean position $\langle\mathbf{x}\rangle_t$")]
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .23),
                      ncol=2, frameon=False, handlelength=2.5, columnspacing=1.8)
        colorbar_ax = figure.add_axes([.32, .068, .36, .022])
        colorbar = figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                                  cax=colorbar_ax, orientation="horizontal")
        colorbar.set_ticks(np.linspace(times[0], times[-1], 5))
        colorbar.set_label(r"Time $t$", labelpad=2)
        colorbar.ax.tick_params(length=2*style_scale, width=.8*style_scale, pad=2)
        figure.subplots_adjust(left=.08, right=.98, top=.92, bottom=.37, wspace=.35)
        for axis, shift in zip(axes, (.045, -.045)):
            axis.set_position(axis.get_position().translated(shift, 0))
        _save(figure, output_dir, stem, padding=.04)
    np.savetxt(output_dir/f"{stem}.csv",
               np.column_stack((times, center, pair[0]["mean"], pair[1]["mean"])),
               delimiter=",", comments="",
               header="t,center_x,center_y,mean_x_lambda=0,mean_y_lambda=0,"
                      "mean_x_lambda=0.25,mean_y_lambda=0.25")


def render_all(results: dict[str, dict[float, dict[str, np.ndarray]]],
               output_dir: Path = Path("results")) -> None:
    """Write PDF, PNG and CSV files for all examples without recomputing curves.

    Cases are ``static``, ``rotating``, ``rotating_driven`` and ``moving``, each keyed by 0.0 and 0.25.
    Every result supplies t, E, HK, total, upper and corollary; moving results
    also supply mean and center as arrays of shape (number of times, 2).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = {case: [results[case][lam] for lam in LAMBDAS]
             for case in ("static", "rotating", "rotating_driven", "moving")}
    keys = ("E", "HK", "upper", "corollary")
    peak = max(float(result[key].max()) for case in ("static", "rotating", "rotating_driven")
               for result in pairs[case] for key in keys)
    ymax = max(MIN_YMAX, 1.16*peak)
    with mpl.rc_context(STYLE):
        _epr_pair(pairs["static"], output_dir, "01_MN_static", ymax, static=True)
        _epr_pair(pairs["rotating"], output_dir, "02_MN_driven", ymax, static=True)
        _epr_pair(pairs["rotating_driven"], output_dir, "02_MN_time_dependent", ymax)
    peak = max(float(result[key].max()) for result in pairs["moving"] for key in keys)
    with mpl.rc_context(MOVING_STYLE):
        _epr_pair(pairs["moving"], output_dir, "02_2_MN_rotating_trap",
                  max(MIN_YMAX, 1.16*peak), vertical=True)
        _paths(pairs["moving"], output_dir)
