"""Plot the paired training-scaffold perturbations in publication formats."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def main():
    frame = pd.read_csv(HERE / "results" / "combined_paired_mae_contrasts.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    names = [("gnn_mouse_direct", "Graph network"), ("foundation_mouse", "MoLFormer ridge"),
             ("rf_mouse", "Random forest")]
    offsets = np.linspace(-.155, .155, 10)
    colors = {"expansion": "#13646A", "asap": "#9A4928"}
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.5, 3.7))
    for ax, linear, title in zip(axes, [False, True], ["A   Compared with structure alone",
                                                        "B   Compared with mouse-only regression"]):
        subset = frame[frame.reference.eq("mouse_linear") == linear]
        ax.set_title(title, loc="left", fontsize=9.6, fontweight="bold", pad=10)
        ax.axvline(0, color="#58636A", lw=.8)
        ax.axhspan(.5, 3.5, color="#E5F0EF", alpha=.44)
        for s, base in [("expansion", 3), ("asap", -.5)]:
            for pos, (model, _) in enumerate(names):
                row = subset[(subset.dataset == s) & (subset.candidate == model)].sort_values("draw")
                y = base - pos
                values = row.delta_mae.to_numpy()
                ax.scatter(values, y + offsets, s=13, alpha=.65, color=colors[s], linewidths=0)
                ax.scatter([np.median(values)], [y], marker="|", s=93, color="#17282E", linewidths=2)
        ax.set_xlabel("Paired difference in MAE (log₁₀ units)", fontsize=8.5)
        ax.grid(axis="x", linewidth=.45, color="#AAB3B8", alpha=.48)
        ax.tick_params(axis="both", length=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks([3, 2, 1, -.5, -1.5, -2.5], [n for _, n in names] * 2)
    axes[0].set_ylim(-3, 3.5)
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=colors[s], label=label)
               for s, label in [("expansion", "ExpansionRx"), ("asap", "ASAP")]]
    handles.append(Line2D([], [], marker="|", ls="", ms=10, markeredgewidth=2, color="#17282E",
                          label="Median across 10 draws"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .01), ncol=3, frameon=False,
               fontsize=8.5)
    fig.subplots_adjust(left=.145, right=.99, top=.88, bottom=.265, wspace=.085)
    for suffix in ["pdf", "png"]:
        fig.savefig(HERE / "results" / f"training_sensitivity.{suffix}", dpi=320, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
