"""Create the external-study figure from the frozen paired-contrast table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDIES = {
    "Aarhus_2023": "Aarhus (CSF1R)",
    "Alper_2023": "Alper (MHV370)",
    "FPR2_cyclopentane": "FPR2 cyclopentane series",
    "Modukuri_2023": "Modukuri (BMPR2)",
    "Pankiewicz_2021": "Pankiewicz (TrkB)",
    "ALL": "Five studies combined",
}
PANELS = [
    ("gnn_structure", "A   Structure-only GNN", "#0a676a"),
    ("mouse_linear", "B   Mouse-only linear model", "#594789"),
]


def figure():
    contrasts = pd.read_csv(HERE / "paired_contrasts.csv")
    eligible = (
        contrasts.scope.eq("paper") & contrasts.category.eq("direct")
        | contrasts.scope.eq("direct") & contrasts.source_id.eq("ALL")
    )
    paired = contrasts[
        eligible
        & contrasts.model_source.eq("asap")
        & contrasts.model.eq("gnn_mouse_direct")
        & contrasts.reference.isin([p[0] for p in PANELS])
    ].set_index(["reference", "source_id"], verify_integrity=True)
    assert len(paired) == 2 * len(STUDIES)
    summary = paired.loc["gnn_structure"].loc[list(STUDIES)]
    assert summary.loc["ALL", "n"] == summary.iloc[:-1].n.sum() == 55
    assert summary.loc["ALL", "n_scaffolds"] == 33

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
        "xtick.labelsize": 8, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(8.4, 4.8))
    grid = fig.add_gridspec(
        1, 3, left=0.045, right=0.974, top=0.765, bottom=0.340,
        width_ratios=(2.12, 2.5, 2.5), wspace=0.15,
    )
    label_axis = fig.add_subplot(grid[0, 0])
    label_axis.set_xlim(0, 1)
    row_y = [5.5, 4.5, 3.5, 2.5, 1.5, 0.05]
    label_axis.set_ylim(-0.45, 6.0)
    label_axis.axis("off")
    label_axis.set_title("Study", loc="left", fontweight="bold", fontsize=9.5, pad=10)
    label_axis.text(1.00, 1.06, "n / k", transform=label_axis.transAxes, ha="right",
                    va="bottom", fontsize=8.5)
    for (source, row), y in zip(summary.iterrows(), row_y):
        weight = "bold" if source == "ALL" else "normal"
        label_axis.text(0, y, STUDIES[source], va="center", fontweight=weight, fontsize=8.3)
        label_axis.text(1.00, y, f"{int(row.n)} / {int(row.n_scaffolds)}",
                        va="center", ha="right", fontsize=8.1, fontweight=weight)
    label_axis.axhline(0.8, color="#cbd1d3", lw=0.8)

    span = paired[["delta_mae_lo", "delta_mae", "delta_mae_hi"]].to_numpy()
    lower, upper = min(np.nanmin(span), 0), max(np.nanmax(span), 0)
    pad = max((upper - lower) * 0.08, 0.035)
    limits = lower - pad, upper + pad
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
    ticks = [x for x in ticks if limits[0] <= x <= limits[1]]

    for i, (reference, title, color) in enumerate(PANELS, start=1):
        ax = fig.add_subplot(grid[0, i])
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5, pad=10)
        ax.set_ylim(label_axis.get_ylim())
        ax.set_xlim(limits)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#87969b")
        ax.tick_params(axis="x", color="#87969b", length=3)
        ax.axvline(0, color="#49575b", lw=0.9, ls=(0, (3, 2)))
        ax.axhline(0.8, color="#cbd1d3", lw=0.8)
        cells = paired.loc[reference].loc[list(STUDIES)]
        assert summary[["n", "n_scaffolds"]].equals(cells[["n", "n_scaffolds"]])
        for (source, row), y in zip(cells.iterrows(), row_y):
            estimate, lo, hi = row.delta_mae, row.delta_mae_lo, row.delta_mae_hi
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(y, lo, hi, color=color, lw=1.25)
                ax.vlines([lo, hi], y-0.105, y+0.105, color=color, lw=1)
            ax.plot(estimate, y, marker="D" if source == "ALL" else "o", markersize=5.5,
                    markeredgecolor=color, markeredgewidth=1.3,
                    markerfacecolor="white" if row.n_scaffolds < 10 else color)

    fig.text(0.045, 0.925, "Mouse-assisted prediction of human microsomal clearance",
             fontweight="bold", fontsize=13.0, color="#172d32")
    fig.text(0.045, 0.865, "Frozen ASAP/Bienta models  ·  Paired comparisons on directly reported clearances",
             fontsize=9.1, color="#3b525a")
    fig.text(0.59, 0.245, "MAE difference, mouse-assisted GNN minus comparator (log₁₀ units)",
             ha="center", fontsize=8.5)
    fig.text(0.045, 0.168, "Negative values favor the mouse-assisted GNN. Whiskers show 95% scaffold-bootstrap intervals",
             fontsize=8.1)
    fig.text(0.045, 0.123, "conditional on these studies and fixed models. Open circles mark studies with fewer than 10 scaffolds.",
             fontsize=8.1)
    fig.text(0.045, 0.078, "n = compounds, k = Murcko scaffolds. Diamonds show the compound-weighted mean across studies.",
             fontsize=8.1)
    fig.savefig(HERE / "external_validation_figure.png", dpi=320)
    fig.savefig(HERE / "external_validation_figure.pdf", metadata={"Title": "Frozen external microsomal clearance validation"})
    plt.close(fig)


if __name__ == "__main__":
    figure()
