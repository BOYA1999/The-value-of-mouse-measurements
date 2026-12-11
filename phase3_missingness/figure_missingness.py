"""Plot paired-error bias and reversal frequency under selective HLM missingness."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize


HERE = Path(__file__).resolve().parent
CAMPAIGNS = [("expansion", "ExpansionRx"), ("asap", "ASAP/Bienta")]
SCENARIOS = [
    ("MCAR", "none", "random", "Random"),
    ("MAR", "mouse_log", "high", "High mouse clearance"),
    ("MAR", "mouse_log", "low", "Low mouse clearance"),
    ("MAR", "max_train_tanimoto", "high", "High structural similarity"),
    ("MAR", "max_train_tanimoto", "low", "Low structural similarity"),
    ("MNAR", "human_log", "high", "High human clearance"),
    ("MNAR", "human_log", "low", "Low human clearance"),
]
FRACTIONS = [0.10, 0.20, 0.40, 0.60, 0.80]
INK = "#20383f"
MUTED = "#41585d"


def scenario_matrix(data, field):
    rows = []
    for mechanism, driver, direction, _ in SCENARIOS:
        row = data[
            data.mechanism.eq(mechanism) & data.driver.eq(driver) &
            data.direction.eq(direction)
        ].set_index("missing_rate", verify_integrity=True)
        assert set(row.index) == set(FRACTIONS)
        rows.append(row.loc[FRACTIONS, field].to_numpy(dtype=float))
    return np.array(rows)


def signed(value):
    return ("0.000" if abs(value) < 0.0005 else f"{value:+.3f}").replace("-", "−")


def percent(value):
    if value == 0:
        return "0"
    if value < 0.1:
        return "<0.1"
    return f"{value:.1f}".removesuffix(".0")


def draw_cells(ax, values, cmap, norm, formatter, y_labels):
    ax.imshow(values, cmap=cmap, norm=norm, interpolation="none", aspect="auto")
    for row, col in np.ndindex(values.shape):
        r, g, b, _ = cmap(norm(values[row, col]))
        luminance = 0.2126*r + 0.7152*g + 0.0722*b
        ax.text(col, row, formatter(values[row, col]), va="center", ha="center",
                fontsize=8.3, color="white" if luminance < 0.48 else "#132a30")
    ax.set_yticks(range(len(SCENARIOS)), labels=[v[-1] for v in SCENARIOS] if y_labels else [])
    ax.set_xticks(range(len(FRACTIONS)), labels=[f"{k:.0%}" for k in FRACTIONS])
    ax.set_xticks(np.arange(0.5,len(FRACTIONS)-0.5,1),minor=True)
    ax.set_yticks(np.arange(0.5,len(SCENARIOS)-0.5,1),minor=True)
    ax.grid(which="minor", color="white",linewidth=1)
    # Distinguish random, observable-variable and outcome-dependent hiding.
    for boundary in (0.5,4.5):
        ax.axhline(boundary, color="#6f8689",linewidth=0.85)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both",which="both",length=0,pad=4, labelcolor=INK)


def main():
    all_rows = pd.read_csv(HERE / "contrast_sensitivity.csv")
    primary = all_rows[
        all_rows.model.eq("gnn_mouse_direct") & all_rows.reference.eq("gnn_structure") &
        (all_rows.strength.eq(16) | all_rows.mechanism.eq("MCAR"))
    ]
    assert len(primary) == 2*len(FRACTIONS)*len(SCENARIOS)
    assert primary.n_replicates.eq(5000).all()
    assert np.allclose(primary.bias, primary.mean_observed_delta-primary.full_delta)
    assert np.allclose(primary.reversal_rate,primary.reversal_count/primary.n_replicates)
    biases = {}
    rates = {}
    cohorts = {}
    for key,_ in CAMPAIGNS:
        group = primary[primary.campaign.eq(key)]
        biases[key] = scenario_matrix(group,"bias")
        rates[key] = 100*scenario_matrix(group,"reversal_rate")
        cohorts[key] = (group.n_total.unique().item(), group.full_delta.unique().item())
    max_bias = max(abs(x).max() for x in biases.values())
    bias_limit = max(0.01, np.ceil(max_bias*100)/100)
    bias_norm = Normalize(-bias_limit,bias_limit)
    max_rate = max(x.max() for x in rates.values())
    rate_limit = max(5, 5 * np.ceil(max_rate / 5))
    rate_norm = Normalize(0,rate_limit)
    divergent = LinearSegmentedColormap.from_list("signed", ["#17698a","#fbfbf6","#a74315"])
    sequential = LinearSegmentedColormap.from_list("rate", ["#f1f7f5","#86bead","#196c65","#0e3c3b"])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,
                         "ps.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white"})
    fig = plt.figure(figsize=(9.2,6.55))
    grid = fig.add_gridspec(2,2,left=.228,right=.975,bottom=.215,top=.782,wspace=.13,hspace=.362)
    fig.text(.03,.948,"Selective availability of human microsomal clearance measurements",
             color=INK,fontsize=13.4,weight="bold")
    fig.text(.03,.911,"Frozen GNNs   ·   Paired absolute-error difference = mouse-assisted minus structure-only",
             color=MUTED,fontsize=9.2)
    fig.text(.03,.796,"More often hidden",color=INK,fontsize=8.6,weight="bold")
    fig.text(.03,.474,"More often hidden",color=INK,fontsize=8.6,weight="bold")
    for col,(key,name) in enumerate(CAMPAIGNS):
        n,delta=cohorts[key]
        top=fig.add_subplot(grid[0,col])
        bottom=fig.add_subplot(grid[1,col])
        top.text(0,1.30,f"{name}  (n = {n})",transform=top.transAxes,color=INK,weight="bold",fontsize=11.7)
        top.text(0,1.17,f"Complete-panel difference: {signed(delta)} log₁₀",transform=top.transAxes,color=MUTED,fontsize=8.6)
        top.set_title("Mean bias in the error difference (log₁₀)",loc="left",fontsize=9.25,weight="bold",color=INK,pad=6)
        bottom.set_title("Replicates reversing the complete-panel sign (%)",loc="left",fontsize=8.7,weight="bold",color=INK,pad=6)
        draw_cells(top,biases[key],divergent,bias_norm,signed,col==0)
        draw_cells(bottom,rates[key],sequential,rate_norm,percent,col==0)
        bottom.set_xlabel("Nominal fraction of human results hidden",color=INK,fontsize=8.4,labelpad=5)
    notes = [
        "Bias = observed-panel difference minus complete-panel difference. Negative bias exaggerates the benefit of mouse data.",
        "Structural similarity is the largest Tanimoto similarity to any paired training molecule. Human-clearance scenarios use hidden outcomes.",
        "Each cell uses 5,000 masks. Selective scenarios use a nominal endpoint sampling-weight ratio of 16:1. The random row samples uniformly.",
        f"A reversal requires a strict sign change. Zero denotes no reversals in 5,000 masks. Reversal colors share a 0–{rate_limit:g}% scale.",
    ]
    for index,line in enumerate(notes):
        fig.text(.03,.121-index*.031,line,fontsize=8,color=MUTED)
    fig.savefig(HERE/"missingness_sensitivity_figure.png",dpi=320)
    fig.savefig(HERE/"missingness_sensitivity_figure.pdf",metadata={"Title":"Selective availability of human microsomal clearance measurements"})
    plt.close(fig)


if __name__ == "__main__":
    main()
