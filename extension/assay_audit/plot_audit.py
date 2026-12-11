"""Figure 4: evidence attainable per quantitative human microsomal readout."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "figures"))
from publication_artwork import PRINT_WIDTH, export, panel_label, print_style

NAMES = {"expansion":"ExpansionRx","asap":"ASAP/Bienta"}
DARK, GRAY, ROSE = "#006c75", "#657183", "#a84342"


def main():
    width = pd.read_csv(HERE/"width_curve.csv")
    replay = pd.read_csv(HERE/"replay_curve.csv")
    summary = pd.read_csv(HERE/"replay_summary.csv").set_index(["dataset","architecture"])
    print_style()
    fig,axes = plt.subplots(3, 2, figsize=(PRINT_WIDTH, 6.1))
    for col,(dataset,name) in enumerate(NAMES.items()):
        w = width.query("dataset == @dataset and architecture == 'GNN'")
        r = replay.query("dataset == @dataset and architecture == 'GNN'")
        ax = axes[0,col]
        ax.plot(w.k,w.optimal_width,color=DARK,lw=2,label="Largest disagreement")
        ax.plot(w.k,w.uniform_mean_width,color=GRAY,lw=1.6,ls="--",label="Uniform mean")
        y_max = .11 if dataset == "expansion" else .055
        for t in (.05,.02):
            if t<y_max:
                ax.axhline(t,color="#b8bfc4",lw=.8,ls=":")
                hit = w[w.optimal_width<=t]
                if len(hit): ax.scatter(hit.k.iloc[0],hit.optimal_width.iloc[0],s=19,color=DARK,zorder=4)
        ax.set(xlabel="Human results acquired", ylabel="Interval width (log$_{10}$)", ylim=(0,y_max))
        ax.set_title(name, loc="center")
        ax = axes[1,col]
        ax.plot(r.k,r.rank_high,color=DARK,lw=2,label="Largest disagreement")
        ax.plot(r.k,r.uniform_mean_high,color=GRAY,lw=1.6,ls="--",label="Mean over uniform orders")
        ax.axhline(0,color=ROSE,lw=.9,ls=":")
        s = summary.loc[dataset,"GNN"]
        k = int(s.first_k)
        ax.scatter(k,r.loc[r.k.eq(k),"rank_high"],s=21,color=DARK,zorder=5)
        ax.annotate(str(k),(k,0),xytext=(3,6),textcoords="offset points",color=DARK)
        ax.set(xlabel="Paired human results revealed", ylabel="Upper bound on ΔMAE (log$_{10}$)")
        ax = axes[2,col]
        for j,model in enumerate(("GNN","RF")):
            s=summary.loc[dataset,model]
            den=s.n_paired
            ax.plot([s.random_q25/den,s.random_q75/den],[j+.1,j+.1],lw=3,color=GRAY,solid_capstyle="round")
            ax.scatter(s.random_median/den,j+.1,color=GRAY,s=23,marker="s",
                       label="Uniform median (IQR)" if j==0 else None)
            ax.scatter(s.first_k/den,j-.1,s=33,color=DARK,marker="o",
                       label="Largest disagreement" if j==0 else None)
        ax.set(xlim=(0,1),ylim=(1.48,-.5),yticks=[0,1],yticklabels=["Graph","Forest"],
               xlabel="Fraction of paired labels revealed")
        for row in range(3):
            p=axes[row,col]
            panel_label(p, chr(ord("A")+row*2+col))
            p.tick_params(length=3,color=GRAY)
            p.spines["left"].set_color("#a9b1b7")
            p.spines["bottom"].set_color("#a9b1b7")
            if row<2: p.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    keys = [Line2D([], [], color=DARK, lw=1.8, marker="o", ms=4, label="Largest disagreement"),
            Line2D([], [], color=GRAY, lw=1.4, ls="--", label="Uniform mean"),
            Line2D([], [], color=GRAY, lw=1.8, marker="s", ms=4, label="Uniform median and IQR")]
    fig.legend(handles=keys, loc="lower center", ncol=3, columnspacing=1.1,
               handlelength=1.4, handletextpad=.4, bbox_to_anchor=(.52,.005))
    fig.subplots_adjust(left=.135, right=.97, bottom=.12, top=.947, wspace=.46, hspace=.66)
    export(fig, HERE / "assay_audit", "Figure4")


if __name__=="__main__":
    main()

