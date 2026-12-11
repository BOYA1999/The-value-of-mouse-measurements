"""Reproduce the paired-clearance figures from compound-level and summary outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from publication_artwork import PRINT_WIDTH, export, panel_label, print_style
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "evaluation"
CAMPAIGNS = ("expansion","asap")
LABEL = {"expansion":"ExpansionRx","asap":"ASAP"}
COLOR = {"expansion":"#006e87","asap":"#bd621c"}
INK = "#29383e"
MUTED = "#526368"
ASSISTED = "#087d7f"
STRUCTURE = "#606d76"
MODEL_LABELS = {"gnn_structure":"Structure graph", "gnn_mouse_direct":"Graph + mouse",
                "gnn_mouse_residual":"Residual graph", "rf_structure":"Structure forest",
                "rf_mouse":"Forest + mouse", "mouse_linear":"Mouse linear"}
CONFIGS = [("expansion","expansion"), ("asap","expansion"),
           ("asap","asap"),("expansion","asap")]
print_style()


def table(fit, name):
    return pd.read_csv(DATA/fit/f"{name}.csv")


def direction(source, target):
    return source if source==target else f"{source}_to_{target}"


def init():
    fig, axes = plt.subplots(3, 2, figsize=(PRINT_WIDTH, 6.46))
    fig.subplots_adjust(left=.165, right=.978, bottom=.107, top=.962,
                        wspace=.69, hspace=.71)
    for ax, letter in zip(axes.flat,"ABCDEF"):
        panel_label(ax, letter)
        ax.set_axisbelow(True)
    return fig, axes.flatten()



def ecdf(ax,values,**kw):
    x = np.sort(values)
    ax.step(x,np.arange(1,len(x)+1)/len(x),where="post",**kw)


def dot_interval(ax,x,y,lo,hi,color):
    if np.isfinite([lo,hi]).all():
        ax.hlines(y,lo,hi,color=color,lw=1.55)
    ax.scatter(x,y,s=26,c=color,edgecolors="white",linewidths=.5,zorder=3)


def campaign_legend():
    return [Line2D([],[],marker="o",linestyle="none",color=COLOR[c],label=LABEL[c],markersize=5.5)
            for c in CAMPAIGNS]


def line_key(label,style,color=MUTED):
    return Line2D([],[],color=color,lw=1.7,ls=style,label=label)


def figure_one():
    fig,axes = init()
    for ax,c,unit in zip(axes[:2],CAMPAIGNS,["mL/min/kg","µL/min/mg"]):
        df = table(c,"compound_results")
        co = table(c,"mouse_calibration").iloc[0]
        x = df.mouse_log.to_numpy()
        ax.scatter(x,df.human_log,s=22,alpha=.43,c=COLOR[c],edgecolors="none",rasterized=False)
        endpoints = [x.min(),x.max()]
        ax.plot(endpoints,co.intercept+co.slope*np.array(endpoints),color=INK,lw=1.7)
        ax.text(.035,.965,f"{LABEL[c]}, n = {len(df):,}",transform=ax.transAxes,va="top",fontweight="bold",
                color=INK)
        ax.set_xlabel(f"Mouse CLint (log$_{{10}}$ {unit})")
        ax.set_ylabel(f"Human CLint (log$_{{10}}$ {unit})")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax=axes[2]
    for i,c in enumerate(CAMPAIGNS):
        vals=table(c,"coverage").set_index("split")
        y = np.array([1,0]) + (.13 if i==0 else -.13)
        counts = vals.loc[["train","test"]]
        ax.barh(y,counts.exact_pair_fraction,height=.20,color=COLOR[c],alpha=.93)
        for pos,(_,r) in zip(y,counts.iterrows()):
            ax.text(r.exact_pair_fraction+.018,pos,f"{r.exact_pairs:.0f}/{r.n_rows:.0f}",
                    va="center",fontsize=7.5,color=INK)
    ax.set_yticks([1,0],["Train","Test"])
    ax.set_xlim(0,1.18)
    ax.set_xticks([0,.5,1])
    ax.set_ylim(-.5,1.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlabel("Quantifiable mouse–human pairs")
    for ax,key,xlab,heading in [(axes[3],"mae","Human MAE (log$_{10}$)","Prediction error"),
                                (axes[4],"within_2x","Within twofold (%)","Twofold accuracy")]:
        for i,c in enumerate(CAMPAIGNS):
            frame=table(c,"metrics").query("stratum=='all'").set_index("model")
            for j,model in enumerate(MODEL_LABELS):
                r=frame.loc[model]
                dot_interval(ax,r[key],len(MODEL_LABELS)-1-j+(.12 if i==0 else -.12),
                             r[key+"_lo"],r[key+"_hi"],COLOR[c])
        ax.set_yticks(range(len(MODEL_LABELS)),list(MODEL_LABELS.values())[::-1])
        ax.set_ylim(-.6,len(MODEL_LABELS)-.4)
        ax.grid(axis="x",color="#e5eaeb",lw=.6)
        ax.set_xlabel(xlab)
        if key=="within_2x":
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax=axes[5]
    for c in CAMPAIGNS:
        df=table(c,"compound_results")
        for m,ls in (("gnn_structure","--"),("gnn_mouse_direct","-")):
            ecdf(ax,(df[m]-df.human_log).abs(),color=COLOR[c],ls=ls,lw=1.7)
    ax.axvline(np.log10(2),lw=.8,color="#a6b1b4",ls=":")
    ax.set_xlim(left=0)
    ax.set_ylim(0,1.035)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlabel("Absolute error (log$_{10}$)")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(handles=[line_key("Structure graph","--"),line_key("Graph + mouse","-")],
              loc="lower right",handlelength=1.3,handletextpad=.4)
    fig.legend(handles=campaign_legend(),loc="lower center",ncol=2,bbox_to_anchor=(.52,.005))
    export(fig, HERE/"Figure1", "Figure1")


def strata_panel(ax,key,levels,labels,heading):
    for i,c in enumerate(CAMPAIGNS):
        data=table(c,"contrasts")
        data=data.loc[(data.stratum==key)&(data.contrast=="primary")&(data.metric=="delta_mae")].set_index("level")
        for j,level in enumerate(levels):
            if level in data.index:
                r=data.loc[level]
                dot_interval(ax,-r.estimate,len(levels)-1-j+(.115 if i==0 else -.115),
                             -r.ci_hi,-r.ci_lo,COLOR[c])
    ax.axvline(0,ls=":",lw=1,color="#737f82")
    ax.set_yticks(range(len(levels)),labels[::-1])
    ax.set_ylim(-.5,len(levels)-.5)
    ax.set_xlabel("MAE reduction (log$_{10}$)")
    ax.xaxis.set_major_locator(MaxNLocator(4))


def figure_two():
    fig,axes=init()
    strata_panel(axes[0],"scaffold_seen",["seen","unseen"],["Seen","Unseen"],"Training scaffold")
    strata_panel(axes[1],"similarity_bin",["low_<0.40","mid_0.40_to_<0.60","high_>=0.60"],
                 ["<0.40","0.40–<0.60","≥0.60"],"Nearest training similarity")
    ax=axes[2]
    labels=[]
    short={"expansion":"Exp", "asap":"ASAP"}
    for i,(source,target) in enumerate(CONFIGS):
        frame=table(direction(source,target),"metrics").query("stratum=='all'").set_index("model")
        labels.append(f"{short[source]} → {short[target]}")
        for j,(model,color) in enumerate([("gnn_structure",STRUCTURE),("gnn_mouse_direct",ASSISTED)]):
            r=frame.loc[model]
            dot_interval(ax,r.mae,3-i+(.11 if j==0 else -.11),r.mae_lo,r.mae_hi,color)
    ax.set_yticks(range(4),labels[::-1]); ax.set_ylim(-.53,5.1)
    ax.set_xlabel("Human MAE (log$_{10}$)")
    ax.grid(axis="x",color="#e5eaeb",lw=.6)
    ax.legend(handles=[Line2D([],[],marker="o",ls="none",color=STRUCTURE,label="Structure",ms=5),
                       Line2D([],[],marker="o",ls="none",color=ASSISTED,label="+ mouse",ms=5)],
              loc="upper right",ncol=1,columnspacing=.4,handletextpad=.25,borderpad=0.02,handlelength=.9)
    ax=axes[3]
    for source,target in CONFIGS:
        vals=table(direction(source,target),"compound_results").max_train_tanimoto
        ecdf(ax,vals,color=COLOR[target],ls="-" if target==source else "--",lw=1.9)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlim(0,1); ax.set_ylim(0,1.035); ax.set_xlabel("Maximum Tanimoto similarity")
    ax.set_ylabel("Cumulative fraction")
    confirmation=pd.read_csv(ROOT/"confirmation.csv")
    for ax,metric,heading,ylabel in [
            (axes[4],"improvement_over_random","Error after confirmation","MAE gain vs random (log$_{10}$)"),
            (axes[5],"large_error_recall_minus_random","Recovery of >3-fold errors","Recall gain vs random")]:
        for i,c in enumerate(CAMPAIGNS):
            pts=confirmation.loc[(confirmation.metric==metric)&(confirmation.dataset==c)].sort_values("budget")
            off=-.006 if i==0 else .006
            xs=pts.budget.to_numpy()+off
            ax.plot(xs,pts.value,color=COLOR[c],lw=1.1)
            ax.vlines(xs,pts.ci_low,pts.ci_high,color=COLOR[c],lw=1.35)
            ax.scatter(xs,pts.value,c=COLOR[c],s=28,zorder=3,edgecolor="white",lw=.6)
        ax.axhline(0,color="#737f82",lw=1,ls=":")
        ax.set_xticks([.10,.25,.50],["10%","25%","50%"])
        ax.set_xlim(.055,.545)
        ax.set_xlabel("Human confirmation budget")
        ax.set_ylabel(ylabel)
        if metric=="large_error_recall_minus_random":
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.legend(handles=campaign_legend()+[line_key("Native training set","-"),line_key("Other training set","--")],
               loc="lower center",ncol=4,bbox_to_anchor=(.52,.005),columnspacing=1.1,
               handlelength=1.4,handletextpad=.45)
    export(fig, HERE/"Figure2", "Figure2")


if __name__=="__main__":
    figure_one()
    figure_two()
