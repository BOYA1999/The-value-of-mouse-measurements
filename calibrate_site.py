"""Target-site calibration with a limited number of historical paired assay labels."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BUDGETS = (5,10,25,50)
REPEATS = 100
SEED = 20261129
MODELS = ["gnn_mouse_direct","rf_mouse"]


def load_matrix(file, inp, split):
    raw = pd.read_csv(file)
    if {"model","prediction"}.issubset(raw.columns):
        wide = raw.pivot_table(index="row_id",columns="model",values="prediction",aggfunc="mean")
    else:
        wide = raw.set_index("row_id")
    g = inp.query("split == @split and human_relation == 'eq' and mouse_relation == 'eq'")
    joined = g.set_index("row_id")[["human_log","mouse_log","scaffold"]].join(wide[MODELS],how="left")
    if joined.isna().any().any(): raise ValueError(f"Incomplete model coverage: {file}")
    return joined


def evaluate(source, target):
    name = source + "_to_" + target
    path = ROOT/"models"/name
    dest = pd.read_csv(ROOT/("asap_input.csv" if target=="asap" else "analysis_input.csv"))
    support = load_matrix(path/"support_predictions.csv",dest,"train")
    test = load_matrix(path/"predictions.csv",dest,"test")
    yt = test.human_log.to_numpy()
    groups = list(support.groupby("scaffold",sort=True).indices.values())
    ids = []
    records = []
    selections = []
    rng = np.random.default_rng(SEED)
    for seed in range(REPEATS):
        order = [rng.choice(groups[g]) for g in rng.permutation(len(groups))[:max(BUDGETS)]]
        ids.append(order)
        for rank,ix in enumerate(order,1):
            selections.append(dict(transfer=name,draw=seed,rank=rank,support_row_id=support.index[ix]))
    ts = test.groupby("scaffold",sort=True).indices
    scgroups = list(ts.values())
    rng_boot = np.random.default_rng(SEED)
    group_weights = rng_boot.multinomial(len(scgroups),np.full(len(scgroups),1/len(scgroups)),size=5000)
    denom = group_weights @ np.asarray([len(ix) for ix in scgroups])
    def summary(values):
        rowmean = values.mean(axis=0)
        sums = np.asarray([rowmean[ix].sum() for ix in scgroups])
        lo,hi = np.quantile((group_weights@sums)/denom,[.025,.975])
        s025,s975=np.quantile(values.mean(axis=1),[.025,.975])
        return dict(estimate=rowmean.mean(),ci_low=lo,ci_high=hi,support_p025=s025,support_p975=s975)
    for b in BUDGETS:
        pred={k:[] for k in MODELS+["local_mouse_linear"]}
        for order in ids:
            s=support.iloc[order[:b]]
            for k in MODELS:
                shift=np.median(s.human_log-s[k])
                pred[k].append(test[k].to_numpy()+shift)
            coef=np.polyfit(s.mouse_log,s.human_log,1)
            pred["local_mouse_linear"].append(np.polyval(coef,test.mouse_log))
        err={k:np.abs(np.asarray(v)-yt) for k,v in pred.items()}
        for k,v in err.items():
            records.append(dict(transfer=name,n=len(test),budget=b,method=k,metric="mae",**summary(v)))
            if k in MODELS:
                frozen=np.abs(test[k].to_numpy()-yt)
                records.append(dict(transfer=name,n=len(test),budget=b,method=k,metric="delta_mae_vs_frozen",**summary(v-frozen)))
                records.append(dict(transfer=name,n=len(test),budget=b,method=k,metric="delta_mae_vs_local_linear",**summary(v-err["local_mouse_linear"])))
    return pd.DataFrame(records),pd.DataFrame(selections)

if __name__=="__main__":
    a,b = zip(*(evaluate(s,t) for s,t in [("expansion","asap"),("asap","expansion")]))
    pd.concat(a,ignore_index=True).to_csv(ROOT/"recalibration.csv",index=False)
    pd.concat(b,ignore_index=True).to_csv(ROOT/"calibration_support_ids.csv",index=False)

