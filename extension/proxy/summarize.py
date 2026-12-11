"""Evaluate arithmetic seed ensembles using paired test-scaffold bootstrap samples."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from evaluation.evaluate import bootstrap_weights, uncertainty, FACTOR_TWO

SEEDS = [17, 41, 79]
HUMAN = ["rf_structure", "rf_human_stacked", "rf_mouse", "gnn_mouse_direct",
         "gnn_mouse_direct_proxy_substituted"]
MOUSE = "rf_mouse_proxy"
KEYS = ["dataset","row_id","structure_key","scaffold","human_log","mouse_log"]
CONTRASTS = [("rf_mouse","rf_human_stacked"), ("rf_human_stacked","rf_structure"),
             ("rf_mouse","rf_structure"), ("gnn_mouse_direct","gnn_mouse_direct_proxy_substituted")]


def rank_info(v):
    # Rank ordering is invariant when copies of the same scaffold are repeated.
    vals, ix = np.unique(v, return_inverse=True)
    return np.argsort(ix,kind="stable"), np.r_[0, np.cumsum(np.bincount(ix))[:-1]], ix


def weighted_ranks(w, rank_spec):
    order,starts,ix = rank_spec
    freq = np.add.reduceat(w[:,order],starts,axis=1)
    return (np.cumsum(freq,axis=1) - 0.5 * freq)[:,ix]


def rank_interval(y,p,index,draws):
    sy,sp = rank_info(y),rank_info(p)
    values = []
    for block in np.array_split(draws, 50):
        w = block[:,index]
        center = w.sum(axis=1,keepdims=True) / 2
        a, b = weighted_ranks(w,sy)-center, weighted_ranks(w,sp)-center
        cov = (w*a*b).sum(axis=1)
        denom = np.sqrt((w*a*a).sum(axis=1) * (w*b*b).sum(axis=1))
        values.extend(np.divide(cov,denom,out=np.full(len(cov),np.nan),where=denom>0))
    return np.nanpercentile(values,[2.5,97.5])


def add_interval(row,name,values,bootstrap):
    mid,low,high = uncertainty(values,*bootstrap)
    row[name],row[name+"_lo"],row[name+"_hi"] = mid,low,high


def run(datasets):
    metrics, effects, seed_stats, oof_stats = [],[],[],[]
    ensembles = []
    for name in datasets:
        raw = pd.concat([pd.read_csv(HERE/name/f"predictions_{s}.csv", dtype={"row_id":str}) for s in SEEDS])
        raw["scaffold"] = raw.scaffold.fillna("__acyclic__")
        assert (raw.groupby(KEYS,dropna=False).seed.nunique() == len(SEEDS)).all()
        assert not raw.duplicated(["row_id","seed"]).any()
        frame = raw.groupby(KEYS, dropna=False,sort=False)[[MOUSE]+HUMAN].mean().reset_index()
        ensembles.append(frame)
        boot = bootstrap_weights(frame.scaffold)
        base = dict(dataset=name, n=len(frame), n_scaffolds=frame.scaffold.nunique())
        folds = pd.concat([pd.read_csv(HERE/name/f"folds_{s}.csv", dtype={"row_id":str}) for s in SEEDS])
        folds["scaffold"] = folds.scaffold.fillna("__acyclic__")
        assert (folds.groupby(["seed","scaffold"]).oof_fold.nunique()==1).all()
        assert (folds.groupby("row_id").seed.nunique()==len(SEEDS)).all()
        for seed,g in folds.groupby("seed"):
            e = np.abs(g.mouse_oof-g.mouse_log)
            oof_stats.append(dict(dataset=name,seed=seed,n=len(g),n_scaffolds=g.scaffold.nunique(),
                                  mae=e.mean(),within_2x=(e<=FACTOR_TWO).mean(),
                                  rmse=np.sqrt((e**2).mean()),spearman=spearmanr(g.mouse_log,g.mouse_oof).statistic))

        for model in [MOUSE] + HUMAN:
            target = "mouse_log" if model == MOUSE else "human_log"
            y,p = frame[target].to_numpy(),frame[model].to_numpy()
            e = np.abs(y-p)
            row = dict(**base,target=target,model=model,rmse=np.sqrt(np.mean(e**2)),bias=np.mean(p-y),
                       spearman=spearmanr(y,p).statistic)
            row["spearman_lo"],row["spearman_hi"] = rank_interval(y,p,boot[0],boot[1])
            add_interval(row,"mae",e,boot)
            add_interval(row,"within_2x",(e<=FACTOR_TWO).astype(float),boot)
            metrics.append(row)
            for seed,g in raw.groupby("seed"):
                err = np.abs(g[target]-g[model])
                seed_stats.append(dict(**base,seed=seed,target=target,model=model,mae=err.mean(),
                                  within_2x=(err<=FACTOR_TWO).mean(),spearman=spearmanr(g[target],g[model]).statistic))

        for model,reference in CONTRASTS:
            e1,e0 = np.abs(frame[model]-frame.human_log),np.abs(frame[reference]-frame.human_log)
            row = dict(**base, model=model,reference=reference)
            add_interval(row,"delta_mae",e1-e0,boot)
            add_interval(row,"delta_within_2x",(e1<=FACTOR_TWO).astype(float)-(e0<=FACTOR_TWO).astype(float),boot)
            effects.append(row)

    for rows,path in [(metrics,"metrics.csv"),(effects,"contrasts.csv"),(seed_stats,"per_seed_metrics.csv"),
                      (oof_stats,"mouse_oof_metrics.csv")]:
        pd.DataFrame(rows).to_csv(HERE/path,index=False)
    pd.concat(ensembles,ignore_index=True).to_csv(HERE/"ensemble_predictions.csv",index=False)
    print(pd.DataFrame(effects)[["dataset","model","reference","delta_mae","delta_mae_lo","delta_mae_hi"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",default=["expansion","asap"],choices=["expansion","asap"])
    run(parser.parse_args().datasets)
