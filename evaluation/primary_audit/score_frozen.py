"""Evaluate seven frozen predictors on chemically verified, primary-paper assay pairs."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SOURCES = ("expansion","asap")
MODELS = ["gnn_structure","gnn_mouse_direct","gnn_mouse_residual","rf_structure","rf_mouse","mouse_linear","median_offset"]
CONTRASTS = [
    ("gnn_mouse_direct","gnn_structure"), ("gnn_mouse_residual","gnn_structure"),
    ("rf_mouse","rf_structure"), ("gnn_mouse_direct","mouse_linear"),
    ("gnn_mouse_residual","mouse_linear"), ("rf_mouse","mouse_linear"),
    ("gnn_mouse_direct","rf_mouse"), ("gnn_mouse_residual","gnn_mouse_direct"),
]
N_BOOT = 5000
SEED = 20261129


def main():
    ref = pd.read_csv(HERE/"rsc_verified_input.csv").set_index("row_id")
    assert len(ref)==14 and ref.index.is_unique and ref.scaffold.nunique()==8
    assert ref.human_relation.eq("eq").all() and ref.mouse_relation.eq("eq").all()
    groups, labels = pd.factorize(ref.scaffold,sort=True)
    draws = np.random.default_rng(SEED).multinomial(len(labels),np.full(len(labels),1/len(labels)),size=N_BOOT)
    multiplicity = draws[:,groups]
    def describe(values):
        boot = (multiplicity @ values)/multiplicity.sum(axis=1)
        lo,hi = np.quantile(boot,[.025,.975])
        return float(values.mean()),float(lo),float(hi)
    metrics,paired = [],[]
    truth = ref.human_log.to_numpy()
    for source in SOURCES:
        p = pd.read_csv(HERE/f"{source}_predictions.csv")
        assert len(p)==len(ref)*len(MODELS) and not p.duplicated(["row_id","model"]).any()
        assert set(p.row_id)==set(ref.index) and set(p.model)==set(MODELS) and p.split.eq("external").all()
        view = p.pivot(index="row_id",columns="model",values="prediction").loc[ref.index,MODELS]
        assert np.isfinite(view.to_numpy()).all()
        y_from_predictions = p.drop_duplicates("row_id").set_index("row_id").loc[ref.index,"human_log"]
        np.testing.assert_allclose(y_from_predictions,truth)
        absolute,within = {},{}
        for name in MODELS:
            v = view[name].to_numpy()
            error = v-truth
            absolute[name] = np.abs(error)
            within[name] = (absolute[name]<=np.log10(2)).astype(float)
            mae,lo,hi = describe(absolute[name])
            f2,flo,fhi = describe(within[name])
            metrics.append(dict(source=source,dataset="koovits",model=name,n=len(ref),scaffolds=len(labels),
                                mae=mae,mae_low=lo,mae_high=hi,within_twofold=f2,within_low=flo,within_high=fhi,
                                mean_signed_error=error.mean(),rmse=np.sqrt(np.mean(error**2)),
                                spearman=spearmanr(v,truth).statistic,n_boot=N_BOOT))
        for model,base in CONTRASTS:
            for label,observed in (("mae",absolute),("within_twofold",within)):
                delta,lo,hi = describe(observed[model]-observed[base])
                paired.append(dict(source=source,dataset="koovits",candidate=model,reference=base,metric=label,
                                   n=len(ref),scaffolds=len(labels),candidate_minus_reference=delta,ci_low=lo,
                                   ci_high=hi,n_boot=N_BOOT,seed=SEED))
    pd.DataFrame(metrics).to_csv(HERE/"external_metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(HERE/"external_contrasts.csv",index=False)
    print(pd.DataFrame(metrics).pivot(index="model",columns="source",values="mae").round(4))
    print(pd.DataFrame(paired).query("metric=='mae'")[["source","candidate","reference","candidate_minus_reference","ci_low","ci_high"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
