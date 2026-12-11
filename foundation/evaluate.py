"""Scaffold-tuned frozen MoLFormer ridge readouts, optionally conditioned on measured mouse."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ALPHAS = (0.1, 1., 10., 100., 1000., 10000.)
SOURCES = {"expansion": "analysis_input.csv", "asap": "asap_input.csv"}


def matrices(train, predict, embeddings, assist):
    standard = StandardScaler().fit(embeddings[train.embedding_id])
    xtr = standard.transform(embeddings[train.embedding_id])
    xev = standard.transform(embeddings[predict.embedding_id])
    y = train.human_log.to_numpy()
    # Eliminate the unpenalized intercept and optional mouse coefficient by orthogonal projection.
    base_train = np.ones((len(train), 1))
    base_eval = np.ones((len(predict), 1))
    if assist:
        base_train = np.column_stack((base_train, train.mouse_log))
        base_eval = np.column_stack((base_eval, predict.mouse_log))
    projection = np.linalg.pinv(base_train)
    x_coeff, y_coeff = projection @ xtr, projection @ y
    return xtr - base_train @ x_coeff, y - base_train @ y_coeff, xev - base_eval @ x_coeff, base_eval @ y_coeff


def readout(mats, alpha):
    x, y, xeval, base = mats
    reg = Ridge(alpha=alpha, solver="cholesky", fit_intercept=False).fit(x, y)
    return base + reg.predict(xeval)


def evaluate_source(source, path, lookup, embeddings, validation, scores, effects, results):
    inp = pd.read_csv(path, dtype={"row_id":str})
    primary = inp.human_relation.eq("eq") & inp.mouse_relation.eq("eq") & np.isfinite(inp.human_log) & np.isfinite(inp.mouse_log)
    pairs = inp[primary].copy()
    pairs["embedding_id"] = pairs.smiles.map(lookup)
    if pairs.embedding_id.isna().any():
        raise ValueError("Missing embedding")
    train = pairs[pairs.split.eq("train")].copy()
    test = pairs[pairs.split.eq("test")].copy()
    roles = pd.read_csv(STUDY / "models" / source / "validation_assignments.csv", dtype={"row_id":str})
    train = train.merge(roles[["row_id", "role"]], on="row_id", how="left", validate="one_to_one")
    if train.role.isna().any() or set(train.connectivity) & set(test.connectivity):
        raise ValueError("Training validation allocation incomplete or test connectivity overlaps")
    dev, val = train[train.role.eq("fit")], train[train.role.eq("validate")]
    if not set(dev.scaffold.fillna("__acyclic__")).isdisjoint(val.scaffold.fillna("__acyclic__")):
        raise ValueError("Validation scaffold leakage")
    for col, assist in [("foundation_structure",False), ("foundation_mouse",True)]:
        mats = matrices(dev, val, embeddings, assist)
        validation_mae = [np.abs(readout(mats, a) - val.human_log).mean() for a in ALPHAS]
        alpha = ALPHAS[int(np.argmin(validation_mae))]
        for a, mae in zip(ALPHAS, validation_mae):
            validation.append(dict(dataset=source, model=col, alpha=a, validation_mae=mae, selected=a == alpha,
                                   fit_n=len(dev), validation_n=len(val)))
        test[col] = readout(matrices(train, test, embeddings, assist), alpha)
        err = test[col] - test.human_log
        scores.append({"dataset":source, "model":col, "alpha":alpha, "n_train":len(train), "n_test":len(test),
                       "n_scaffolds":test.scaffold.fillna("__acyclic__").nunique(),
                       "mae":np.mean(abs(err)), "rmse":np.sqrt(np.mean(err**2)),
                       "within_twofold":np.mean(abs(err)<=np.log10(2.)), "spearman":spearmanr(test[col],test.human_log).statistic})
    g, labels = pd.factorize(test.scaffold.fillna("__acyclic__"), sort=True)
    group_size = np.bincount(g)
    sample = np.random.default_rng(20261129).multinomial(len(labels), np.full(len(labels),1/len(labels)),size=5000)
    test["ae_structure"] = np.abs(test.foundation_structure-test.human_log)
    test["ae_mouse"] = np.abs(test.foundation_mouse-test.human_log)
    for metric, diff in [("mae", test.ae_mouse-test.ae_structure),
                         ("within_twofold", test.ae_mouse.le(np.log10(2.)).astype(int)-test.ae_structure.le(np.log10(2.)).astype(int))]:
        delta = (sample @ np.bincount(g, weights=diff))/(sample @ group_size)
        ci = np.quantile(delta, [.025, .975])
        effects.append({"dataset":source, "contrast":"mouse-assisted minus structure-only", "metric":metric,
                        "delta":diff.mean(), "ci_lower":ci[0], "ci_upper":ci[1], "n":len(test),
                        "scaffolds":len(labels), "draws":5000,"seed":20261129})
    results.append(test[["dataset", "row_id", "structure_key", "scaffold", "human_log", "mouse_log",
                         "foundation_structure", "foundation_mouse","ae_structure","ae_mouse"]])


def main():
    lookup = pd.read_csv(HERE / "embedding_index.csv").set_index("smiles").embedding_id
    embeddings = np.load(HERE / "embeddings.npy",allow_pickle=False).astype(float)
    validation, scores, effects, results = [], [], [], []
    with threadpool_limits(limits=4):
        for source, name in SOURCES.items():
            evaluate_source(source, STUDY / name, lookup, embeddings, validation,scores,effects,results)
    pd.DataFrame(validation).to_csv(HERE / "alpha_selection.csv",index=False)
    pd.DataFrame(scores).to_csv(HERE / "metrics.csv",index=False)
    pd.DataFrame(effects).to_csv(HERE / "contrasts.csv",index=False)
    pd.concat(results,ignore_index=True).to_csv(HERE / "predictions.csv",index=False)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
