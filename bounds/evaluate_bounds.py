"""Evaluate a measured-mouse-if-available HLM prediction policy on each fixed test set."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "evaluation"))
from evaluate import bootstrap_weights, uncertainty, FACTOR_TWO  # shared frozen bootstrap

MODELS = ["gnn_structure", "gnn_mouse_direct"]
KEY = ["dataset", "split", "row_id"]


def interval_scores(relation, cut, base, policy):
    """Sharp pointwise ranges over the same latent log10 outcome for both models."""
    if relation == "eq":
        e0, e1 = abs(base-cut), abs(policy-cut)
        delta = e1-e0
        hit = float(e1 <= FACTOR_TWO) - float(e0 <= FACTOR_TWO)
        return e0, e1, delta, delta, hit, hit
    # The absolute error change is piecewise-linear, with knots at both predictions.
    # Consider both eligible knots, the limiting value at the bound and the open tail.
    tail = policy - base if relation == "lt" else base - policy
    supported = (lambda y: y < cut) if relation == "lt" else (lambda y: y > cut)
    deltas = [tail, abs(policy-cut) - abs(base-cut)]
    for y in (base, policy):
        if supported(y):
            deltas.append(abs(policy-y) - abs(base-y))
    dist0 = max(base-cut, 0.0) if relation == "lt" else max(cut-base, 0.0)
    dist1 = max(policy-cut, 0.0) if relation == "lt" else max(cut-policy, 0.0)
    # Twofold hits are constant between window edges. Test all eligible edges and
    # open segments, retaining the open endpoint of the reporting inequality.
    l0, u0 = base - FACTOR_TWO, base + FACTOR_TWO
    l1, u1 = policy - FACTOR_TWO, policy + FACTOR_TWO
    edges = sorted(set([l0, u0, l1, u1, cut]))
    points = [edges[0]-1, edges[-1]+1] + edges
    points.extend((a+b)/2 for a,b in zip(edges,edges[1:]))
    hits = [float(l1 <= y <= u1) - float(l0 <= y <= u0) for y in points if supported(y)]
    return dist0, dist1, min(deltas), max(deltas), min(hits), max(hits)


def exact_summary(group, cohort):
    g = group
    y = g.human_log.to_numpy()
    e0 = np.abs(g.gnn_structure.to_numpy()-y)
    e1 = np.abs(g.policy_prediction.to_numpy()-y)
    h0 = (e0 <= FACTOR_TWO).astype(float)
    h1 = (e1 <= FACTOR_TWO).astype(float)
    weights = bootstrap_weights(g.scaffold.to_numpy())
    error_change = uncertainty(e1-e0, *weights)
    hit_change = uncertainty(h1-h0, *weights)
    return {
        "dataset":g.dataset.iloc[0], "split":g.split.iloc[0], "cohort":cohort,
        "n":len(g), "n_scaffolds":g.scaffold.nunique(), "n_mouse_available":g.mouse_available.sum(),
        "structure_mae":e0.mean(), "policy_mae":e1.mean(),
        "delta_mae":error_change[0], "delta_mae_ci_low":error_change[1], "delta_mae_ci_high":error_change[2],
        "structure_within2":h0.mean(), "policy_within2":h1.mean(),
        "delta_within2":hit_change[0], "delta_within2_ci_low":hit_change[1], "delta_within2_ci_high":hit_change[2],
        "interval_stability":"one_scaffold" if g.scaffold.nunique()==1 else "few_scaffolds" if g.scaffold.nunique()<10 else "ok",
    }


def assemble(source, path):
    cohort = pd.read_csv(source, dtype={"row_id":str})
    test = cohort[~cohort.split.str.lower().eq("train")].copy()
    test["scaffold"] = test.scaffold.fillna("")
    if test.duplicated(KEY).any():
        raise ValueError("Duplicate test identifiers")
    test["mouse_available"] = test.mouse_relation.eq("eq") & np.isfinite(test.mouse_log)
    pred = pd.read_csv(path, dtype={"row_id":str})
    pred = pred[pred.model.isin(MODELS) & ~pred.split.str.lower().eq("train")].copy()
    if pred.duplicated(KEY+["model","seed"]).any() or not np.isfinite(pred.prediction).all():
        raise ValueError("Duplicate or nonfinite predictions")
    required_seeds = set(pred.loc[pred.model.eq(MODELS[0]), "seed"])
    if not required_seeds:
        raise ValueError("Missing seed predictions")
    seedsets = pred.groupby(KEY+["model"]).seed.agg(frozenset)
    if not seedsets.map(lambda s:s==required_seeds).all():
        raise ValueError("Seed coverage differs by model or compound")
    wide = pred.groupby(KEY+["model"]).prediction.mean().unstack("model")
    merged = test.merge(wide.reset_index(), on=KEY, how="outer", validate="1:1", indicator=True)
    if not merged["_merge"].eq("both").all() or not np.isfinite(merged.gnn_structure).all():
        raise ValueError("Expected structure prediction for every curated test molecule")
    if not np.isfinite(merged.loc[merged.mouse_available, "gnn_mouse_direct"]).all():
        raise ValueError("Expected direct prediction for every quantifiable test mouse measurement")
    if merged.loc[~merged.mouse_available, "gnn_mouse_direct"].notna().any():
        raise ValueError("Assisted predictions on an unavailable mouse measurement")
    merged["policy_prediction"] = np.where(merged.mouse_available, merged.gnn_mouse_direct, merged.gnn_structure)
    if (merged.human_relation.isin(["eq","lt","gt"]) & ~np.isfinite(merged.human_log)).any():
        raise ValueError("Finite human threshold required for eq/lt/gt")
    return merged.drop(columns="_merge"), len(required_seeds)

def analyze(frame, n_seeds):
    tables = {"coverage": [], "exact": [], "bounds": []}
    entries = []
    for (dataset, split), t in frame.groupby(["dataset","split"],sort=False):
        for (relation, available), g in t.groupby(["human_relation","mouse_available"]):
            tables["coverage"].append(dict(dataset=dataset, split=split, human_relation=relation,
                mouse_exact_available=available, n=len(g), n_seeds=n_seeds, structures=t.shape[0]))
        exact = t[t.human_relation.eq("eq")]
        for cohort, group in (("all_human_exact",exact),("mouse_exact",exact[exact.mouse_available]),("fallback",exact[~exact.mouse_available])):
            if len(group):
                tables["exact"].append(exact_summary(group, cohort))
        use = t[t.human_relation.isin(["eq","lt","gt"])].copy()
        cols = ["structure_distance_to_interval", "policy_distance_to_interval", "delta_mae_inf", "delta_mae_sup",
                "delta_within2_min", "delta_within2_max"]
        use[cols] = [interval_scores(r.human_relation, r.human_log, r.gnn_structure, r.policy_prediction)
                     for r in use.itertuples()]
        for name, group in (("exact_and_bounded",use), ("bounded",use[use.human_relation.ne("eq")]),
                            ("left",use[use.human_relation.eq("lt")]), ("right",use[use.human_relation.eq("gt")])):
            if len(group):
                tables["bounds"].append(dict(dataset=dataset, split=split, cohort=name, n=len(group),
                    n_exact=group.human_relation.eq("eq").sum(), n_left=group.human_relation.eq("lt").sum(),
                    n_right=group.human_relation.eq("gt").sum(), n_mouse_available=group.mouse_available.sum(),
                    **group[cols].mean().to_dict()))
        entries.append(use[KEY+["structure_key","scaffold","human_relation","mouse_relation","human_log","mouse_log",
                                "gnn_structure","gnn_mouse_direct","policy_prediction"]+cols])
    return tables, pd.concat(entries, ignore_index=True)


def main():
    results = {name:[] for name in ("coverage","exact","bounds")}
    predictions = []
    for dataset, prepared in (("expansion","analysis_input.csv"), ("asap","asap_input.csv")):
        frame, n_seeds = assemble(STUDY / prepared, STUDY / "models" / dataset / "predictions.csv")
        records, rows = analyze(frame, n_seeds)
        predictions.append(rows)
        for key in results:
            results[key].extend(records[key])
    # With a shared fallback model the marginal effect is exactly the paired-only
    # effect times the experimentally observed mouse coverage, for each metric.
    e = pd.DataFrame(results["exact"])
    for _, group in e.groupby(["dataset", "split"]):
        indexed = group.set_index("cohort")
        whole = indexed.loc["all_human_exact"]
        paired = indexed.loc["mouse_exact"]
        for col in ("delta_mae", "delta_within2"):
            np.testing.assert_allclose(whole[col], paired[col] * paired["n"] / whole["n"], atol=1e-12)
    for key, rows in results.items():
        pd.DataFrame(rows).to_csv(HERE / f"{key}.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(HERE / "test_policy_rows.csv", index=False)
    print(pd.DataFrame(results["exact"]).to_string(index=False))
    print(pd.DataFrame(results["bounds"]).to_string(index=False))

if __name__ == "__main__":
    main()

