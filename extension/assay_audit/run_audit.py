"""Finite-cohort loss-difference bounds before and after exact HLM ascertainment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bounds"))
from evaluate_bounds import interval_scores

CAMPAIGNS = {"expansion": "analysis_input.csv", "asap": "asap_input.csv"}
MODELS = {"GNN": ("gnn_structure", "gnn_mouse_direct"), "RF": ("rf_structure", "rf_mouse")}
N_REPLAY = 5000
SEED = 20261130


def inputs(dataset, architecture):
    roster = pd.read_csv(ROOT / CAMPAIGNS[dataset]).query("split == 'test'").copy()
    source = pd.read_csv(ROOT / "models" / dataset / "predictions.csv")
    base_name, assisted_name = MODELS[architecture]
    selected = source.loc[source.split.eq("test") & source.model.isin([base_name, assisted_name])]
    assert not selected.duplicated(["row_id", "model", "seed"]).any()
    seeds = frozenset(selected.seed)
    assert selected.groupby(["row_id", "model"]).seed.agg(frozenset).eq(seeds).all()
    wide = selected.pivot_table(index="row_id", columns="model", values="prediction", aggfunc="mean")
    table = roster.merge(wide, on="row_id", how="outer", validate="one_to_one", indicator=True)
    assert table._merge.eq("both").all() and table[base_name].notna().all()
    assert table.human_relation.isin(["eq", "lt", "gt", "missing", "zero"]).all()
    table["mouse_available"] = table.mouse_relation.eq("eq") & np.isfinite(table.mouse_log)
    assert table[assisted_name].notna().eq(table.mouse_available).all()
    table["baseline"] = table[base_name]
    table["policy"] = table[assisted_name].where(table.mouse_available, table.baseline)
    table["w"] = (table.policy - table.baseline).abs()
    return table.loc[table.human_relation.ne("zero")].sort_values("row_id").copy()


def order_by_width(frame):
    return frame.sort_values(["w", "row_id"], ascending=[False, True], kind="stable")


def budget_curve(table):
    known = table.loc[table.human_relation.ne("missing")]
    bounds = np.array([interval_scores(r.human_relation, r.human_log, r.baseline, r.policy)[2:4]
                       for r in known.itertuples()])
    eligible = order_by_width(table.loc[table.human_relation.eq("missing") & table.mouse_available])
    weights = eligible.w.to_numpy()
    n = len(table)
    m = len(weights)
    remaining = np.r_[np.cumsum(weights[::-1])[::-1], 0.]
    floor = np.sum(bounds[:, 1] - bounds[:, 0]) / n
    budgets = np.arange(m + 1)
    expected = floor + 2 * weights.sum() * (1 - budgets / m) / n
    curve = pd.DataFrame({"n_batch":n, "n_eligible":m, "k":budgets, "optimal_width": floor + 2*remaining/n,
                          "uniform_mean_width":expected, "floor_width":floor})
    assert (curve.optimal_width <= expected + 1e-12).all()
    np.testing.assert_allclose(curve.optimal_width.iloc[[0,-1]], expected[[0,-1]], atol=1e-12)
    initial = (bounds.sum(axis=0) + np.array([-1,1])*weights.sum()) / n
    np.testing.assert_allclose(np.diff(initial)[0], curve.optimal_width.iloc[0], atol=1e-12)
    out = []
    for tolerance in (.05,.02):
        row = {"n_batch":n, "n_eligible":m, "initial_low":initial[0], "initial_high":initial[1],
               "initial_width":curve.optimal_width.iloc[0], "floor_width":floor, "tolerance":tolerance}
        for method,col in [("optimal","optimal_width"), ("uniform_mean","uniform_mean_width")]:
            reached = curve.k[curve[col] <= tolerance]
            row["k_" + method] = int(reached.iloc[0]) if len(reached) else None
        out.append(row)
    priorities = eligible[["row_id", "structure_key", "scaffold", "baseline", "policy", "w"]].copy()
    priorities["rank"] = np.arange(1,m+1)
    priorities["width_removed"] = 2*weights/n
    return curve, pd.DataFrame(out), priorities


def reveal(order, weights, delta):
    n = len(order)
    remaining = np.r_[np.cumsum(weights[order][::-1])[::-1], 0.]
    observed = np.r_[0., np.cumsum(delta[order])]
    low,high = (observed-remaining)/n, (observed+remaining)/n
    truth = delta.mean()
    assert (low <= truth+1e-12).all() and (high >= truth-1e-12).all()
    assert (np.diff(low)>=-1e-12).all() and (np.diff(high)<=1e-12).all()
    valid = np.flatnonzero((high < -1e-12) if truth < 0 else (low > 1e-12))
    return low, high, int(valid[0]) if len(valid) else np.nan


def masked_replay(table, rng):
    paired = table.loc[table.mouse_available & table.human_relation.eq("eq")].reset_index(drop=True)
    n = len(paired)
    w = paired.w.to_numpy()
    delta = (np.abs(paired.policy-paired.human_log)-np.abs(paired.baseline-paired.human_log)).to_numpy()
    ranked = order_by_width(paired).index.to_numpy()
    lo, hi, first = reveal(ranked,w,delta)
    stops = np.empty(N_REPLAY)
    mean_low = np.zeros(n+1)
    mean_high = np.zeros(n+1)
    for j in range(N_REPLAY):
        rnd_lo,rnd_hi,stops[j] = reveal(rng.permutation(n),w,delta)
        mean_low += rnd_lo / N_REPLAY
        mean_high += rnd_hi / N_REPLAY
    curve = pd.DataFrame({"k":np.arange(n+1), "n_paired":n, "rank_low":lo, "rank_high":hi,
                         "uniform_mean_low":mean_low, "uniform_mean_high":mean_high,
                         "truth":delta.mean(), "random_p_certified":np.mean(stops[:,None]<=np.arange(n+1),axis=0)})
    summary = pd.DataFrame([{"n_paired":n, "truth":delta.mean(), "first_k":first,
                             "random_q25":np.quantile(stops,.25), "random_median":np.median(stops),
                             "random_q75":np.quantile(stops,.75), "random_orders":N_REPLAY,
                             "fraction_random_as_early":float(np.mean(stops<=first))}])
    return curve,summary,pd.DataFrame({"draw":np.arange(N_REPLAY),"first_k":stops.astype(int)})


def main():
    outputs = {key:[] for key in ("width_curve","budget","priority","replay_curve","replay_summary","random_stops")}
    archived = pd.read_csv(ROOT / "missingness_sensitivity.csv").set_index("dataset")
    for dataset,filename in CAMPAIGNS.items():
        for architecture in MODELS:
            table = inputs(dataset,architecture)
            curve,budget,priority = budget_curve(table)
            if architecture == "GNN":
                old = archived.loc[dataset]
                np.testing.assert_allclose(budget.loc[0,["initial_low","initial_high"]].astype(float),
                                           old[["full_delta_inf","full_delta_sup"]].astype(float),atol=1e-12)
            # Common random orders across model families within each campaign.
            replay = masked_replay(table,np.random.default_rng(SEED))
            for key,val in zip(outputs,(curve,budget,priority,*replay)):
                outputs[key].append(val.assign(dataset=dataset,architecture=architecture))
    for key,parts in outputs.items():
        frame = pd.concat(parts,ignore_index=True)
        frame.to_csv(HERE / (key+".csv"),index=False)
        if key in ("budget","replay_summary"):
            print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
