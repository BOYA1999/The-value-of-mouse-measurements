"""Recompute native model contrasts, fixed-batch bounds and reporting-limit sensitivities.

From the study root: python extension/review_analyses/batch/recompute.py
Reads the original release records and frozen test predictions; performs no refitting.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "extension" / "assay_audit"))
from run_audit import CAMPAIGNS, MODELS, SEED, budget_curve, inputs, interval_scores, masked_replay
from evaluate import bootstrap_weights, uncertainty


def exact_contrast(data, prediction, comparator):
    residual = (data[prediction] - data.human_log).abs() - (data[comparator] - data.human_log).abs()
    scaffold = data.scaffold.fillna("")
    estimate, ci_low, ci_high = uncertainty(residual, *bootstrap_weights(scaffold))
    groups = residual.groupby(scaffold).agg(["size", "sum"])
    leave_one_out = (residual.sum() - groups["sum"]) / (len(data) - groups["size"])
    return dict(n=len(data), n_scaffolds=len(groups), mean_scaffold_size=groups["size"].mean(),
                singleton_scaffolds=groups["size"].eq(1).sum(), largest_scaffold=groups["size"].max(),
                largest_share=groups["size"].max() / len(data), delta=estimate, ci_low=ci_low,
                ci_high=ci_high, loo_min=leave_one_out.min(), loo_max=leave_one_out.max())


def report_bounds(data):
    observed = data.loc[data.human_relation.isin(["eq", "lt", "gt"])]
    absent = data.loc[data.human_relation.eq("missing")]
    assert len(data) == len(observed) + len(absent)
    scores = np.asarray([interval_scores(r.human_relation, r.human_log, r.baseline, r.policy)[2:]
                         for r in observed.itertuples()])
    width_sum = absent.w.sum()
    batch_low = (scores[:, 0].sum() - width_sum) / len(data)
    batch_high = (scores[:, 1].sum() + width_sum) / len(data)
    eligible = absent.loc[absent.mouse_available]
    return dict(n=len(data), n_human_exact=observed.human_relation.eq("eq").sum(),
                n_human_bounded=observed.human_relation.ne("eq").sum(), n_human_missing=len(absent),
                n_missing_with_mouse=len(eligible), mean_gap_missing_with_mouse=eligible.w.mean(),
                n_exact_or_bounded=len(observed), informative_delta_low=scores[:, 0].mean(),
                informative_delta_high=scores[:, 1].mean(), informative_twofold_low=scores[:, 2].mean(),
                informative_twofold_high=scores[:, 3].mean(), batch_low=batch_low, batch_high=batch_high)


def recoded_zeros(architecture):
    raw = pd.read_csv(ROOT / "data" / "expansion" / "expansion_data_raw.csv").set_index("Molecule Name")
    roster = pd.read_csv(ROOT / CAMPAIGNS["expansion"]).query("split == 'test'").set_index("row_id")
    raw_human = pd.to_numeric(raw.loc[roster.index, "HLM CLint"], errors="coerce")
    pos_min = raw_human[raw_human > 0].min()
    zero = roster.loc[roster.human_relation.eq("zero")].copy()
    assert set(raw_human[raw_human == 0].index) == set(zero.index)
    source = pd.read_csv(ROOT / "models" / "expansion" / "predictions.csv")
    base, assisted = MODELS[architecture]
    pred = source.loc[source.split.eq("test") & source.row_id.isin(zero.index) &
                      source.model.isin([base, assisted])]
    assert not pred.duplicated(["row_id", "model", "seed"]).any()
    assert pred.groupby(["row_id", "model"]).seed.agg(frozenset).eq(frozenset([17, 41, 79])).all()
    means = pred.pivot_table(index="row_id", columns="model", values="prediction", aggfunc="mean")
    zero = zero.join(means, validate="one_to_one")
    zero["mouse_available"] = zero.mouse_relation.eq("eq") & np.isfinite(zero.mouse_log)
    assert zero[base].notna().all() and zero[assisted].notna().eq(zero.mouse_available).all()
    zero["baseline"] = zero[base]
    zero["policy"] = zero[assisted].where(zero.mouse_available, zero[base])
    zero["w"] = (zero.policy - zero.baseline).abs()
    zero["human_relation"] = "lt"
    zero["human_log"] = np.log10(pos_min)
    return zero.reset_index(), pos_min


def source_floor_records():
    ledger = pd.read_csv(ROOT / "data" / "external" / "asap_assay_ledger.csv").set_index("compound_id")
    table = pd.read_csv(ROOT / CAMPAIGNS["asap"]).query("split == 'test' and human_relation == 'lt'")
    rel = table.set_index("row_id")[["human_relation", "human_log", "mouse_relation"]].copy()
    rel["source_row_0based"] = ledger.loc[rel.index, "source_row_0based"]
    rel["raw_human"] = pd.to_numeric(ledger.loc[rel.index, "hlm_ul_min_mg_raw"])
    rel["applied_upper_limit"] = 10 ** rel.human_log
    assert rel.raw_human.between(0, 10, inclusive="neither").all() and rel.applied_upper_limit.eq(10).all()
    # Zero-based HLM exclusions published by the organizer in its Polaris Known Issues section.
    assert sorted(rel.source_row_0based) == [519, 524, 547, 553]
    return rel


def check_values(actual, expected, names):
    np.testing.assert_allclose([actual[k] for k in names], [expected[k] for k in names],
                               atol=2e-12, rtol=1e-10)


def main():
    floor_rows = source_floor_records()
    effects, batches, budgets, sensitivity = [], [], [], []
    original_budget = pd.read_csv(ROOT / "extension" / "assay_audit" / "budget.csv")
    original_replay = pd.read_csv(ROOT / "extension" / "assay_audit" / "replay_summary.csv")
    floor_rows.to_csv(HERE / "asap_below_floor.csv")
    for dataset in CAMPAIGNS:
        contrasts = pd.read_csv(ROOT / "evaluation" / dataset / "contrasts.csv")
        contrasts = contrasts.query("stratum == 'all' and metric == 'delta_mae'")
        for model in MODELS:
            key = {"dataset": dataset, "architecture": model}
            frame = inputs(dataset, model)
            exact = frame.loc[frame.human_relation.eq("eq")]
            paired = exact.loc[exact.mouse_available]
            paired_result = exact_contrast(paired, "policy", "baseline")
            observed_result = exact_contrast(exact, "policy", "baseline")
            np.testing.assert_allclose(observed_result["delta"], paired_result["delta"] * len(paired) / len(exact))
            expected = contrasts.loc[contrasts.model.eq(MODELS[model][1]) &
                                     contrasts.comparator.eq(MODELS[model][0])].iloc[0]
            np.testing.assert_allclose([paired_result[x] for x in ("delta", "ci_low", "ci_high")],
                                       expected[["estimate", "ci_lo", "ci_hi"]].astype(float), atol=2e-12)
            effects.append(dict(**key, cohort="paired", comparison="policy_minus_structure", **paired_result))
            effects.append(dict(**key, cohort="all_exact_human", comparison="policy_minus_structure", **observed_result))
            if model == "GNN":
                pred = pd.read_csv(ROOT / "models" / dataset / "predictions.csv")
                linear = pred.query("split == 'test' and model == 'mouse_linear'").groupby("row_id").prediction.mean()
                vs_linear = paired.join(linear.rename("mouse_only"), on="row_id", validate="one_to_one")
                assert vs_linear.mouse_only.notna().all()
                effects.append(dict(**key, cohort="paired", comparison="policy_minus_mouse_only",
                                    **exact_contrast(vs_linear, "policy", "mouse_only")))
            whole = report_bounds(frame)
            _, budget, _ = budget_curve(frame)
            _, replay, _ = masked_replay(frame, np.random.default_rng(SEED))
            replay = replay.iloc[0]
            archived = original_replay.query("dataset == @dataset and architecture == @model").iloc[0]
            check_values(replay, archived, ["first_k", "random_median", "random_q25", "random_q75"])
            batches.append(dict(**key, **whole, sign_ranked=int(replay.first_k),
                                sign_random_median=replay.random_median, sign_random_q25=replay.random_q25,
                                sign_random_q75=replay.random_q75, sign_n_paired=int(replay.n_paired)))
            for row in budget.to_dict("records"):
                tol = row["tolerance"]
                ref = original_budget.query("dataset == @dataset and architecture == @model and tolerance == @tol").iloc[0]
                check_values(row, ref, ["initial_low", "initial_high", "k_optimal", "k_uniform_mean"])
                np.testing.assert_allclose([whole["batch_low"], whole["batch_high"]], [row["initial_low"], row["initial_high"]])
                budgets.append(dict(**key, **row))
            if dataset == "expansion":
                zero, limit = recoded_zeros(model)
                changed = pd.concat([frame, zero], ignore_index=True)
                scenario = f"raw_zero_as_less_than_{limit:g}"
                count = len(zero)
            else:
                changed = frame.copy()
                is_floor = changed.row_id.isin(floor_rows.index)
                assert is_floor.sum() == len(floor_rows)
                changed.loc[is_floor, "human_relation"] = "missing"
                changed.loc[is_floor, "human_log"] = np.nan
                scenario = "below_reliable_floor_as_wholly_missing"
                count = int(is_floor.sum())
            result = report_bounds(changed)
            sensitivity.append(dict(**key, scenario=scenario, n_recoded=count, n=result["n"],
                                    primary_low=whole["batch_low"], primary_high=whole["batch_high"],
                                    scenario_low=result["batch_low"], scenario_high=result["batch_high"]))
    for name, records in [("native_contrasts", effects), ("native_batches", batches),
                          ("native_width_budgets", budgets), ("label_sensitivity", sensitivity)]:
        pd.DataFrame(records).to_csv(HERE / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
