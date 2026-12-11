"""Recompute or verify numeric extensions to the paired-clearance study."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {"expansion": ("analysis_input.csv", 3531, 515), "asap": ("asap_input.csv", 203, 95)}
STAGES = ("external", "qc", "kumar", "assay", "proxy", "training", "check")
MODELS = {"gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "rf_structure", "rf_mouse",
          "mouse_linear", "median_offset"}


def require(value, message):
    if not value:
        raise ValueError(message)


def table(path, keys):
    data = pd.read_csv(path)
    require(len(data) and not data[keys].isna().any().any() and not data.duplicated(keys).any(),
            f"Empty table, null or duplicate keys in {path.name}: {keys}")
    return data


def close(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1.e-7, rtol=1.e-7, equal_nan=False, err_msg=name)


def native():
    pools = {}
    for name, (filename, n_train, n_test) in SOURCES.items():
        data = table(ROOT / filename, ["row_id"])
        exact = data.human_relation.eq("eq") & data.mouse_relation.eq("eq")
        exact &= np.isfinite(data[["human_log", "mouse_log"]]).all(axis=1)
        train, test = data[exact & data.split.eq("train")], data[exact & data.split.eq("test")]
        require((len(train), len(test)) == (n_train, n_test) and
                set(train.connectivity).isdisjoint(test.connectivity), f"{name} native cohort mismatch")
        pools[name] = (data, train, test)
    return pools


def check_external(pools):
    folder = HERE / "external"
    verified = table(folder / "verified_input.csv", ["dataset", "paper_compound"])
    require(verified.row_id.is_unique and verified.connectivity.is_unique, "Duplicated external identity")
    known = set().union(*(set(x[0].connectivity) for x in pools.values()))
    known.update(pd.read_csv(ROOT / "evaluation/primary_audit/rsc_verified_input.csv").connectivity)
    require(known.isdisjoint(verified.connectivity), "External structures overlap the original campaigns")
    metrics = table(folder / "external_metrics.csv", ["dataset", "source", "model"])
    contrasts = table(folder / "external_contrasts.csv", ["dataset", "source", "model", "reference"])
    require(len(metrics) == 28 and len(contrasts) == 24 and
            set(metrics.dataset) == {"blaser", "wuitschik"} and set(metrics.source) == set(SOURCES),
            "External comparison matrix incomplete")
    require((contrasts.ci_low <= contrasts.ci_high).all(), "Invalid external contrast interval")
    bridge = table(folder / "bridge_input.csv", ["row_id"])
    require(len(bridge) == 1 and bridge.journal_compound.eq(9).all()
            and set(bridge.connectivity).isdisjoint(set(verified.connectivity) | known),
            "Incorrect Wuitschik bridged sensitivity addition")
    for source in SOURCES:
        pred = table(folder / f"{source}_predictions.csv", ["row_id", "model"])
        inflated = table(folder / f"{source}_bridge_sensitivity.csv", ["model"])
        w = pd.concat([verified[verified.dataset.eq("wuitschik")], bridge]).set_index("row_id")
        grid = pred.pivot(index="row_id", columns="model", values="prediction")
        require(grid.shape == (117, 7) and np.isfinite(grid).all().all() and set(inflated.model) == MODELS
                and inflated.n.eq(21).all(), "Incomplete sensitivity variant predictions")
        for row in inflated.itertuples():
            close(row.mae, (grid.loc[w.index, row.model] - w.human_log).abs().mean(), "Bridged sensitivity MAE")
        for dataset in ["wuitschik", "blaser"]:
            roster = verified[verified.dataset == dataset].set_index("row_id")
            block = metrics[(metrics.dataset == dataset) & (metrics.source == source)]
            role = "strict" if dataset == "wuitschik" else "connectivity-only representation sensitivity"
            require(len(roster) == 20 and set(block.model) == MODELS and block.n.eq(20).all()
                    and block.role.eq(role).all(), f"{source}/{dataset} cohort or role mismatch")
            if dataset == "wuitschik":
                require(roster.unassigned_centers.eq(0).all(), "Strict panel contains unresolved stereocenters")
            p = grid.loc[roster.index]
            ae = p.sub(roster.human_log, axis=0).abs()
            for row in block.itertuples():
                close(row.mae, ae[row.model].mean(), "External MAE")
                close(row.within_twofold, (ae[row.model] <= np.log10(2.)).mean(), "External twofold")
            for row in contrasts[(contrasts.dataset == dataset) & (contrasts.source == source)].itertuples():
                close(row.mae_difference, (ae[row.model] - ae[row.reference]).mean(), "Matched external delta")
    keys = ["dataset", "source", "model"]
    all_rows = table(folder / "all_positive_mouse_predictions.csv", [*keys, "paper_compound"])
    uni = table(folder / "all_positive_mouse_only.csv", keys)
    require(len(uni) == 8, "Incomplete all-positive mouse-only comparison")
    facts = table(folder / "source_pairs.csv", ["dataset", "paper_compound"])
    positive = facts[(facts.human_uL_min_mg > 0) & (facts.mouse_uL_min_mg > 0)]
    for row in uni.itertuples():
        g = all_rows[(all_rows.dataset == row.dataset) & (all_rows.source == row.source) & (all_rows.model == row.model)]
        orig = positive.loc[positive.dataset == row.dataset].set_index("paper_compound")
        require(len(g) == row.n == {"wuitschik": 21, "blaser": 22}[row.dataset]
                and set(g.paper_compound) == set(orig.index), "All-positive roster mismatch")
        close(g.human_log, np.log10(orig.loc[g.paper_compound, "human_uL_min_mg"]), "Primary printed label")
        close(row.mae, np.abs(g.human_log - g.prediction).mean(), "All-positive mouse-only MAE")
    st = table(folder / "blaser_stereo_sensitivity.csv", keys)
    require(len(st) == 14 and ((st.mean_per_compound_minimum_absolute_error >= 0)
            & (st.mean_per_compound_maximum_absolute_error >= st.mean_per_compound_minimum_absolute_error - 1e-12)
            & (st.maximum_within_compound_absolute_error_span >= 0)).all(), "Invalid stereo sensitivity envelope")
    crosswalk = table(HERE / "qc/wuitschik_independent_crosswalk.csv", ["article_number"])
    require(len(crosswalk) == 26 and crosswalk.structure_key.is_unique and crosswalk.human_printed.notna().sum() == 25
            and ((crosswalk.human_printed > 0) & (crosswalk.mouse_printed > 0)).sum() == 21,
            "Wuitschik provenance roster mismatch")
    measured = crosswalk.human_printed.notna()
    close(crosswalk.loc[measured, "mouse_catalog_standard"], 1000 * crosswalk.loc[measured, "mouse_printed"],
          "Source catalogue scale")
    require(set(crosswalk.loc[crosswalk.decision.eq("included"), "structure_key"]) ==
            set(verified.loc[verified.dataset.eq("wuitschik"), "structure_key"]), "Strict crosswalk membership mismatch")
    print("Verified external panels, structural crosswalk and all-positive mouse-only comparators.")


def check_assay(pools):
    folder = HERE / "assay_audit"
    keys = ["dataset", "architecture"]
    budgets = table(folder / "budget.csv", [*keys, "tolerance"])
    curve = table(folder / "width_curve.csv", [*keys, "k"])
    priority = table(folder / "priority.csv", [*keys, "row_id"])
    replay = table(folder / "replay_curve.csv", [*keys, "k"])
    summary = table(folder / "replay_summary.csv", keys)
    stops = table(folder / "random_stops.csv", [*keys, "draw"])
    censor = table(folder / "censor_replay.csv", keys)
    orders = table(folder / "alternative_orders.csv", ["dataset", "ordering"])
    require(len(budgets) == 8 and len(summary) == len(censor) == 4, "Incomplete assay audit matrix")
    for ds, (frame, _, test) in pools.items():
        batch = frame[frame.split.eq("test") & ~frame.human_relation.eq("zero")]
        eligible = batch[batch.human_relation.eq("missing") & batch.mouse_relation.eq("eq")]
        native_preds = table(ROOT / "models" / ds / "predictions.csv", ["row_id", "model", "seed"])
        means = native_preds.pivot_table(index="row_id", columns="model", values="prediction", aggfunc="mean")
        obs = batch[batch.mouse_relation.eq("eq") & batch.human_relation.isin(["eq", "lt", "gt"])].set_index("row_id")
        alt = orders[orders.dataset.eq(ds)]
        require(len(alt) == 4 and alt.n.eq(len(test)).all() and alt.k_quarter.eq(int(np.ceil(len(test)/4))).all(),
                "Alternative assay ordering roster mismatch")
        for arch in ("GNN", "RF"):
            def block(data):
                return data[(data.dataset == ds) & (data.architecture == arch)]
            p = block(priority).sort_values("rank")
            c = block(curve).sort_values("k")
            m, n = len(eligible), len(batch)
            require(set(p.row_id) == set(eligible.row_id) and list(p["rank"]) == list(range(1, m + 1))
                    and (np.diff(p.w) <= 1e-12).all(), "Invalid missing-assay ranking")
            close(p.w, np.abs(p.policy - p.baseline), "Acquisition weights")
            close(p.width_removed, 2 * p.w / n, "Width removed per measurement")
            require(list(c.k) == list(range(m + 1)) and c.n_batch.eq(n).all() and c.n_eligible.eq(m).all(),
                    "Invalid budget denominator or missing budget")
            remaining = np.r_[np.cumsum(p.w.to_numpy()[::-1])[::-1], 0.]
            close(c.optimal_width, c.floor_width + 2 * remaining / n, "Ranked width")
            close(c.uniform_mean_width, c.floor_width + 2 * p.w.sum() * (1 - c.k / m) / n, "Uniform width")
            require((c.optimal_width <= c.uniform_mean_width + 1e-12).all()
                    and (c.floor_width >= -1e-12).all(), "Violated width bounds")
            for row in block(budgets).itertuples():
                close(row.initial_high - row.initial_low, c.iloc[0].optimal_width, "Initial interval width")
                require(row.k_optimal == c.loc[c.optimal_width <= row.tolerance, "k"].min()
                        and row.k_uniform_mean == c.loc[c.uniform_mean_width <= row.tolerance, "k"].min(),
                        "Wrong first tolerance crossing")
            r, s = block(replay).sort_values("k"), block(summary).iloc[0]
            require(list(r.k) == list(range(len(test) + 1)) and (r.rank_low <= s.truth + 1e-12).all()
                    and (r.rank_high >= s.truth - 1e-12).all() and (np.diff(r.rank_low) >= -1e-12).all()
                    and (np.diff(r.rank_high) <= 1e-12).all(), "Replay envelope failed to contain final truth")
            close([r.iloc[-1].rank_low, r.iloc[-1].rank_high], [s.truth, s.truth], "Terminal replay bounds")
            first = r.loc[(r.rank_high < -1e-12) | (r.rank_low > 1e-12), "k"].min()
            require(first == s.first_k and len(block(stops)) == s.random_orders == 5000, "Incorrect replay stop count")
            close(np.quantile(block(stops).first_k, [.25, .5, .75]), [s.random_q25, s.random_median, s.random_q75],
                  "Random stop quantiles")
            cc = block(censor).iloc[0]
            require(cc.n == cc.n_exact + cc.n_lt + cc.n_gt and cc.n_exact == len(test)
                    and cc.final_low <= cc.final_high + 1e-12, "Incorrect censoring population or bounds")
            base, assisted = ("gnn_structure", "gnn_mouse_direct") if arch == "GNN" else ("rf_structure", "rf_mouse")
            a, b = means.loc[obs.index, base].to_numpy(), means.loc[obs.index, assisted].to_numpy()
            y = obs.human_log.to_numpy()
            terminal = np.abs(b - y) - np.abs(a - y)
            # For a one-sided result, this monotone piecewise-linear loss difference reaches
            # its extremes at the finite reporting bound or the limit of the open half-line.
            limit = np.where(obs.human_relation.eq("lt"), b - a, a - b)
            endpoint = np.where(obs.human_relation.eq("eq"), terminal, limit)
            lower, upper = np.minimum(terminal, endpoint), np.maximum(terminal, endpoint)
            close([cc.final_low, cc.final_high], [lower.mean(), upper.mean()], "One-sided terminal bounds")
            close(s.truth, terminal[obs.human_relation.eq("eq")].mean(), "Masked exact-pair truth")
            close(c.floor_width, (upper - lower).sum() / n, "Irreducible censored width")
            close(p.w.sum(), (means.loc[eligible.row_id, assisted] - means.loc[eligible.row_id, base]).abs().sum(),
                  "Total missing-assay width weight")
            if arch == "GNN":
                w = alt.loc[alt.ordering.eq("w")].iloc[0]
                require(w.first_k == s.first_k, "Alternative table reports a different primary stopping time")
    print("Verified finite-cohort widths, ranked/random stopping times and censoring counts.")


def check_proxy(pools):
    folder = HERE / "proxy"
    predictions = table(folder / "ensemble_predictions.csv", ["dataset", "row_id"])
    metrics = table(folder / "metrics.csv", ["dataset", "model", "target"])
    contrasts = table(folder / "contrasts.csv", ["dataset", "model", "reference"])
    require(len(contrasts) == 8 and len(metrics) == 12 and
            np.isfinite(predictions[list(set(metrics.model) | set(metrics.target))]).all().all(),
            "Missing proxy comparisons or values")
    for ds, (_, train, test) in pools.items():
        p = predictions[predictions.dataset == ds].set_index("row_id")
        require(set(p.index) == set(test.row_id), "Proxy test roster mismatch")
        close(p.loc[test.row_id, "human_log"], test.human_log, "Proxy human labels")
        for seed in [17, 41, 79]:
            folds = table(folder / ds / f"folds_{seed}.csv", ["row_id"])
            require(set(folds.row_id) == set(train.row_id) and set(folds.oof_fold) == set(range(5))
                    and folds.groupby("scaffold", dropna=False).oof_fold.nunique().eq(1).all(),
                    "Proxy out-of-fold scaffold leakage or incorrect roster")
            expected_groups = train.set_index("row_id").loc[folds.row_id, "scaffold"].fillna("__acyclic__")
            require(np.array_equal(folds.scaffold.fillna("__acyclic__"), expected_groups),
                    "Proxy scaffold assignments differ from the original training rows")
        for row in metrics[metrics.dataset == ds].itertuples():
            close(row.mae, (p[row.target] - p[row.model]).abs().mean(), "Proxy MAE")
        for row in contrasts[contrasts.dataset == ds].itertuples():
            a, b = (p[row.model] - p.human_log).abs(), (p[row.reference] - p.human_log).abs()
            close(row.delta_mae, (a - b).mean(), "Matched proxy delta")
            close(row.delta_within_2x, (a <= np.log10(2)).mean() - (b <= np.log10(2)).mean(), "Proxy twofold delta")
    print("Verified proxy out-of-fold group separation and matched test-compound comparisons.")


def check_training(pools, folder):
    ids = table(folder / "selected_training_ids.csv.gz", ["dataset", "draw", "row_id"])
    pred = table(folder / "heldout_predictions.csv.gz", ["dataset", "draw", "row_id"])
    metrics = table(folder / "combined_model_metrics.csv", ["dataset", "draw", "model"])
    contrasts = table(folder / "combined_paired_mae_contrasts.csv", ["dataset", "draw", "candidate", "reference"])
    summary = table(folder / "combined_sensitivity_summary.csv", ["dataset", "candidate", "reference"])
    require((len(pred), len(metrics), len(contrasts), len(summary)) == (6100, 140, 120, 12)
            and np.isfinite(pred[list(set(metrics.model))]).all().all(),
            "Incomplete training sensitivity matrix")
    for ds, (_, train, test) in pools.items():
        scaffold = train.scaffold.fillna("__acyclic__")
        groups = np.array(sorted(set(scaffold)))
        for draw in range(1, 11):
            seed = 20261129 + draw
            g = np.random.default_rng(seed).choice(groups, int(.8 * len(groups)), replace=False)
            selected = ids[(ids.dataset == ds) & (ids.draw == draw)]
            require(set(selected.row_id) == set(train.loc[scaffold.isin(g), "row_id"])
                    and selected.draw_seed.eq(seed).all(), "Wrong sampled training groups")
            p = pred[(pred.dataset == ds) & (pred.draw == draw)].set_index("row_id")
            require(set(p.index) == set(test.row_id), "Training sensitivity test roster mismatch")
            close(p.loc[test.row_id, "human_log"], test.human_log, "Sensitivity observed label")
            m = metrics[(metrics.dataset == ds) & (metrics.draw == draw)]
            for row in m.itertuples():
                close(row.mae, (p[row.model] - p.human_log).abs().mean(), "Subsample MAE")
            for row in contrasts[(contrasts.dataset == ds) & (contrasts.draw == draw)].itertuples():
                err = (p[row.candidate] - p.human_log).abs() - (p[row.reference] - p.human_log).abs()
                close(row.delta_mae, err.mean(), "Matched subsample delta")
    for row in summary.itertuples():
        delta = contrasts[(contrasts.dataset == row.dataset) & (contrasts.candidate == row.candidate)
                          & (contrasts.reference == row.reference)].delta_mae
        require(len(delta) == row.draws == 10 and row.n_lower_mae == (delta < 0).sum()
                and row.n_higher_mae == (delta > 0).sum() and row.n_ties == (delta == 0).sum(),
                "Training sensitivity direction counts")
        close([row.min_delta_mae, row.median_delta_mae, row.max_delta_mae],
              [delta.min(), delta.median(), delta.max()], "Training sensitivity range")
    print("Verified 42,700 predictions, 140 MAEs, 120 paired contrasts and 20 sampled training rosters.")


def check(training_output, include_kumar_structures=False):
    pools = native()
    check_external(pools)
    check_kumar()
    if include_kumar_structures:
        check_kumar_structures(pools)
    check_assay(pools)
    check_proxy(pools)
    check_training(pools, training_output)
    print("All revision checks passed.", flush=True)


def check_kumar():
    path = HERE / "kumar_fallback/crosscheck_predictions.csv"
    data = table(path, ["source", "model", "paper_id"])
    require(len(data) == 52 and data.codename.nunique() == 13, "Kumar Table 3 cross-check size")
    for source in SOURCES:
        pars = json.loads((ROOT / "models" / source / "runtime.json").read_text(encoding="utf-8"))
        for model in ("mouse_linear", "median_offset"):
            g = data[(data.source == source) & (data.model == model)]
            require(len(g) == 13 and np.all(g[["human_uL_min_mg", "mouse_uL_min_mg"]] > 0),
                    "Kumar Table 3 positive native values")
            x = np.log10(g.mouse_uL_min_mg) + (np.log10(3.915) if source == "expansion" else 0.)
            ypred = (x * pars["mouse_linear_slope"] + pars["mouse_linear_intercept"]
                     if model == "mouse_linear" else x + pars["median_offset"])
            ypred -= np.log10(1.17) if source == "expansion" else 0.
            close(g.prediction_log10, ypred, "Kumar source calibration and unit conversion")
            close(g.absolute_error, np.abs(ypred - np.log10(g.human_uL_min_mg)), "Kumar absolute log error")
    print("Verified 13 Kumar Table 3 pairs with both source-specific mouse-only models.")


def check_kumar_structures(pools):
    folder = HERE / "kumar"
    paired = table(folder / "verified_input.csv", ["row_id"]).set_index("row_id")
    metrics = table(folder / "metrics.csv", ["source", "model"])
    overlap = table(folder / "identity_overlap.csv", ["other"])
    require(len(paired) == paired.connectivity.nunique() == 4 and len(metrics) == 14 and
            len(overlap) == 4 and overlap.n_overlapping.eq(0).all(), "Kumar four-compound identity audit")
    known = set().union(*(set(x[0].connectivity) for x in pools.values()))
    for filename in ["evaluation/primary_audit/rsc_verified_input.csv", "extension/external/verified_input.csv"]:
        known.update(pd.read_csv(ROOT / filename).connectivity)
    require(known.isdisjoint(paired.connectivity), "Kumar structures overlap another population")
    full = table(HERE / "kumar_fallback/crosscheck_predictions.csv", ["source", "model", "paper_id"])
    primary = full.query("source == 'asap' and model == 'mouse_linear'").set_index("codename")
    for column in ["human_uL_min_mg", "mouse_uL_min_mg"]:
        close(paired[column], primary.loc[paired.codename, column], "Kumar four/13 assay value alignment")
    for source in SOURCES:
        p = table(folder / f"{source}_predictions.csv", ["row_id", "model"])
        m = metrics[metrics.source == source]
        require(set(m.model) == MODELS and m.n.eq(4).all() and len(p) == 28, "Kumar prediction matrix")
        for row in m.itertuples():
            g = p[p.model == row.model].set_index("row_id")
            require(set(g.index) == set(paired.index) and np.isfinite(g.prediction).all(), "Kumar predictions")
            err = g.prediction - paired.loc[g.index, "human_log"]
            close(row.mae, err.abs().mean(), "Kumar four-compound MAE")
            close(row.within_twofold, (err.abs() <= np.log10(2.)).mean(), "Kumar four-compound twofold")
    print("Verified four reconstructed Kumar structures across two source suites and seven models.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="check", choices=("all", *STAGES, "kumar-structures"))
    parser.add_argument("--dry-run", action="store_true", help="Show ordered commands without reading result data")
    parser.add_argument("--training-output", type=Path, default=HERE / "training/results",
                        help="Training result directory. Select an empty directory for a full refit.")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Device for the graph subsample refits")
    parser.add_argument("--include-kumar-structures", action="store_true",
                        help="Add the four-structure exploratory Kumar sensitivity to all/check.")
    args = parser.parse_args()
    args.training_output = args.training_output.resolve()
    training_args = ["--output", str(args.training_output)]
    device_args = ["--device", args.device] if args.device else []
    commands = {
        "external": [["external/run_validation.py"]],
        "qc": [["qc/verify_wuitschik.py"]],
        "kumar": [["kumar_fallback/check_table3.py"]],
        "kumar-structures": [["kumar/run_kumar.py"]],
        "assay": [["assay_audit/run_audit.py"], ["assay_audit/censor_replay.py"], ["assay_audit/alternative_orders.py"]],
        "proxy": [["proxy/fit_proxy.py", "--jobs", "4"], ["proxy/summarize.py"]],
        "training": [["training/run.py", *training_args, *device_args], ["training/forest.py", *training_args],
                     ["training/verify.py", *training_args]],
    }
    order = [*STAGES[:-1], "kumar-structures", "check"] if args.include_kumar_structures else STAGES
    for stage in order if args.stage == "all" else [args.stage]:
        if stage == "check":
            if args.dry_run:
                print(f"Verify numeric revision tables and compound rosters (training: {args.training_output}).")
            else:
                check(args.training_output, args.include_kumar_structures)
        else:
            for rel, *params in commands[stage]:
                path = HERE / rel
                if not path.is_file():
                    raise FileNotFoundError(path)
                call = [sys.executable, str(path), *params]
                print(subprocess.list2cmdline(call), flush=True)
                if not args.dry_run:
                    subprocess.run(call, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
