"""Independently verify scaffold selections, model joins, and the mouse-only baseline. Build combined result tables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
MODELS = ["gnn_structure", "gnn_mouse_direct", "foundation_structure", "foundation_mouse",
          "rf_structure", "rf_mouse", "mouse_linear"]
PAIRS = [("gnn_mouse_direct", "gnn_structure"), ("foundation_mouse", "foundation_structure"),
         ("rf_mouse", "rf_structure")]
PAIRS += [(a, "mouse_linear") for a, _ in PAIRS]


def require(assertion, reason):
    if not assertion:
        raise ValueError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    path = parser.parse_args().output
    assignments = pd.read_csv(path / "selected_training_ids.csv.gz", keep_default_na=False)
    original_metrics = pd.read_csv(path / "model_metrics.csv").set_index(["dataset", "draw", "model"])
    metrics, contrasts, predictions = [], [], []
    unique_draws = {}
    for source, filename in [("asap", "asap_input.csv"), ("expansion", "analysis_input.csv")]:
        inp = pd.read_csv(STUDY / filename)
        mask = inp.human_relation.eq("eq") & inp.mouse_relation.eq("eq") & np.isfinite(inp[["human_log", "mouse_log"]]).all(axis=1)
        t, h = inp.loc[mask & inp.split.eq("train")].copy(), inp.loc[mask & inp.split.eq("test")].copy()
        t.scaffold = t.scaffold.fillna("__acyclic__")
        require(not set(t.connectivity) & set(h.connectivity), "Training and test connectivity overlap")
        train_groups = sorted(set(t.scaffold))
        selected_fingerprints = set()
        for draw in range(1, 11):
            subset = assignments[(assignments.dataset == source) & (assignments.draw == draw)]
            seed = 20261129 + draw
            require(subset.draw_seed.eq(seed).all() and subset.row_id.is_unique, "Invalid draw IDs")
            expected_scaffolds = set(np.random.default_rng(seed).choice(train_groups, size=int(.8 * len(train_groups)),
                                                                        replace=False))
            require(expected_scaffolds == set(subset.scaffold), "Unexpected training scaffolds")
            selected = t[t.scaffold.isin(expected_scaffolds)]
            require(selected.row_id.tolist() == subset.row_id.tolist(), "Training groups incomplete or duplicates")
            sig = hashlib.sha256("\n".join(selected.row_id).encode()).hexdigest()
            selected_fingerprints.add(sig)
            pred = pd.read_csv(path / source / f"predictions_draw_{draw:02d}.csv")
            rf = pd.read_csv(path / source / f"forest_draw_{draw:02d}.csv")
            require(pred.row_id.tolist() == h.row_id.tolist() == rf.row_id.tolist(), "Unequal test cohorts")
            require(rf.train_ids_sha256.eq(sig).all(), "Forest trained on different compounds")
            require((pred.dataset == source).all() and (rf.dataset == source).all()
                    and pred.draw.eq(draw).all() and rf.draw.eq(draw).all()
                    and pred.draw_seed.eq(seed).all() and rf.draw_seed.eq(seed).all(), "Invalid source or draw")
            require(np.allclose(pred.human_log, h.human_log, atol=1e-12, rtol=0)
                    and np.allclose(rf.human_log, h.human_log, atol=1e-12, rtol=0), "Differing target values")
            design = np.stack([np.ones(len(selected)), selected.mouse_log], axis=1)
            b0, b1 = np.linalg.lstsq(design, selected.human_log, rcond=None)[0]
            require(np.allclose(pred.mouse_linear, b0 + b1 * h.mouse_log, atol=1e-10, rtol=0),
                    "Mouse-only fits disagree with independent least-squares calculation")
            pred["rf_structure"], pred["rf_mouse"] = rf.rf_structure, rf.rf_mouse
            predictions.append(pred)
            require(np.isfinite(pred[MODELS]).all().all(), "Invalid predictions")
            key = dict(dataset=source, draw=draw, draw_seed=seed, n_train=len(selected), n_test=len(h),
                       n_train_scaffolds=len(expected_scaffolds))
            maes = {}
            for model in MODELS:
                err = pred[model].to_numpy() - h.human_log.to_numpy()
                mae = np.abs(err).mean()
                maes[model] = mae
                if model not in ["rf_structure", "rf_mouse"]:
                    require(abs(original_metrics.loc[(source, draw, model), "mae"] - mae) <= 1e-7,
                            "Recomputed MAE failed to match")
                metrics.append(dict(**key, model=model, mae=mae, rmse=np.sqrt(np.mean(err**2)),
                                    within_twofold=np.mean(np.abs(err) <= np.log10(2.))))
            for candidate, reference in PAIRS:
                contrasts.append(dict(**key, candidate=candidate, reference=reference,
                                      delta_mae=maes[candidate] - maes[reference]))
        unique_draws[source] = len(selected_fingerprints)
        require(unique_draws[source] == 10, "Duplicate training subsamples")
    pd.DataFrame(metrics).to_csv(path / "combined_model_metrics.csv", index=False)
    c = pd.DataFrame(contrasts)
    c.to_csv(path / "combined_paired_mae_contrasts.csv", index=False)
    summary = c.groupby(["dataset", "candidate", "reference"], sort=False).agg(
        draws=("delta_mae", "size"), n_lower_mae=("delta_mae", lambda x: int((x < 0).sum())),
        n_higher_mae=("delta_mae", lambda x: int((x > 0).sum())),
        n_ties=("delta_mae", lambda x: int((x == 0).sum())), median_delta_mae=("delta_mae", "median"),
        min_delta_mae=("delta_mae", "min"), max_delta_mae=("delta_mae", "max"),
        q25_delta_mae=("delta_mae", lambda x: x.quantile(.25)),
        q75_delta_mae=("delta_mae", lambda x: x.quantile(.75)),
        min_n_train=("n_train", "min"), max_n_train=("n_train", "max"),
        train_scaffolds=("n_train_scaffolds", "first"), n_test=("n_test", "first")).reset_index()
    summary.to_csv(path / "combined_sensitivity_summary.csv", index=False)
    records = pd.concat(predictions, ignore_index=True)
    require(len(records) == 6100, "Unexpected compound-draw count")
    records.to_csv(path / "heldout_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    check = dict(unique_training_samples_per_source=unique_draws, draws_per_source=10,
                 compound_draws=len(records), model_predictions=len(records) * len(MODELS),
                 training_memberships=len(assignments), paired_contrasts=len(c), accepted=True)
    (path / "verification.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
