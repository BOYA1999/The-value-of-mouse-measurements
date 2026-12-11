"""Compare deployment rules in each source's complete exact-positive human test set."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "models"))
from fit import features  # Share the exact chiral Morgan and scaled descriptor calculation.
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

CONFIG = {"asap": "asap_input.csv", "expansion": "analysis_input.csv"}
SEEDS = [17, 41, 79]
BOOTSTRAPS = 5000
BOOT_SEED = 20261129
TWO_FOLD = np.log10(2.0)


def get_frames(source):
    df = pd.read_csv(STUDY / CONFIG[source], dtype={"row_id": str})
    exact = df.human_relation.eq("eq") & np.isfinite(df.human_log)
    train = df[df.split.eq("train") & exact].copy()
    test = df[df.split.eq("test") & exact].copy()
    if not set(train.connectivity).isdisjoint(test.connectivity):
        raise ValueError(f"Duplicate test connectivity in {source} training cohort")
    if test.row_id.duplicated().any() or train.row_id.duplicated().any():
        raise ValueError(f"Unresolved repeat row_id in {source}")
    return train, test


def feature_matrix(smiles):
    matrix = []
    for value in smiles:
        _, _, _, descriptors, fingerprint = features(value)
        matrix.append(np.concatenate((fingerprint, descriptors)))
    return np.asarray(matrix, dtype=np.float32)


def fit_structure(source, jobs):
    train, test = get_frames(source)
    x_train = feature_matrix(train.smiles)
    x_test = feature_matrix(test.smiles)
    results = test[["dataset", "row_id", "structure_key", "scaffold", "human_log", "mouse_relation"]].copy()
    for seed in SEEDS:
        forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=.5,
                                       n_jobs=jobs, random_state=seed)
        forest.fit(x_train, train.human_log)
        results[f"seed_{seed}"] = forest.predict(x_test)
        print(f"Finished {source} all-human forest, seed={seed}", flush=True)
    results["all_human_structure"] = results[[f"seed_{seed}" for seed in SEEDS]].mean(axis=1)
    results.to_csv(HERE / f"{source}_human_forest.csv", index=False)


def score(source):
    train, test = get_frames(source)
    path = STUDY / "models" / source / "predictions.csv"
    if not path.exists():
        path = path.with_name("predictions.partial.csv")
    paired = pd.read_csv(path, dtype={"row_id": str})
    paired = paired[paired.model.isin(["rf_mouse", "rf_structure"]) & paired.split.eq("test")]
    if paired.duplicated(["row_id", "model", "seed"]).any():
        raise ValueError(f"{source} duplicate paired-model predictions")
    counts = paired.groupby(["row_id", "model"]).seed.agg(lambda seeds: set(seeds) == set(SEEDS))
    if not counts.all():
        raise ValueError(f"Incomplete {source} random-forest predictions")
    paired = paired.pivot_table(index="row_id", columns="model", values="prediction", aggfunc="mean")
    data = pd.read_csv(HERE / f"{source}_human_forest.csv", dtype={"row_id": str}).join(
        paired, on="row_id", validate="one_to_one")
    if data.rf_structure.isna().any() or not set(data.row_id) == set(test.row_id):
        raise ValueError("Coverage mismatch")
    measured = data.mouse_relation.eq("eq")
    if not measured.equals(data.rf_mouse.notna()):
        raise ValueError("Mouse observation and conditional prediction coverage disagree")
    data["assisted_with_fallback"] = data.rf_mouse.where(measured, data.all_human_structure)
    data.to_csv(HERE / f"{source}_deployment_predictions.csv", index=False)
    train_pairs = train.mouse_relation.eq("eq") & np.isfinite(train.mouse_log)
    audit = {"train_known_human": len(train), "train_both_quantified": int(train_pairs.sum()),
             "test_known_human": len(data), "test_both_quantified": int(measured.sum()),
             "input_sha256": hashlib.sha256((STUDY / CONFIG[source]).read_bytes()).hexdigest()}
    metrics, contrasts = [], []
    for stratum, section in [("all_known_human", data), ("mouse_available", data[measured]),
                             ("mouse_unavailable", data[~measured])]:
        cols = ["all_human_structure", "rf_structure", "assisted_with_fallback"]
        if not len(section):
            continue
        ref = section.human_log.to_numpy()
        absolute = np.abs(section[cols].to_numpy() - ref[:, None])
        within = (absolute <= TWO_FOLD).astype(float)
        groups, labels = pd.factorize(section.scaffold.fillna("__acyclic__"), sort=True)
        by_size = np.bincount(groups)
        mae_by_group = np.column_stack([np.bincount(groups, weights=a) for a in absolute.T])
        within_by_group = np.column_stack([np.bincount(groups, weights=a) for a in within.T])
        rng = np.random.default_rng(BOOT_SEED)
        counts = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=BOOTSTRAPS)
        denominator = (counts @ by_size)[:, None]
        mae_boot = counts @ mae_by_group / denominator
        within_boot = counts @ within_by_group / denominator
        for j, name in enumerate(cols):
            metrics.append({"source":source, "stratum":stratum, "model":name,
                            "n":len(section), "scaffolds":len(labels),
                            "mae":absolute[:, j].mean(), "within_twofold":within[:, j].mean()})
        for j, k in [(2, 0), (2, 1), (0, 1)]:
            for metric, obs, distribution in [("mae", absolute, mae_boot), ("within_twofold", within, within_boot)]:
                delta = obs[:, j] - obs[:, k]
                ci = np.quantile(distribution[:, j] - distribution[:, k], [.025, .975])
                contrasts.append({"source":source, "stratum":stratum, "candidate":cols[j],
                                  "reference":cols[k], "metric":metric, "candidate_minus_reference":delta.mean(),
                                  "ci_lower":ci[0], "ci_upper":ci[1], "n":len(section), "scaffolds":len(labels)})
    return metrics, contrasts, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["fit", "score", "both"], default="both")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.stage in ("fit", "both"):
        for source in CONFIG:
            fit_structure(source, args.jobs)
    if args.stage in ("score", "both"):
        metrics, contrasts, audit = [], [], {}
        for source in CONFIG:
            subset, differences, audit[source] = score(source)
            metrics.extend(subset)
            contrasts.extend(differences)
        pd.DataFrame(metrics).to_csv(HERE / "metrics.csv", index=False)
        pd.DataFrame(contrasts).to_csv(HERE / "contrasts.csv", index=False)
        audit["bootstrap"] = dict(draws=BOOTSTRAPS, seed=BOOT_SEED, cluster="Murcko scaffold")
        (HERE / "coverage.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
