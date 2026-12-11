"""Scaffold-cross-fitted mouse clearance proxy, with native human-clearance comparators."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from models.fit import GraphRegressor, chunks, features, neural_predict, pack
import numpy as np
import pandas as pd
import rdkit
import sklearn
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from evaluation.evaluate import exact_pair


SOURCES = {"expansion": ("analysis_input.csv", "https://doi.org/10.5281/zenodo.21504733"),
           "asap": ("asap_input.csv", "https://doi.org/10.5281/zenodo.15582067")}
SEEDS = [17, 41, 79]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forest(seed, jobs):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                 n_jobs=jobs, random_state=seed)


def fit_campaign(name, jobs):
    run_dir = HERE / name
    run_dir.mkdir(exist_ok=True)
    start = time.monotonic()
    src, doi = SOURCES[name]
    native = ROOT / "models" / name
    data = pd.read_csv(ROOT / src, dtype={"row_id": str, "structure_key": str, "scaffold": str})
    data = data.loc[exact_pair(data)].copy()
    train = data[data.split.eq("train")].reset_index(drop=True)
    test = data[data.split.eq("test")].reset_index(drop=True)
    assert train.structure_key.is_unique and test.structure_key.is_unique
    assert set(train.structure_key).isdisjoint(test.structure_key)
    assert set(train.row_id).isdisjoint(test.row_id)
    config = json.loads((native / "runtime.json").read_text(encoding="utf-8"))
    train_cols = ["dataset", "row_id", "structure_key", "smiles", "scaffold", "human_log", "mouse_log"]
    digest = hashlib.sha256(train[train_cols].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    assert config["config"]["training_sha256"] == digest
    assert config["config"]["seeds"] == SEEDS and config["config"]["trees"] == 300
    cached = pd.read_csv(native / "predictions.csv", dtype={"row_id": str})
    cached = cached.loc[cached.split.eq("test") & cached.row_id.isin(test.row_id) &
                        cached.model.isin(["rf_structure", "rf_mouse", "gnn_mouse_direct"])]
    test_keys = test[["row_id", "structure_key", "human_log", "mouse_log"]]
    native_keys = cached[test_keys.columns].drop_duplicates().set_index("row_id").loc[test.row_id]
    assert native_keys.structure_key.tolist() == test.structure_key.tolist()
    assert np.allclose(native_keys[["human_log", "mouse_log"]], test[["human_log", "mouse_log"]])
    native_preds = cached.pivot(index="row_id", columns=["model", "seed"], values="prediction").loc[test.row_id]
    assert np.isfinite(native_preds).all().all() and native_preds.shape == (len(test), 9)
    groups = train.scaffold.fillna("__acyclic__").to_numpy()

    def structure_matrix(molecules):
        return np.stack([np.concatenate([g[4], g[3]]) for g in molecules])

    train_graphs = [features(s) for s in train.smiles]
    x_train = structure_matrix(train_graphs)
    del train_graphs
    test_graphs = [features(s) for s in test.smiles]
    x_test = structure_matrix(test_graphs)
    cpu = torch.device("cpu")
    batches = [(ids, pack(test_graphs, ids, cpu)) for ids in chunks(np.arange(len(test)), 96)]
    y_train = train.human_log.to_numpy()
    m_train = train.mouse_log.to_numpy()
    manifest = dict(dataset=name, raw_dataset_doi=doi, source_input=src, input_sha256=checksum(ROOT / src),
                    exact_train_pairs=len(train), exact_test_pairs=len(test), seeds=SEEDS,
                    native_training_sha256=digest, native_run_signature=config["signature"],
                    native_predictions_sha256=checksum(native / "predictions.csv"),
                    reference_model_code_sha256=checksum(ROOT / "models" / "fit.py"),
                    extension_code_sha256=checksum(Path(__file__)), python=platform.python_version(),
                    sklearn=sklearn.__version__, torch=torch.__version__, rdkit=rdkit.__version__,
                    numpy=np.__version__, pandas=pd.__version__, forest=forest(SEEDS[0],jobs).get_params(),
                    fold_count=5, group_key="scaffold", n_train_scaffolds=len(np.unique(groups)),
                    n_test_scaffolds=test.scaffold.fillna("__acyclic__").nunique(), diagnostic_weights={})
    print(f"{name} exact train {len(train)}, test {len(test)}, structures ready", flush=True)
    for seed in SEEDS:
        splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        val_folds = np.full(len(train), -1)
        m_oof = np.full(len(train), np.nan)
        for fold, (subtrain, valid) in enumerate(splitter.split(x_train, groups=groups)):
            assert set(groups[subtrain]).isdisjoint(groups[valid]) and (val_folds[valid] == -1).all()
            proxy = forest(seed, jobs).fit(x_train[subtrain], m_train[subtrain])
            m_oof[valid] = proxy.predict(x_train[valid])
            val_folds[valid] = fold
            print(f"{name} seed {seed} fold {fold + 1}/5 complete, {time.monotonic()-start:.0f}s", flush=True)
        assert np.isfinite(m_oof).all() and (val_folds >= 0).all()
        assignments = train[["dataset","row_id","structure_key","scaffold","mouse_log"]].copy()
        assignments["seed"], assignments["oof_fold"], assignments["mouse_oof"] = seed, val_folds, m_oof
        assignments.to_csv(run_dir / f"folds_{seed}.csv",index=False)
        # All test mouse features are generated from labeled historical training structures only.
        m_proxy = forest(seed, jobs).fit(x_train, m_train).predict(x_test)
        stack = forest(seed, jobs).fit(np.column_stack([x_train, m_oof]), y_train)
        predictions = test[["dataset","row_id","structure_key","scaffold","human_log","mouse_log"]].copy()
        predictions["seed"] = seed
        predictions["rf_mouse_proxy"] = m_proxy
        predictions["rf_human_stacked"] = stack.predict(np.column_stack([x_test, m_proxy]))
        for model in ["rf_structure","rf_mouse","gnn_mouse_direct"]:
            predictions[model] = native_preds[model, seed].to_numpy()
        # Negative-control inference experiment in the fixed measured-mouse GNN.
        ck_path = native / "weights" / f"gnn_mouse_direct_{seed}.pt"
        ck = torch.load(ck_path, map_location=cpu, weights_only=True)
        net = GraphRegressor()
        net.load_state_dict(ck["state"])
        fixed = neural_predict(net, "gnn_mouse_direct", ck["stats"], batches, m_proxy, cpu)
        predictions["gnn_mouse_direct_proxy_substituted"] = fixed
        replay = neural_predict(net,"gnn_mouse_direct",ck["stats"],batches,test.mouse_log.to_numpy(),cpu)
        assert np.allclose(replay, predictions.gnn_mouse_direct, atol=2e-5, rtol=2e-5)
        manifest["diagnostic_weights"][str(seed)] = dict(sha256=checksum(ck_path),
                max_abs_replay_difference=float(np.max(np.abs(replay - predictions.gnn_mouse_direct))))
        predictions.to_csv(run_dir / f"predictions_{seed}.csv", index=False)
        print(f"{name} seed {seed} complete, {time.monotonic()-start:.0f}s", flush=True)
    manifest["elapsed_seconds"] = round(time.monotonic()-start, 1)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=SOURCES, default=["asap","expansion"])
    p.add_argument("--jobs", type=int, choices=[1,2,3,4], default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        fit_campaign(dataset, args.jobs)
