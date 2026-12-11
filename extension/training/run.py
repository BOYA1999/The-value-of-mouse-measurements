"""Retrain paired clearance predictors after matched training-scaffold subsampling."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import numpy as np
import pandas as pd
import rdkit
import sklearn
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY / "models"))
sys.path.insert(0, str(STUDY / "foundation"))
import fit
from evaluate import matrices, readout

MODEL_SEED = 17
DRAW_SEEDS = range(20261130, 20261140)
SOURCES = {"asap": "asap_input.csv", "expansion": "analysis_input.csv"}
MODES = ["gnn_structure", "gnn_mouse_direct"]
RIDGES = ["foundation_structure", "foundation_mouse"]
MODELS = [*MODES, *RIDGES, "mouse_linear"]
PAIRS = [(MODES[1], MODES[0]), (RIDGES[1], RIDGES[0]),
         (MODES[1], "mouse_linear"), (RIDGES[1], "mouse_linear")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def budgets(source):
    """Recover epoch choices with the original early-stopping tolerance."""
    result = {}
    for mode in MODES:
        path = STUDY / "models" / source / "weights" / f"{mode}_{MODEL_SEED}_validation.csv"
        best = np.inf
        for row in pd.read_csv(path).itertuples():
            if row.validation_mae < best - 1e-6:
                best = row.validation_mae
                result[mode] = int(row.epoch)
    alpha = pd.read_csv(STUDY / "foundation" / "alpha_selection.csv")
    for model in RIDGES:
        match = alpha[(alpha.dataset == source) & (alpha.model == model) & alpha.selected]
        if len(match) != 1:
            raise ValueError("Expect one selected ridge penalty per dataset-model")
        result[model] = float(match.iloc[0].alpha)
    return result


def analyze(source, args, lookup, embeddings, device):
    original = pd.read_csv(STUDY / SOURCES[source])
    exact = ((original.human_relation == "eq") & (original.mouse_relation == "eq")
             & np.isfinite(original.human_log) & np.isfinite(original.mouse_log))
    df = original.loc[exact].copy().reset_index(drop=True)
    df["embedding_id"] = df.smiles.map(lookup)
    df["scaffold"] = df.scaffold.fillna("__acyclic__")
    train = df[df.split == "train"].copy()
    test = df[df.split == "test"].copy()
    if (set(train.connectivity) & set(test.connectivity) or not df.row_id.is_unique
            or df.embedding_id.isna().any() or len(train) + len(test) != len(df)):
        raise ValueError("Invalid cohort, embedding alignment or train/test identity overlap")
    groups = np.array(sorted(set(train.scaffold)))
    keep_n = max(1, int(np.floor(0.8 * len(groups))))
    budget = budgets(source)
    conf = {"source": source, "epochs_or_alpha": budget, "subsample_seeds": list(DRAW_SEEDS),
            "model_seed": MODEL_SEED, "batch_size": 96, "eligible_train_compounds": len(train),
            "eligible_train_groups": len(groups), "sampled_groups_per_draw": keep_n,
            "fixed_test_compounds": len(test), "fixed_test_groups": int(test.scaffold.nunique()),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "rdkit": rdkit.__version__, "numpy": np.__version__, "torch": torch.__version__,
            "device": str(device), "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
            "threads": args.threads, "input_sha256": digest(STUDY / SOURCES[source]),
            "fit_sha256": digest(STUDY / "models" / "fit.py"),
            "readout_sha256": digest(STUDY / "foundation" / "evaluate.py"),
            "embedding_sha256": digest(STUDY / "foundation" / "embeddings.npy"),
            "embedding_index_sha256": digest(STUDY / "foundation" / "embedding_index.csv"),
            "analysis_sha256": digest(Path(__file__))}
    out = args.output / source
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != conf:
        raise ValueError("Inputs, software or settings changed. Specify a fresh output directory.")
    json_write(manifest, conf)
    graphs = {i: fit.features(s) for i, s in df.smiles.items()}
    test_indices = test.index.to_numpy()
    test_batches = [(ids, fit.pack(graphs, ids, device)) for ids in fit.chunks(test_indices, 96)]
    human = np.full(len(df), np.nan)
    human[train.index] = train.human_log.to_numpy()
    mouse = df.mouse_log.to_numpy()
    metric_records, contrast_records, selected_rows, prediction_rows = [], [], [], []
    for draw, draw_seed in enumerate(DRAW_SEEDS, 1):
        rng = np.random.default_rng(draw_seed)
        selected_groups = rng.choice(groups, size=keep_n, replace=False)
        selected = train[train.scaffold.isin(selected_groups)]
        tid = selected.index.to_numpy()
        if selected.scaffold.nunique() != keep_n or len(set(tid) & set(test_indices)):
            raise ValueError("Invalid group subsample")
        ids_out = selected[["row_id", "scaffold"]].assign(dataset=source, draw=draw, draw_seed=draw_seed)
        selected_rows.append(ids_out)
        pred_file = out / f"predictions_draw_{draw:02d}.csv"
        if pred_file.exists():
            pred = pd.read_csv(pred_file)
        else:
            start = time.monotonic()
            pred = test[["dataset", "row_id", "scaffold", "human_log", "mouse_log"]].copy()
            pred["draw"], pred["draw_seed"] = draw, draw_seed
            lin = LinearRegression().fit(selected[["mouse_log"]], selected.human_log)
            pred["mouse_linear"] = lin.predict(test[["mouse_log"]])
            for model in RIDGES:
                pred[model] = readout(matrices(selected, test, embeddings, model == "foundation_mouse"),
                                      budget[model])
            for mode in MODES:
                model, stats, _, _ = fit.fit_net(mode, MODEL_SEED, graphs, tid, np.array([], dtype=int),
                                                human, mouse, device, budget[mode], 96)
                pred[mode] = fit.neural_predict(model, mode, stats, test_batches, mouse, device)
            fit.put(pred, pred_file)
            print(f"{source} draw={draw} n_train={len(tid)} elapsed={time.monotonic() - start:.1f}s", flush=True)
        if (pred.row_id.tolist() != test.row_id.tolist() or not pred.draw.eq(draw).all()
                or not pred.draw_seed.eq(draw_seed).all() or not np.isfinite(pred[MODELS]).all().all()):
            raise ValueError("Prediction verification failed")
        prediction_rows.append(pred)
        base = dict(dataset=source, draw=draw, draw_seed=draw_seed, n_train=len(tid), n_test=len(test),
                    n_train_scaffolds=keep_n, n_test_scaffolds=test.scaffold.nunique())
        mae = {}
        for name in MODELS:
            errors = pred[name].to_numpy() - test.human_log.to_numpy()
            mae[name] = np.mean(np.abs(errors))
            metric_records.append(dict(**base, model=name, mae=mae[name], rmse=np.sqrt(np.mean(errors**2)),
                                       within_twofold=np.mean(np.abs(errors) <= np.log10(2))))
        for candidate, reference in PAIRS:
            contrast_records.append(dict(**base, candidate=candidate, reference=reference,
                                         delta_mae=mae[candidate] - mae[reference]))
    return pd.DataFrame(metric_records), pd.DataFrame(contrast_records), pd.concat(selected_rows), pd.concat(prediction_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    lookup = pd.read_csv(STUDY / "foundation" / "embedding_index.csv").set_index("smiles").embedding_id
    emb = np.load(STUDY / "foundation" / "embeddings.npy", allow_pickle=False).astype(float)
    with threadpool_limits(limits=args.threads):
        frames = [analyze(source, args, lookup, emb, torch.device(args.device)) for source in SOURCES]
    metrics, contrasts, assignments, predictions = [pd.concat(x, ignore_index=True) for x in zip(*frames)]
    # Store compact tables together and avoid duplicating per-draw prediction records.
    cols = ["dataset", "draw", "draw_seed", "row_id", "scaffold"]
    assignments[cols].to_csv(args.output / "selected_training_ids.csv.gz", index=False,
                              compression={"method": "gzip", "mtime": 0})
    if predictions.duplicated(["dataset", "draw", "row_id"]).any():
        raise ValueError("Duplicate dataset/draw/test identity")
    fit.put(metrics, args.output / "model_metrics.csv")
    fit.put(contrasts, args.output / "paired_mae_contrasts.csv")
    summary = []
    for (source, candidate, reference), part in contrasts.groupby(["dataset", "candidate", "reference"]):
        d = part.delta_mae
        if len(d) != 10 or not np.isfinite(d).all():
            raise ValueError("Missing draw or nonfinite result")
        summary.append(dict(dataset=source, candidate=candidate, reference=reference,
                            draws=len(d), n_negative=int((d < 0).sum()), n_zero=int((d == 0).sum()),
                            n_positive=int((d > 0).sum()), median=d.median(), min=d.min(), max=d.max(),
                            q25=d.quantile(.25), q75=d.quantile(.75),
                            n_train_min=part.n_train.min(), n_train_max=part.n_train.max()))
    fit.put(pd.DataFrame(summary), args.output / "sensitivity_summary.csv")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
