"""Companion forest comparisons for exactly the same training-scaffold perturbations."""
import argparse
import time
from pathlib import Path

from run import DRAW_SEEDS, HERE, MODEL_SEED, SOURCES, STUDY, digest, fit, json_write
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for source, filename in SOURCES.items():
        out = args.output / source
        out.mkdir(exist_ok=True, parents=True)
        raw = pd.read_csv(STUDY / filename)
        exact = ((raw.human_relation == "eq") & (raw.mouse_relation == "eq")
                 & np.isfinite(raw.human_log) & np.isfinite(raw.mouse_log))
        df = raw[exact].copy().reset_index(drop=True)
        df["scaffold"] = df.scaffold.fillna("__acyclic__")
        train, test = df[df.split == "train"], df[df.split == "test"]
        groups = np.array(sorted(set(train.scaffold)))
        feat = [fit.features(s) for s in df.smiles]
        structure = np.stack([np.concatenate((g[4], g[3])) for g in feat])
        assisted = np.column_stack((structure, df.mouse_log))
        setup = dict(input_sha256=digest(STUDY / filename), code_sha256=digest(Path(__file__)),
                     fit_sha256=digest(STUDY / "models" / "fit.py"), model_seed=MODEL_SEED,
                     n_estimators=300, min_samples_leaf=2, max_features=0.5, sklearn=sklearn.__version__,
                     draw_seeds=list(DRAW_SEEDS))
        manifest = out / "forest_manifest.json"
        if manifest.exists():
            import json
            if json.loads(manifest.read_text()) != setup:
                raise ValueError("Forest inputs or settings changed. Use a new output directory.")
        json_write(manifest, setup)
        for draw, seed in enumerate(DRAW_SEEDS, 1):
            pred_path = out / f"forest_draw_{draw:02d}.csv"
            if pred_path.exists():
                continue
            t0 = time.monotonic()
            selected = np.random.default_rng(seed).choice(groups, int(np.floor(.8 * len(groups))), replace=False)
            sampled = train[train.scaffold.isin(selected)]
            import hashlib
            ids_hash = hashlib.sha256("\n".join(sampled.row_id).encode()).hexdigest()
            pred = test[["dataset", "row_id", "human_log"]].assign(draw=draw, draw_seed=seed,
                                                                  train_ids_sha256=ids_hash)
            for name, x in [("rf_structure", structure), ("rf_mouse", assisted)]:
                reg = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=.5,
                                            random_state=MODEL_SEED, n_jobs=args.threads)
                reg.fit(x[sampled.index], sampled.human_log)
                pred[name] = reg.predict(x[test.index])
            fit.put(pred, pred_path)
            print(f"forest {source} draw {draw}: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
