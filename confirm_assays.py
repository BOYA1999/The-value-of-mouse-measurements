"""Test whether model disagreement can prioritize human assay confirmation."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BUDGETS = (0.10, 0.25, 0.50)
SEED = 20261129

def top_fraction(scores, k):
    threshold = np.partition(scores, len(scores)-k)[len(scores)-k]
    ties = scores == threshold
    selected = (scores > threshold).astype(float)
    selected[ties] = (k - selected.sum()) / ties.sum()
    return selected

def performance(errors, scores, budget):
    n = len(errors)
    k = int(np.ceil(n * budget))
    share = k / n
    selected = top_fraction(scores, k)
    oracle = top_fraction(errors, k)
    remaining = np.mean((1 - selected) * errors)
    random = (1 - share) * errors.mean()
    large = errors > np.log10(3)
    recall = (selected * large).sum()/large.sum() if large.sum() else np.nan
    return np.array([remaining, random, random - remaining, np.mean((1-oracle)*errors), recall, recall - share])

def summarize(dataset):
    df = pd.read_csv(ROOT/"evaluation"/dataset/"compound_results.csv")
    scores = (df.gnn_structure - df.mouse_linear).abs().to_numpy()
    errors = (df.gnn_mouse_direct - df.human_log).abs().to_numpy()
    groups = list(df.groupby("scaffold",sort=True).indices.values())
    rng = np.random.default_rng(SEED)
    observed = np.array([performance(errors, scores, b) for b in BUDGETS])
    draws = np.empty((5000, len(BUDGETS), observed.shape[1]))
    for iteration in range(len(draws)):
        chosen = rng.integers(len(groups), size=len(groups))
        ids = np.concatenate([groups[g] for g in chosen])
        for i,b in enumerate(BUDGETS):
            draws[iteration,i] = performance(errors[ids], scores[ids], b)
    bounds = np.nanquantile(draws, [0.025,0.975], axis=0)
    metrics = ["remaining_error_per_initial_molecule","random_remaining_error","improvement_over_random","oracle_remaining_error","large_error_recall","large_error_recall_minus_random"]
    rows = []
    for i,b in enumerate(BUDGETS):
        for j,metric in enumerate(metrics):
            rows.append(dict(dataset=dataset,n=len(df),n_scaffolds=len(groups),n_above_threefold=int((errors>np.log10(3)).sum()),n_confirmed=int(np.ceil(len(df)*b)),budget=b,metric=metric,value=observed[i,j],ci_low=bounds[0,i,j],ci_high=bounds[1,i,j]))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    results = pd.concat([summarize(d) for d in ("expansion","asap")])
    results.to_csv(ROOT/"confirmation.csv", index=False)

