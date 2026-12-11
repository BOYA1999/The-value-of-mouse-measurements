"""Paired, campaign-stratified evaluation of measured-mouse HLM assistance."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
FACTOR_TWO = np.log10(2)
BOOT_SEED = 20261129
N_BOOT = 5000
IDS = ["dataset", "split", "row_id"]
PAIRINGS = (
    ("gnn_mouse_direct", "gnn_structure", "primary"),
    ("rf_mouse", "rf_structure", "supportive"),
    ("gnn_mouse_direct", "mouse_linear", "increment_over_mouse"),
    ("gnn_mouse_direct", "rf_mouse", "increment_over_rf"),
    ("gnn_mouse_residual", "gnn_structure", "residual_assistance"),
    ("gnn_mouse_residual", "mouse_linear", "residual_over_mouse"),
    ("gnn_mouse_residual", "median_offset", "exploratory_residual_over_offset"),
    ("rf_mouse", "mouse_linear", "exploratory_rf_over_mouse"),
    ("gnn_mouse_residual", "gnn_mouse_direct", "residual_over_direct"),
    ("mouse_linear", "gnn_structure", "mouse_only_vs_structure"),
    ("median_offset", "mouse_linear", "offset_vs_affine"),
    ("mouse_linear", "train_median", "mouse_only_vs_constant"),
    ("gnn_structure", "rf_structure", "structure_only_comparison"),
)


def exact_pair(df):
    return (df.human_relation.eq("eq") & df.mouse_relation.eq("eq")
            & np.isfinite(df.human_log) & np.isfinite(df.mouse_log))


def rank_membership(values, k):
    """Fractional shortlist at ties, mass exactly k."""
    values = np.asarray(values)
    cut = np.partition(values, k - 1)[k - 1]
    below = values < cut
    tied = values == cut
    return below.astype(float) + tied * ((k - below.sum()) / tied.sum())


def independent_baselines(train, test):
    x = train.mouse_log.to_numpy()
    y = train.human_log.to_numpy()
    slope, intercept = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
    offset = np.median(y - x)
    median = np.median(y)
    estimates = {
        "mouse_linear": intercept + slope * test.mouse_log.to_numpy(),
        "median_offset": test.mouse_log.to_numpy() + offset,
        "train_median": np.full(len(test), median),
    }
    return estimates, dict(n_train=len(x), slope=slope, intercept=intercept,
                           median_offset=offset, train_median_human=median)


def attach_novelty(train, test):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    # No structure from the test cohort enters the reference pool.
    def fingerprint(s):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Invalid canonical SMILES in study input: {s}")
        return generator.GetFingerprint(mol)

    reference = [fingerprint(s) for s in train.smiles]
    out = test.copy()
    similarity = [max(DataStructs.BulkTanimotoSimilarity(fingerprint(s), reference))
                  for s in test.smiles]
    out["max_train_tanimoto"] = similarity
    out["similarity_bin"] = pd.cut(similarity, [-0.1, 0.4, 0.6, 1.01], right=False,
                                    labels=["low_<0.40", "mid_0.40_to_<0.60", "high_>=0.60"])
    out["scaffold_seen"] = np.where(test.scaffold.isin(set(train.scaffold)), "seen", "unseen")
    return out


def bootstrap_weights(scaffolds):
    groups, index = np.unique(scaffolds, return_inverse=True)
    size = np.bincount(index)
    if len(groups) < 2:
        return index, None, None
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=N_BOOT)
    return index, draws, draws @ size


def uncertainty(values, index, draws, denominators):
    values = np.asarray(values, dtype=float)
    if draws is None:
        return float(values.mean()), np.nan, np.nan
    group_totals = np.bincount(index, weights=values)
    boot = (draws @ group_totals) / denominators
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), low, high


def evaluate_subset(frame, models, stratum, level):
    y = frame.human_log.to_numpy()
    base = dict(dataset=frame.dataset.iloc[0], split=frame.split.iloc[0], stratum=stratum,
                level=level, n=len(frame), n_scaffolds=frame.scaffold.nunique())
    index, draws, denominators = bootstrap_weights(frame.scaffold)
    if base["n_scaffolds"] < 2:
        base["interval_flag"] = "one_scaffold"
    elif base["n_scaffolds"] < 10:
        base["interval_flag"] = "few_scaffolds"
    else:
        base["interval_flag"] = "ok"
    stats, contrasts, replays = [], [], []
    errors = {m: np.abs(frame[m].to_numpy() - y) for m in models}
    for model in models:
        err = errors[model]
        within = (err <= FACTOR_TWO).astype(float)
        mae, mae_l, mae_h = uncertainty(err, index, draws, denominators)
        acc, acc_l, acc_h = uncertainty(within, index, draws, denominators)
        pred = frame[model].to_numpy()
        corr = (spearmanr(y, pred).statistic if len(np.unique(y)) > 1
                and len(np.unique(pred)) > 1 else np.nan)
        stats.append(dict(**base, model=model, mae=mae, mae_lo=mae_l, mae_hi=mae_h,
                          within_2x=acc, within_2x_lo=acc_l, within_2x_hi=acc_h,
                          rmse=np.sqrt(np.mean(err ** 2)), bias=np.mean(pred-y), spearman=corr))
        k = len(y) // 4
        if stratum == "all" and k:
            recall = np.dot(rank_membership(y, k), rank_membership(pred, k)) / k
            replays.append(dict(**base, model=model, shortlist_size=k, recall=recall,
                                random_expected_recall=k/len(y), enrichment=recall/(k/len(y))))
    for model, comparator, purpose in PAIRINGS:
        if model not in errors or comparator not in errors:
            continue
        de = errors[model] - errors[comparator]
        da = (errors[model] <= FACTOR_TWO).astype(float) - (errors[comparator] <= FACTOR_TWO)
        for metric, differences in (("delta_mae", de), ("delta_within_2x", da)):
            effect, low, high = uncertainty(differences, index, draws, denominators)
            contrasts.append(dict(**base, model=model, comparator=comparator, contrast=purpose,
                                  metric=metric, estimate=effect, ci_lo=low, ci_hi=high))
    return stats, contrasts, replays


def training_seed_sensitivity(raw, test, out):
    """Report the paired model contrast in each matched training seed."""
    pair = ["gnn_mouse_direct", "gnn_structure"]
    if "seed" not in raw or not set(pair).issubset(raw.model.unique()):
        return
    separate = raw.loc[raw.model.isin(pair)].pivot(index=IDS+["seed"], columns="model",
                                                   values="prediction").reset_index()
    separate = separate.merge(test[IDS+["human_log"]], on=IDS, validate="many_to_one")
    if separate[pair].isna().any().any():
        raise ValueError("Unmatched GNN training seeds")
    output = []
    for seed, g in separate.groupby("seed"):
        e1 = (g.gnn_mouse_direct - g.human_log).abs()
        e0 = (g.gnn_structure - g.human_log).abs()
        output.append(dict(dataset=g.dataset.iloc[0], seed=seed, n=len(g),
                           mae_mouse=e1.mean(), mae_structure=e0.mean(), delta_mae=(e1-e0).mean(),
                           delta_within_2x=(e1<=FACTOR_TWO).mean()-(e0<=FACTOR_TWO).mean()))
    pd.DataFrame(output).to_csv(out/"seed_sensitivity.csv",index=False)


def paired_transitions(test, out):
    if not {"gnn_mouse_direct","gnn_structure"}.issubset(test.columns):
        return
    output = []
    for (dataset, split), g in test.groupby(["dataset","split"]):
        direct = (g.gnn_mouse_direct-g.human_log).abs() <= FACTOR_TWO
        structure = (g.gnn_structure-g.human_log).abs() <= FACTOR_TWO
        output.append(dict(dataset=dataset,split=split,n=len(g),remain_within=(direct&structure).sum(),
                           moved_within=(direct&~structure).sum(),moved_outside=(~direct&structure).sum(),
                           remain_outside=(~direct&~structure).sum()))
    pd.DataFrame(output).to_csv(out/"factor_two_transitions.csv",index=False)


def retrieval_contrasts(test, out):
    """Rerank the same resampled pool for each model in every replicate."""
    models = ["gnn_mouse_direct","gnn_structure","rf_mouse","mouse_linear"]
    if not set(models).issubset(test.columns):
        return
    rows = []
    for (dataset, split), group in test.groupby(["dataset","split"]):
        values = group[["human_log"]+models].to_numpy()
        scaffold, draws, _ = bootstrap_weights(group.scaffold)
        if len(group)<4 or draws is None:
            continue
        def recalls(matrix):
            k = len(matrix)//4
            if k==0:
                return np.full(len(models),np.nan)
            truth = rank_membership(matrix[:,0],k)
            return np.array([truth @ rank_membership(col,k)/k for col in matrix[:,1:].T])
        estimates = recalls(values)
        records = np.arange(len(group))
        reps = np.stack([recalls(values[np.repeat(records,weights[scaffold])]) for weights in draws])
        for i, comparator in enumerate(models[1:],start=1):
            differences = reps[:,0]-reps[:,i]
            lo,hi = np.nanpercentile(differences,[2.5,97.5])
            rows.append(dict(dataset=dataset,split=split,n=len(group),n_scaffolds=group.scaffold.nunique(),
                             model=models[0],comparator=comparator,delta_recall=estimates[0]-estimates[i],
                             ci_lo=lo,ci_hi=hi,n_boot=int(np.isfinite(differences).sum())))
    pd.DataFrame(rows).to_csv(out/"budget_contrasts.csv",index=False)


def selection_summary(records):
    coverage, select = [], []
    for (dataset, fold), grp in records.groupby(["dataset", "split"]):
        pairs = exact_pair(grp)
        coverage.append(dict(dataset=dataset, split=fold, n_rows=len(grp),
                             human_exact=grp.human_relation.eq("eq").sum(),
                             mouse_exact=grp.mouse_relation.eq("eq").sum(),
                             exact_pairs=pairs.sum(), exact_pair_fraction=pairs.mean()))
        h = grp.loc[grp.human_relation.eq("eq") & np.isfinite(grp.human_log)].copy()
        if not h.empty:
            for rel, row in h.groupby("mouse_relation"):
                quant = row.human_log.quantile([.25, .5, .75])
                select.append(dict(dataset=dataset, split=fold, mouse_relation=rel,
                                   human_exact_n=len(row), median_human_log=quant.loc[.5],
                                   q1_human_log=quant.loc[.25], q3_human_log=quant.loc[.75]))
    return pd.DataFrame(coverage), pd.DataFrame(select)


def read_input(path):
    records = pd.read_csv(path, dtype={key: str for key in IDS}, keep_default_na=False)
    records["scaffold"] = records.scaffold.replace("", "<ACYCLIC>")
    for species in ("human_log", "mouse_log"):
        records[species] = pd.to_numeric(records[species], errors="coerce")
    assert not records.duplicated(IDS).any(), "Duplicate dataset/split/row_id"
    return records


def run(input_path, predictions_path, out, source_input=None):
    out.mkdir(parents=True, exist_ok=True)
    records = read_input(input_path)
    coverage, select = selection_summary(records)
    coverage.to_csv(out / "coverage.csv", index=False)
    select.to_csv(out / "selection.csv", index=False)
    pd.crosstab(index=[records.dataset, records.split, records.human_relation],
                columns=records.mouse_relation).to_csv(out / "qualifier_counts.csv")

    source = records if source_input is None else read_input(source_input)
    train = source.loc[source.split.eq("train") & exact_pair(source)].copy()
    test = records.loc[records.split.eq("test") & exact_pair(records)].copy()
    if train.empty or test.empty:
        raise ValueError("At least one exact training and held-out pair is required.")
    if source_input is not None:
        # Re-express all training measurements in the target campaign's units.
        # Factors are externally specified physiological scaling scenarios, never fitted.
        source_name, target_name = train.dataset.unique().item(), test.dataset.unique().item()
        direction = {("expansion","asap"):-1, ("asap","expansion"):1}[(source_name,target_name)]
        train["mouse_log"] += direction * np.log10(3.915)
        train["human_log"] += direction * np.log10(1.17)
        test["split"] = "external"
        if set(train.connectivity) & set(test.connectivity):
            raise ValueError("Overlapping train/query connectivity in cross-campaign transport")
    test = attach_novelty(train, test)
    model_names = []
    if predictions_path is not None:
        raw = pd.read_csv(predictions_path, dtype={key: str for key in IDS})
        raw["model"] = raw.model.replace({"median_human": "train_median"})
        raw = raw.merge(test[IDS], on=IDS, how="inner", validate="many_to_one")
        if raw.empty:
            raise ValueError("No held-out prediction IDs aligned")
        if "seed" in raw:
            assert not raw.duplicated(IDS + ["model", "seed"]).any(), "Duplicated prediction for seed"
        else:
            assert not raw.duplicated(IDS + ["model"]).any(), "Duplicated seedless predictions"
        # Aggregate seeds first, then score. Bootstrapping seeds would pseudoreplicate.
        per_model = raw.groupby(IDS + ["model"]).prediction.agg(["mean","count"]).reset_index()
        if (per_model.groupby("model")["count"].nunique() > 1).any():
            raise ValueError("Different seed counts on different compounds")
        model_names = sorted(per_model.model.unique())
        wide = per_model.pivot(index=IDS, columns="model", values="mean").reset_index()
        test = test.merge(wide, on=IDS, how="left", validate="one_to_one")
        for model in model_names:
            if not np.isfinite(test[model]).all():
                raise ValueError(f"{model} missing evaluable predictions")
        training_seed_sensitivity(raw, test, out)
        paired_transitions(test, out)
        retrieval_contrasts(test, out)
    estimates, coeff = independent_baselines(train, test)
    pd.DataFrame([coeff]).to_csv(out / "mouse_calibration.csv", index=False)
    for model, values in estimates.items():
        if model in test:
            np.testing.assert_allclose(test[model], values, atol=1e-5, rtol=1e-5)
        test[model] = values
    model_names = sorted(set(model_names) | set(estimates))
    test[IDS+["structure_key","scaffold","human_log","mouse_log","max_train_tanimoto",
              "scaffold_seen","similarity_bin"]+model_names].to_csv(out/"compound_results.csv",index=False)
    tables = [[], [], []]
    for _, fold in test.groupby(["dataset", "split"]):
        slices = [("all", "all", fold)]
        for column in ["scaffold_seen", "similarity_bin"]:
            slices.extend((column, str(label), grp) for label, grp in fold.groupby(column, observed=True))
        for stratum, label, frame in slices:
            for target, rows in zip(tables, evaluate_subset(frame, model_names, stratum, label)):
                target.extend(rows)
    for name, rows in zip(("metrics.csv", "contrasts.csv", "budget_retrieval.csv"), tables):
        pd.DataFrame(rows).to_csv(out/name, index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--predictions", type=Path, help="Omit to run only the independent simple baselines.")
    cli.add_argument("--source-input", type=Path, help="Different campaign providing the training fold for transport.")
    cli.add_argument("--out", type=Path, required=True)
    arg = cli.parse_args()
    run(arg.input, arg.predictions, arg.out, arg.source_input)
