"""Rerun frozen transfer under stated scaling factors and audit the rat subset."""
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "evaluation")]
from evaluate import bootstrap_weights, uncertainty
from fit import GraphRegressor, chunks, features, neural_predict, pack
from prepare_data import measurement

# Mouse g liver/kg, mouse mg protein/g liver, human mg protein/g liver.
# Human liver remains at 26 g/kg in all cases.
SCENARIOS = {
    "reference": (87, 45, 45),
    "mouse_liver_55": (55, 45, 45),
    "human_protein_32": (87, 45, 32),
    "mouse_liver_55_human_protein_32": (55, 45, 32),
    "shared_protein_32": (87, 32, 32),
    "mouse_liver_55_shared_protein_32": (55, 32, 32),
}


def rat_audit():
    raw = pd.read_csv(ROOT / "data/expansion/expansion_data_raw.csv", dtype=str)
    audit = pd.read_csv(ROOT / "expansion_audit.csv")
    if not audit.action.eq("included").all() or audit.structure_key.duplicated().any():
        raise ValueError("Raw-to-structure rat join requires a distinct identity for each row")
    data = audit.merge(raw[["Molecule Name", "RLM CLint"]], left_on="row_id",
                       right_on="Molecule Name", validate="one_to_one", how="left")
    data[["rat_relation", "rat_log"]] = pd.DataFrame(
        [measurement(x, False) for x in data["RLM CLint"]], index=data.index)
    coverage = []
    for split, part in data.groupby("split"):
        for count in (1, 2, 3):
            for species in itertools.combinations(["human", "mouse", "rat"], count):
                marks = part[[name + "_relation" for name in species]]
                coverage.append(dict(split=split, structures=len(part), species="+".join(species),
                                     any_report=marks.ne("missing").all(axis=1).sum(),
                                     plain_numeric_including_zero=marks.isin(["eq", "zero"]).all(axis=1).sum(),
                                     exact_positive=marks.eq("eq").all(axis=1).sum()))
    pd.DataFrame(coverage).to_csv(HERE / "rat_coverage.csv", index=False)
    test = data.loc[data.split.eq("test")]
    triplets = test.loc[test[["rat_relation", "mouse_relation", "human_relation"]].eq("eq").all(axis=1),
                        ["row_id", "scaffold", "human_log", "mouse_log", "rat_log"]]
    summaries = []
    for name in ("mouse", "rat"):
        pair = test.loc[test[name + "_relation"].eq("eq") & test.human_relation.eq("eq")]
        for label, subset in (("common_triplets", triplets), ("available_pairs", pair)):
            rodent = subset[name + "_log"]
            human = subset.human_log
            summaries.append(dict(subset=label, species=name, n=len(subset),
                                  scaffolds=subset.scaffold.nunique(), pearson_log=rodent.corr(human),
                                  spearman=spearmanr(rodent, human).statistic,
                                  median_rodent_minus_human_log=np.median(rodent - human),
                                  raw_log_mae=np.abs(rodent - human).mean()))
    pd.DataFrame(summaries).to_csv(HERE / "rat_associations.csv", index=False)
    triplets.to_csv(HERE / "rat_test_triplets.csv", index=False)


def transfer(source, target):
    name = source + "_to_" + target
    inputs = "asap_input.csv" if target == "asap" else "analysis_input.csv"
    support = pd.read_csv(ROOT / "calibration_support_ids.csv").query("transfer == @name and rank <= 25")
    data = pd.read_csv(ROOT / inputs).set_index("row_id")
    exact = data.human_relation.eq("eq") & data.mouse_relation.eq("eq")
    data = data.loc[exact & (data.split.eq("test") | data.index.isin(support.support_row_id))].copy()
    test = data.loc[data.split.eq("test")]
    test_idx = data.index.get_indexer(test.index)
    support_ids = support.pivot(index="draw", columns="rank", values="support_row_id")
    support_idx = data.index.get_indexer(support_ids.to_numpy().ravel()).reshape(support_ids.shape)
    if support_idx.shape != (100, 25) or (support_idx < 0).any():
        raise ValueError("Historical support IDs do not match")
    meta = json.loads((ROOT / "models" / source / "runtime.json").read_text())
    assert meta["complete"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = [features(s) for s in data.smiles]
    batches = [(i, pack(feats, i, device)) for i in chunks(np.arange(len(data)), meta["config"]["batch_size"])]
    sign = 1 if source == "expansion" else -1
    mouse = data.mouse_log.to_numpy()
    predictions = {}
    for mode in ("gnn_structure", "gnn_mouse_direct"):
        factors = sorted({liver * protein / 1000 for liver, protein, _ in SCENARIOS.values()})
        if mode == "gnn_structure":
            factors = [1.]
        seed_predictions = {factor: [] for factor in factors}
        for seed in meta["config"]["seeds"]:
            weights = ROOT / "models" / source / "weights" / f"{mode}_{seed}.pt"
            ck = torch.load(weights, map_location=device, weights_only=True)
            model = GraphRegressor().to(device)
            model.load_state_dict(ck["state"])
            for factor in factors:
                vals = neural_predict(model, mode, ck["stats"], batches, mouse + sign * np.log10(factor), device)
                seed_predictions[factor].append(vals.astype(np.float64))
        for factor, vals in seed_predictions.items():
            predictions[mode, factor] = np.mean(vals, axis=0)
    group_weights = bootstrap_weights(test.scaffold)
    human = data.human_log.to_numpy()
    archive = pd.read_csv(ROOT / "evaluation" / name / "compound_results.csv").set_index("row_id").loc[test.index]
    recals = pd.read_csv(ROOT / "recalibration.csv").query("transfer == @name and budget == 25 and method == 'gnn_mouse_direct' and metric == 'mae'")
    rows = []
    for scenario, (liver, mp, hp) in SCENARIOS.items():
        mf, hf = liver * mp / 1000, 26 * hp / 1000
        out_shift = -sign * np.log10(hf)
        direct = predictions["gnn_mouse_direct", mf] + out_shift
        reference = predictions["gnn_structure", 1.] + out_shift
        linear = meta["mouse_linear_intercept"] + meta["mouse_linear_slope"] * (mouse + sign * np.log10(mf)) + out_shift
        direct_error = abs(direct[test_idx] - human[test_idx])
        ref_error = abs(reference[test_idx] - human[test_idx])
        delta, lo, hi = uncertainty(direct_error - ref_error, *group_weights)
        offset = np.median((human - direct)[support_idx], axis=1)
        calibrated = np.abs(direct[test_idx] + offset[:, None] - human[test_idx]).mean()
        if scenario == "reference":
            for col, vector in (("gnn_mouse_direct", direct), ("gnn_structure", reference), ("mouse_linear", linear)):
                np.testing.assert_allclose(vector[test_idx], archive[col], rtol=0, atol=1e-5)
            np.testing.assert_allclose(calibrated, recals.estimate.item(), rtol=0, atol=1e-5)
        rows.append(dict(scenario=scenario, source=source, target=target, n=len(test),
                         mouse_liver_g_per_kg=liver, human_liver_g_per_kg=26, mouse_mppgl=mp,
                         human_mppgl=hp, mouse_factor=mf, human_factor=hf,
                         mouse_input_log_shift=sign * np.log10(mf), human_output_log_shift=out_shift,
                         structure_mae=ref_error.mean(), assisted_mae=direct_error.mean(),
                         mouse_linear_mae=abs(linear[test_idx]-human[test_idx]).mean(),
                         paired_delta=delta, ci_low=lo, ci_high=hi, assisted_mae_25labels=calibrated))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rat_audit()
    results = transfer("expansion", "asap") + transfer("asap", "expansion")
    pd.DataFrame(results).to_csv(HERE / "scaling_sensitivity.csv", index=False)
