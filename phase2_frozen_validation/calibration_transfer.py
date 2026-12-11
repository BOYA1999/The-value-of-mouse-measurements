"""Check transfer of fixed ASAP residual intervals to the locked literature release."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RELEASE = STUDY / "phase1_audit_20261208" / "冻结模型外部评估可用清单.csv"
CORE = ["gnn_mouse_direct", "gnn_structure", "gnn_mouse_residual", "mouse_linear", "rf_structure", "rf_mouse"]
FOUNDATION = ["foundation_structure", "foundation_mouse"]
MODELS = CORE + FOUNDATION
LEVELS = (0.8, 0.9, 0.95)
IDENTITY = ["source_id", "doi", "compound"]


def calibrate():
    data = pd.read_csv(STUDY / "asap_input.csv", dtype={"row_id": str})
    exact = data.human_relation.eq("eq") & data.mouse_relation.eq("eq") & np.isfinite(data.human_log) & np.isfinite(data.mouse_log)
    training = data[data.split.eq("train") & exact]
    test = data[data.split.eq("test") & exact].set_index("row_id", verify_integrity=True)
    assert len(test) == 95 and len(training) == 203
    assert not set(test.connectivity) & set(training.connectivity)
    raw = pd.read_csv(STUDY / "models/asap/predictions.csv", dtype={"row_id": str})
    raw = raw[raw.row_id.isin(test.index) & raw.model.isin(CORE) & raw.split.eq("test")]
    assert not raw.duplicated(["row_id", "model", "seed"]).any()
    assert all(raw.groupby("model").row_id.nunique() == len(test))
    predictions = raw.groupby(["row_id", "model"]).prediction.mean().unstack().loc[test.index]
    archived = pd.read_csv(STUDY / "evaluation/asap/compound_results.csv", dtype={"row_id": str}).set_index("row_id").loc[test.index]
    assert np.allclose(test.human_log, archived.human_log, atol=1e-10, rtol=0)
    assert np.allclose(predictions[CORE], archived[CORE], atol=1e-10, rtol=0)
    foundation = pd.read_csv(STUDY / "foundation/predictions.csv", dtype={"row_id": str}).query("dataset=='asap'")
    foundation = foundation.set_index("row_id", verify_integrity=True).loc[test.index]
    assert np.allclose(test.human_log, foundation.human_log, atol=1e-10, rtol=0)
    predictions = predictions.join(foundation[FOUNDATION], validate="one_to_one")
    assert np.isfinite(predictions[MODELS]).all().all()
    rows = []
    for model in MODELS:
        residuals = np.sort(np.abs(test.human_log.to_numpy() - predictions[model].to_numpy()))
        for level in LEVELS:
            rank = math.ceil((len(residuals) + 1) * level)
            radius = residuals[rank - 1]
            rows.append(dict(model=model, nominal_coverage=level, n_calibration=len(residuals),
                             order_statistic=rank, half_width_log10=radius, width_log10=2 * radius,
                             multiplicative_factor=10. ** radius))
    return pd.DataFrame(rows), test


def external_data(test):
    data = pd.read_csv(RELEASE, dtype={"compound": str},
                       usecols=IDENTITY + ["category", "HLM_uL_min_mg", "MLM_uL_min_mg", "neutral_parent_connectivity"])
    calibration_keys = {Chem.MolToInchiKey(rdMolStandardize.ChargeParent(Chem.MolFromSmiles(s))).split("-")[0] for s in test.smiles}
    assert not calibration_keys & set(data.neutral_parent_connectivity)
    assert len(data) == 86 and not data.duplicated(IDENTITY).any()
    core = pd.read_csv(HERE / "core_predictions.csv", dtype={"compound": str}).query("model_source=='asap'")
    foundation = pd.read_csv(HERE / "molformer_predictions.csv", dtype={"compound": str}).query("training_source=='asap'").rename(columns={"prediction": "pred_log10"})
    use = IDENTITY + ["model", "pred_log10"]
    preds = pd.concat([core[core.model.isin(CORE)][use], foundation[foundation.model.isin(FOUNDATION)][use]])
    assert len(preds) == len(data) * len(MODELS) and not preds.duplicated(IDENTITY + ["model"]).any()
    frame = preds.merge(data, on=IDENTITY, validate="many_to_one", how="left")
    assert not frame.isna().any().any()
    return frame


def summarize(rows):
    direct = rows[rows.category.eq("direct")]
    groups = [("all", "", rows), ("direct_both_ge10", "", direct[direct.HLM_uL_min_mg.ge(10) & direct.MLM_uL_min_mg.ge(10)]),
              ("direct_mouse_ge10", "", direct[direct.MLM_uL_min_mg.ge(10)])]
    groups += [(cat, "", g) for cat, g in rows.groupby("category", sort=True)]
    groups += [("source", source, g) for source, g in rows.groupby("source_id", sort=True)]
    out = []
    for scope, source, frame in groups:
        g = frame.groupby(["model", "nominal_coverage"], sort=False)
        summary = g.agg(n=("hit", "size"), hits=("hit", "sum"), coverage=("hit", "mean"),
                        half_width_log10=("half_width_log10", "first"), width_log10=("width_log10", "first"),
                        multiplicative_factor=("multiplicative_factor", "first")).reset_index()
        summary.insert(0, "source_id", source)
        summary.insert(0, "scope", scope)
        out.append(summary)
    return pd.concat(out, ignore_index=True)


def main():
    quantiles, test = calibrate()
    frame = external_data(test)
    rows = frame.merge(quantiles, on="model", how="left", validate="many_to_many")
    assert len(rows) == len(frame) * len(LEVELS)
    rows["lower_log10"] = rows.pred_log10 - rows.half_width_log10
    rows["upper_log10"] = rows.pred_log10 + rows.half_width_log10
    rows["lower_uL_min_mg"] = 10. ** rows.lower_log10
    rows["upper_uL_min_mg"] = 10. ** rows.upper_log10
    rows["hit"] = np.log10(rows.HLM_uL_min_mg).between(rows.lower_log10, rows.upper_log10, inclusive="both")
    assert (rows.groupby(IDENTITY + ["model"]).hit.apply(lambda x: x.astype(int).is_monotonic_increasing)).all()
    coverage = summarize(rows)
    assert len(coverage) == (6 + rows.source_id.nunique()) * len(MODELS) * len(LEVELS)
    for filename, table in [("interval_calibration.csv", quantiles), ("interval_coverage.csv", coverage),
                            ("intervals_by_compound.csv", rows)]:
        table.to_csv(HERE / filename, index=False, encoding="utf-8-sig")
    print(f"Calibrated {len(quantiles)} model/level pairs. Audited {len(rows)} external intervals.")


if __name__ == "__main__":
    main()
