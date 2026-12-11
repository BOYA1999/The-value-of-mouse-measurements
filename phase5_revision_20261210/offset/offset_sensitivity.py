"""Recalculate absolute human microsomal CLint errors before and after a constant shift.

The raw predictions and evaluation set were frozen in phase 2. Offsets subtract
(predicted - observed) log10 clearance from each prediction. A full-panel
offset is an outcome-informed descriptive diagnostic. In each held-paper fold,
only the other four papers supply outcomes for estimating the offset.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
PHASE2 = PROJECT / "phase2_frozen_validation"
ROSTER = PROJECT / "phase1_audit_20261208" / "冻结模型外部评估可用清单.csv"
PREDICTIONS = PHASE2 / "core_predictions.csv"
sys.path.insert(0, str(PHASE2))
from summarize_frozen import N_BOOT, SEED, publication_resampling

KEY = ["source_id", "doi", "compound", "category"]
MODELS = ["gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "mouse_linear"]
CAMPAIGNS = ["asap", "expansion"]
MEAN_RULES = ["raw", "pooled_mean", "other_papers_mean"]


def centered_errors(errors, papers, rule):
    if rule == "raw":
        return errors.copy()
    statistic = np.median if rule.endswith("median") else np.mean
    if rule.startswith("pooled"):
        return errors - statistic(errors, axis=0)
    corrected = errors.copy()
    for paper in np.unique(papers):
        test = papers == paper
        corrected[test] -= statistic(errors[~test], axis=0)
    return corrected


def resampled_mae(errors, paper_ids, weights, rule):
    """Refit the mean offset on each draw, retaining each paper's observed weight."""
    if rule == "raw":
        return weights @ np.abs(errors)
    result = np.zeros((len(weights), errors.shape[1]))
    for paper in np.unique(paper_ids):
        test = paper_ids == paper
        fit = ~test if rule == "other_papers_mean" else np.ones(len(test), dtype=bool)
        offset = (weights[:, fit] @ errors[fit]) / weights[:, fit].sum(axis=1, keepdims=True)
        residual = errors[None, test, :] - offset[:, None, :]
        result += np.einsum("ij,ijk->ik", weights[:, test], np.abs(residual))
    return result


def main():
    roster = pd.read_csv(ROSTER, dtype={"compound": str}).query("category == 'direct'")
    roster = roster.sort_values(KEY).reset_index(drop=True)
    predictions = pd.read_csv(PREDICTIONS, dtype={"compound": str})
    predictions = predictions[predictions.category.eq("direct") & predictions.model.isin(MODELS)]
    archived = pd.read_csv(PHASE2 / "by_source_metrics.csv").query("scope=='direct'").set_index(["model_source", "model"])
    assert len(roster) == 55 and roster.inchikey.nunique() == 55
    assert roster.source_id.nunique() == 5 and roster.murcko_scaffold.nunique() == 33
    assert roster.groupby("neutral_parent_connectivity").source_id.nunique().max() == 1
    assert len(predictions) == 55 * 2 * 4 and set(predictions.model_source) == set(CAMPAIGNS)
    paper_ids = roster.source_id.to_numpy()
    truth = np.log10(roster.HLM_uL_min_mg.to_numpy())
    weights, _ = publication_resampling(roster)
    summary, per_paper, by_compound, contrasts = [], [], [], []
    for campaign in CAMPAIGNS:
        wide = predictions[predictions.model_source.eq(campaign)].pivot(index=KEY, columns="model", values="pred_log10")
        wide = wide.reindex(index=pd.MultiIndex.from_frame(roster[KEY]), columns=MODELS)
        errors = wide.to_numpy() - truth[:, None]
        assert np.isfinite(errors).all()
        for rule in [*MEAN_RULES, "pooled_median", "other_papers_median"]:
            corrected = centered_errors(errors, paper_ids, rule)
            offsets = errors - corrected
            mae = np.abs(corrected).mean(axis=0)
            for j, model in enumerate(MODELS):
                meta = dict(model_source=campaign, model=model, correction=rule)
                summary.append({**meta, "n": len(roster), "n_papers": 5, "mae": mae[j],
                                "mean_signed_error": corrected[:, j].mean(),
                                "median_signed_error": np.median(corrected[:, j]),
                                "twofold_count": int((np.abs(corrected[:, j]) <= np.log10(2)).sum())})
                if rule == "raw":
                    ref = archived.loc[(campaign, model)]
                    np.testing.assert_allclose([mae[j], corrected[:, j].mean()],
                                               [ref.mae, ref.bias], atol=1e-9, rtol=0)
                for paper in np.unique(paper_ids):
                    select = paper_ids == paper
                    np.testing.assert_allclose(offsets[select,j], offsets[select,j][0], atol=1e-12)
                    per_paper.append({**meta, "paper": paper, "n": select.sum(),
                                      "offset_n": (len(roster)-select.sum() if rule.startswith("other_papers")
                                                   else len(roster) if rule.startswith("pooled") else 0),
                                      "subtracted_offset_log10": offsets[select,j][0],
                                      "mae": np.abs(corrected[select,j]).mean(),
                                      "mean_signed_error": corrected[select,j].mean()})
                for idx, row in roster.iterrows():
                    by_compound.append({**meta,"source_id":row.source_id,"compound":row.compound,
                                        "observed_log10":truth[idx],
                                        "prediction_log10":truth[idx]+corrected[idx,j],
                                        "subtracted_offset_log10":offsets[idx,j]})
            if rule in MEAN_RULES:
                bootstrap = resampled_mae(errors, paper_ids, weights, rule)
                for lhs in ["gnn_mouse_direct", "gnn_mouse_residual"]:
                    for rhs in ["mouse_linear", "gnn_structure"]:
                        a,b = MODELS.index(lhs), MODELS.index(rhs)
                        lo,hi = np.quantile(bootstrap[:,a] - bootstrap[:,b], [.025, .975])
                        contrasts.append(dict(model_source=campaign, correction=rule, model=lhs,
                                              comparator=rhs, delta_mae=mae[a]-mae[b],
                                              lo95=lo, hi95=hi))
    for name, rows in [("metrics", summary), ("paper_metrics", per_paper), ("paired_contrasts", contrasts),
                       ("compound_predictions", by_compound)]:
        pd.DataFrame(rows).to_csv(HERE / (name+".csv"), index=False, float_format="%.12g")
    manifest = {"n":55, "n_papers":5, "n_scaffolds":33, "bootstrap_draws":N_BOOT, "seed":SEED,
                "interval_target":"conditional on the five publications and the trained models; resample scaffolds within each paper and refit mean offsets on each draw",
                "offset_definition":"subtract pooled or other-paper mean/median(predicted - observed) in log10(uL/min/mg)",
                "sha256":{str(f.relative_to(PROJECT)):hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in [ROSTER,PREDICTIONS, PHASE2/"by_source_metrics.csv", PHASE2/"summarize_frozen.py", Path(__file__)]}}
    (HERE/"checks.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n","utf-8")


if __name__ == "__main__":
    main()

