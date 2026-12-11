"""Summarize frozen predictions under the phase-two conditional-on-publications protocol."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "phase1_audit_20261208"
OUTCOMES = AUDIT / "冻结模型外部评估可用清单.csv"
ROSTER_HASH = "38d96bf0856533889da4d57ba3a57dc86cac60d0f5fcc6d23f4463956cbaa782"
PLAN_HASH = "2de77c2b1f96f2e8d1b195fa6bc4095e77bac6e0cd97a894bc34d1f281c16255"
KEY = ["source_id", "doi", "compound", "category"]
CAMPAIGNS = ["asap", "expansion"]
MODELS = ["gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "rf_structure",
          "rf_mouse", "mouse_linear", "median_offset", "mouse_identity",
          "foundation_structure", "foundation_mouse"]
COMPARISONS = [
    ("gnn_mouse_direct", "gnn_structure"), ("rf_mouse", "rf_structure"),
    ("foundation_mouse", "foundation_structure"), ("gnn_mouse_residual", "gnn_structure"),
    ("gnn_mouse_direct", "mouse_linear"), ("rf_mouse", "mouse_linear"),
    ("foundation_mouse", "mouse_linear"), ("gnn_mouse_residual", "mouse_linear"),
    ("median_offset", "mouse_linear"), ("mouse_identity", "mouse_linear"),
    ("gnn_mouse_direct", "rf_mouse"),
]
PRIMARY_PAIR = ("gnn_mouse_direct", "gnn_structure")
METHOD = [MODELS.index(m) for m, _ in COMPARISONS]
REFERENCE = [MODELS.index(r) for _, r in COMPARISONS]
TWO_FOLD = np.log10(2)
N_BOOT = 5000
SEED = 20261129


def locked_inputs():
    for path, expected in ((OUTCOMES, ROSTER_HASH), (HERE / "analysis_plan.md", PLAN_HASH)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    ids = {k: str for k in KEY}
    roster = pd.read_csv(OUTCOMES, dtype=ids)
    representation = pd.read_csv(AUDIT / "pretraining" / "new_series_input_audit.csv", dtype=ids)
    assert representation.source_csv_sha256.eq(ROSTER_HASH).all()
    roster = roster.merge(representation[KEY + ["encoder_input_nonisomeric_smiles"]],
                          on=KEY, how="left", validate="one_to_one")
    assert roster.encoder_input_nonisomeric_smiles.notna().all()
    assert roster.category.value_counts().to_dict() == {"direct": 55, "documented_conversion": 27, "shared_lab": 4}
    assert roster.source_id.nunique() == roster.doi.nunique() == 10
    assert (roster[["HLM_uL_min_mg","MLM_uL_min_mg"]].to_numpy() > 0).all()
    assert roster.mouse_in_asap_quantitative_range.equals(roster.MLM_uL_min_mg.ge(10))
    both = roster.MLM_uL_min_mg.ge(10) & roster.HLM_uL_min_mg.ge(10)
    assert roster.both_in_asap_quantitative_range.equals(both)
    roster = roster.sort_values(KEY).reset_index(drop=True)
    core = pd.read_csv(HERE / "core_predictions.csv", dtype=ids)
    foundation = pd.read_csv(HERE / "molformer_predictions.csv", dtype=ids).rename(
        columns={"training_source":"model_source", "prediction":"pred_log10"})
    assert set(core.model) == set(MODELS[:8])
    assert set(foundation.model) == set(MODELS[8:])
    combined = pd.concat([core,foundation], ignore_index=True)
    assert set(combined.model_source) == set(CAMPAIGNS)
    assert not combined.duplicated(KEY + ["model_source","model"]).any()
    assert len(combined) == 86 * len(MODELS) * len(CAMPAIGNS)
    counts = combined.groupby(KEY, dropna=False).size()
    assert len(counts) == 86 and counts.eq(len(MODELS) * len(CAMPAIGNS)).all()
    indexed = roster.set_index(KEY).index
    panels = {}
    for name, frame in combined.groupby("model_source"):
        panel = frame.pivot(index=KEY, columns="model",values="pred_log10").reindex(index=indexed, columns=MODELS)
        assert np.isfinite(panel.to_numpy()).all()
        np.testing.assert_allclose(panel["mouse_identity"], np.log10(roster.MLM_uL_min_mg), rtol=0, atol=1e-9)
        panels[name] = panel.to_numpy(dtype=float)
    return roster, panels


def analysis_subsets(roster):
    direct = roster.category.eq("direct")
    yield "all", "ALL", roster.index
    for category, sub in roster.groupby("category", sort=True):
        yield category, "ALL", sub.index
    for source, sub in roster.groupby("source_id", sort=True):
        yield "paper", source, sub.index
    for prefix, selected in [("all", roster.index == roster.index), ("direct", direct)]:
        for suffix, in_range in [("both_ge10", roster.both_in_asap_quantitative_range),
                                 ("mouse_ge10",roster.mouse_in_asap_quantitative_range)]:
            yield prefix + "_" + suffix, "ALL", roster.index[selected & in_range]


def publication_resampling(roster):
    """Resample scaffolds inside each paper, then restore that paper's original weight."""
    sub = roster.reset_index(drop=True)
    n = len(sub)
    weights = np.zeros((N_BOOT, n))
    rng = np.random.default_rng(SEED)
    groups_per_paper = []
    for _, paper in sub.groupby("source_id", sort=True):
        scaffolds = paper.murcko_scaffold.fillna("")
        labels, inv = np.unique(scaffolds, return_inverse=True)
        groups_per_paper.append(len(labels))
        if len(labels) == 1:
            weights[:, paper.index] = 1 / n
            continue
        draws = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=N_BOOT)
        repeated = draws[:, inv]
        weights[:, paper.index] = repeated / repeated.sum(axis=1)[:, None] * (len(paper) / n)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    for _, paper in sub.groupby("source_id", sort=True):
        np.testing.assert_allclose(weights[:,paper.index].sum(axis=1), len(paper)/n)
    if max(groups_per_paper) == 1:
        return None, "one_scaffold" if len(groups_per_paper) == 1 else "all_papers_fixed"
    if len(groups_per_paper) == 1:
        return weights, "few_scaffolds" if groups_per_paper[0] < 10 else "ok"
    return weights, "conditional_on_papers"


def bounds(draws, n):
    if draws is None:
        return np.full((2,n), np.nan)
    return np.quantile(draws, [.025, .975], axis=0)


def paired(matrix):
    return matrix[..., METHOD] - matrix[..., REFERENCE]


def summarize(sub, weights, flag, model_source, scope, source, pred):
    truth = np.log10(sub.HLM_uL_min_mg.to_numpy())[:,None]
    residual = pred - truth
    abs_error = np.abs(residual)
    within = (abs_error <= TWO_FOLD).astype(float)
    mean_err, mean_hit = abs_error.mean(axis=0), within.mean(axis=0)
    boot_err = weights @ abs_error if weights is not None else None
    boot_hit = weights @ within if weights is not None else None
    error_ci = bounds(boot_err,len(MODELS))
    hit_ci = bounds(boot_hit,len(MODELS))
    delta_ci = bounds(paired(boot_err) if weights is not None else None, len(COMPARISONS))
    delta_hit_ci = bounds(paired(boot_hit) if weights is not None else None, len(COMPARISONS))
    delta_err, delta_hit = paired(abs_error), paired(within)
    np.testing.assert_allclose(delta_err.mean(axis=0), paired(mean_err), atol=1e-13)
    category = sub.category.iat[0] if sub.category.nunique() == 1 else "mixed"
    common = dict(model_source=model_source,scope=scope,source_id=source,category=category,
                  n=len(sub),n_sources=sub.source_id.nunique(),n_scaffolds=sub.murcko_scaffold.nunique(dropna=False),
                  interval_flag=flag)
    metrics = [dict(**common,model=m,mae=mean_err[j],mae_lo=error_ci[0,j],mae_hi=error_ci[1,j],
                    within_twofold=mean_hit[j],within_twofold_lo=hit_ci[0,j],within_twofold_hi=hit_ci[1,j],
                    bias=residual[:,j].mean(),rmse=np.sqrt(np.mean(residual[:,j]**2)))
               for j,m in enumerate(MODELS)]
    contrasts = [dict(**common,model=m,reference=r,delta_mae=delta_err[:,j].mean(),
                      delta_mae_lo=delta_ci[0,j],delta_mae_hi=delta_ci[1,j],
                      delta_within_twofold=delta_hit[:,j].mean(),delta_within_twofold_lo=delta_hit_ci[0,j],
                      delta_within_twofold_hi=delta_hit_ci[1,j],
                      n_lower_abs_error=int((delta_err[:,j]<0).sum()),
                      n_higher_abs_error=int((delta_err[:,j]>0).sum()))
                 for j,(m,r) in enumerate(COMPARISONS)]
    return metrics, contrasts


def source_robustness(frame):
    records = []
    for (training,m,r), paired_rows in frame.groupby(["model_source","model","reference"], sort=False):
        for scope, rows in [("direct",paired_rows[paired_rows.category.eq("direct")]),("all",paired_rows)]:
            for col,method in [("source_id","equal_paper"),("neutral_parent_connectivity","equal_connectivity"),
                               ("encoder_input_nonisomeric_smiles","equal_encoder_input")]:
                means = rows.groupby(col)[["delta_mae","delta_within_twofold"]].mean()
                records.append(dict(scope=scope,model_source=training,model=m,reference=r,method=method,
                                    omitted_source_id="",n=len(rows),n_sources=rows.source_id.nunique(),
                                    n_weighted_groups=len(means),**means.mean().to_dict()))
            if scope=="direct":
                for source in sorted(rows.source_id.unique()):
                    retained = rows[rows.source_id.ne(source)]
                    records.append(dict(scope=scope,model_source=training,model=m,reference=r,method="omit_paper",
                                        omitted_source_id=source,n=len(retained),n_sources=retained.source_id.nunique(),
                                        n_weighted_groups=len(retained),delta_mae=retained.delta_mae.mean(),
                                        delta_within_twofold=retained.delta_within_twofold.mean()))
    return pd.DataFrame(records)


def main():
    roster, panels = locked_inputs()
    metadata = KEY + ["inchikey","neutral_parent_connectivity","encoder_input_nonisomeric_smiles","murcko_scaffold",
                      "HLM_uL_min_mg","MLM_uL_min_mg","both_in_asap_quantitative_range","mouse_in_asap_quantitative_range"]
    truth = np.log10(roster.HLM_uL_min_mg.to_numpy())
    differences = []
    for source, panel in panels.items():
        for m,r in COMPARISONS:
            pred, ref = panel[:,MODELS.index(m)], panel[:,MODELS.index(r)]
            err, ref_err = np.abs(pred-truth), np.abs(ref-truth)
            differences.append(roster[metadata].assign(
                model_source=source,model=m,reference=r,observed_log10=truth,pred_log10=pred,reference_log10=ref,
                signed_error=pred-truth,absolute_error=err,reference_abs_error=ref_err,delta_mae=err-ref_err,
                delta_within_twofold=(err<=TWO_FOLD).astype(int)-(ref_err<=TWO_FOLD).astype(int)))
    delta = pd.concat(differences, ignore_index=True)
    metrics, contrasts = [], []
    for scope, source, idx in analysis_subsets(roster):
        sub = roster.loc[idx]
        weights, flag = publication_resampling(sub)
        for campaign,panel in panels.items():
            met, con = summarize(sub, weights, flag, campaign, scope, source, panel[idx])
            metrics.extend(met)
            contrasts.extend(con)
    # Rank within each published series; only retain rows with actual deterioration.
    primary = delta[(delta.model_source=="asap") & (delta.model==PRIMARY_PAIR[0])
                    & (delta.reference==PRIMARY_PAIR[1]) & (delta.delta_mae>0)]
    failures = primary.sort_values(["source_id","delta_mae","compound"], ascending=[True,False,True]).copy()
    failures["worsening_rank_in_paper"] = failures.groupby("source_id").cumcount()+1
    outputs = {"by_source_metrics.csv": pd.DataFrame(metrics),"paired_contrasts.csv": pd.DataFrame(contrasts),
               "per_compound_errors.csv":delta, "source_robustness.csv":source_robustness(delta),
               "largest_error_increases.csv":failures[failures.worsening_rank_in_paper<=3]}
    for name,output in outputs.items():
        output.to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.12g")
    result = outputs["paired_contrasts.csv"]
    core = result[(result.model_source=="asap") & (result.model==PRIMARY_PAIR[0])
                  & (result.reference==PRIMARY_PAIR[1]) & (result.scope=="direct")]
    assert len(core)==1 and core.n.iat[0]==55 and core.n_sources.iat[0]==5
    print(core.to_string(index=False))


if __name__ == "__main__":
    main()
