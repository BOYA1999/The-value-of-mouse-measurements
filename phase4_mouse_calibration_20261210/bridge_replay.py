"""Exhaustive blinded-to-target replay of one offset estimated from three other groups."""
import hashlib
import json
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROSTER = STUDY / "phase1_audit_20261208" / "冻结模型外部评估可用清单.csv"
RUNTIME = STUDY / "models" / "asap" / "runtime.json"
ARCHIVE = STUDY / "phase2_frozen_validation" / "core_predictions.csv"
CUTOFF = np.log10(2)


def quantiles(x, w):
    """Inverse empirical CDF, weighting all group triplets equally."""
    x, w = np.asarray(x), np.asarray(w)
    order = np.argsort(x)
    cumulative = np.cumsum(w[order]) / w.sum()
    return x[order[np.searchsorted(cumulative, [0.025, 0.50, 0.975])]]


def replay(panel):
    panel = panel.reset_index(drop=True)
    source = panel.source_id.iloc[0]
    base = panel.base_pred_log10.to_numpy()
    truth = np.log10(panel.HLM_uL_min_mg.to_numpy())
    residual = truth - base
    parent = panel.neutral_parent_connectivity.to_numpy()
    compounds = panel.compound.to_numpy()
    groups = {key: np.flatnonzero(parent == key) for key in sorted(set(parent))}
    expected_available = 1 - 3 / len(groups)
    assignment_count = np.zeros(len(panel), dtype=int)
    target_mass = np.zeros(len(panel))
    abs_adjusted = np.zeros(len(panel))
    hit_adjusted = np.zeros(len(panel))
    all_sets = []
    for selected in combinations(groups, 3):
        members = [groups[key] for key in selected]
        chance = 1 / (comb(len(groups), 3) * prod(len(m) for m in members))
        keep = ~np.isin(parent, selected)
        assert keep.any()
        for anchors in product(*members):
            assert len(set(parent[list(anchors)])) == 3 and not keep[list(anchors)].any()
            delta = float(np.median(residual[list(anchors)]))
            err0 = np.abs(residual[keep])
            err1 = np.abs(truth[keep] - (base[keep] + delta))
            assignment_count[keep] += 1
            target_mass[keep] += chance
            abs_adjusted[keep] += chance * err1
            hit_adjusted[keep] += chance * (err1 <= CUTOFF)
            all_sets.append(dict(source_id=source,reference_ids=json.dumps(compounds[list(anchors)].tolist()),
                                 reference_connectivity=json.dumps(selected),probability=chance,
                                 n_test=int(keep.sum()),offset_log10=delta,offset_factor=10**delta,
                                 original_mae=err0.mean(),adjusted_mae=err1.mean(),
                                 delta_mae=np.mean(err1-err0),within_twofold_base=int((err0<=CUTOFF).sum()),
                                 within_twofold_adjusted=int((err1<=CUTOFF).sum())))
    sets = pd.DataFrame(all_sets)
    assert np.isclose(sets.probability.sum(), 1) and np.allclose(target_mass, expected_available)
    target = panel[["source_id","doi","compound","inchikey","neutral_parent_connectivity",
                    "HLM_uL_min_mg","MLM_uL_min_mg","base_pred_log10"]].copy()
    target["n_eligible_reference_sets"] = assignment_count
    target["full_sampling_probability_of_evaluation"] = target_mass
    target["original_abs_error"] = np.abs(residual)
    target["expected_adjusted_abs_error"] = abs_adjusted / target_mass
    target["delta_abs_error"] = target.expected_adjusted_abs_error-target.original_abs_error
    target["original_twofold"] = np.abs(residual) <= CUTOFF
    target["expected_adjusted_twofold"] = hit_adjusted / target_mass
    # Verify target-average estimand with inverse inclusion weighting of entire held-out rosters.
    for expected, per_set in [(target.original_abs_error.mean(),sets.original_mae),
                              (target.expected_adjusted_abs_error.mean(),sets.adjusted_mae)]:
        assert np.isclose(expected,(sets.probability*sets.n_test*per_set).sum()/(len(panel)*expected_available))
    return target, sets


def summary(target, sets, label):
    row = dict(source_id=label,n_targets=len(target),n_parent_groups=target.neutral_parent_connectivity.nunique(),
               original_mae=target.original_abs_error.mean(),adjusted_mae=target.expected_adjusted_abs_error.mean(),
               delta_mae=target.delta_abs_error.mean(),original_twofold_count=int(target.original_twofold.sum()),
               adjusted_twofold_expected_count=target.expected_adjusted_twofold.sum(),
               original_twofold_rate=target.original_twofold.mean(),
               adjusted_twofold_expected_rate=target.expected_adjusted_twofold.mean())
    if sets is not None:
        row["distinct_three_reference_assignments"] = len(sets)
        row["probability_shared_assignment_reduces_heldout_mae"] = sets.loc[sets.delta_mae < 0,"probability"].sum()
        for field in ["offset_log10","offset_factor","delta_mae"]:
            for pct,value in zip(["p025","p50","p975"],quantiles(sets[field],sets.probability)):
                row[f"shared_triplet_{field}_{pct}"] = value
    return row


def main():
    params=json.loads(RUNTIME.read_text())
    coef=[params["mouse_linear_intercept"],params["mouse_linear_slope"]]
    roster=pd.read_csv(ROSTER,dtype={"compound":str})
    roster=roster[roster.category.eq("direct")].copy()
    assert len(roster)==55 and roster.source_id.nunique()==5 and roster.inchikey.is_unique
    assert roster.groupby("neutral_parent_connectivity").source_id.nunique().eq(1).all()
    roster["base_pred_log10"]=coef[0]+coef[1]*np.log10(roster.MLM_uL_min_mg)
    archive=pd.read_csv(ARCHIVE,dtype={"compound":str}).query("model_source=='asap' and model=='mouse_linear' and category=='direct'")
    verify=roster.merge(archive[["source_id","compound","pred_log10"]],on=["source_id","compound"],validate="one_to_one")
    assert len(verify)==55
    max_err=(verify.base_pred_log10-verify.pred_log10).abs().max()
    assert max_err < 1e-9
    ts,ss,rows=[],[],[]
    for source,panel in roster.groupby("source_id"):
        target,sets=replay(panel)
        ts.append(target)
        ss.append(sets)
        rows.append(summary(target,sets,source))
    targets=pd.concat(ts,ignore_index=True)
    rows.append(summary(targets,None,"ALL_DIRECT"))
    outputs={"bridge_targets.csv":targets,"bridge_reference_sets.csv":pd.concat(ss,ignore_index=True),
             "bridge_summary.csv":pd.DataFrame(rows)}
    for name,data in outputs.items():
        data.to_csv(HERE/name,index=False,encoding="utf-8-sig")
    files=[ROSTER,RUNTIME,ARCHIVE,HERE/"bridge_plan.md",Path(__file__),*[HERE/name for name in outputs]]
    qa=dict(status="PASS",reference_groups=3,primary_estimand="Equal target weight, expectancy across valid triplets",
            n_targets=len(targets),n_direct_papers=len(ts),affine_intercept=coef[0],affine_slope=coef[1],
            max_difference_from_archived_asap_baseline=float(max_err),
            sha256={str(f.relative_to(STUDY)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (HERE/"bridge_qa.json").write_text(json.dumps(qa,indent=2,ensure_ascii=False)+"\n","utf-8")
    print(outputs["bridge_summary.csv"].round(4).to_string(index=False))


if __name__=="__main__":
    main()
