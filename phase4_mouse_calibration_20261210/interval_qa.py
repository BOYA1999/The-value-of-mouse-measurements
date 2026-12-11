"""Independently reconstruct all five fits, then audit 90% interval transport.

Only the original paired training rows supply regression coefficients. The
interval radius uses only the 95 original ASAP quantitative held-out rows.
The external outcomes first enter the interval procedure when scoring coverage.
"""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OLD = PROJECT / "phase2_frozen_validation"
MANIFEST = PROJECT / "phase1_audit_20261208" / "冻结模型外部评估可用清单.csv"
MODELS = {"mouse_identity": [], "affine": ["mouse_log"],
          "add_logp": ["mouse_log", "calc_logp"], "add_tpsa": ["mouse_log", "tpsa"],
          "add_logp_tpsa": ["mouse_log", "calc_logp", "tpsa"]}
LEVEL = 0.90
TOL = 1e-8


def check_equal(left, right, name):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape:
        raise AssertionError(f"{name}: shapes {a.shape} and {b.shape}")
    error = float(np.abs(a-b).max())
    if not np.isfinite(error) or error > TOL:
        raise AssertionError(f"{name}: maximum absolute difference {error}")
    return error


def compute_descriptors(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("Invalid molecule in agreed benchmark")
    return ([rdMolDescriptors.CalcCrippenDescriptors(m)[0] for m in mols],
            [rdMolDescriptors.CalcTPSA(m) for m in mols])


def native_data(campaign):
    fname = "asap_input.csv" if campaign == "asap" else "analysis_input.csv"
    d = pd.read_csv(PROJECT/fname, dtype={"row_id":str})
    d = d[d.human_relation.eq("eq") & d.mouse_relation.eq("eq")].copy()
    assert np.isfinite(d[["human_log","mouse_log"]]).all().all()
    d["calc_logp"],d["tpsa"] = compute_descriptors(d.smiles)
    a, b = d[d.split.eq("train")].copy(), d[d.split.eq("test")].copy()
    expect = (203,95) if campaign=="asap" else (3531,515)
    assert (len(a),len(b))==expect and not (set(a.connectivity)&set(b.connectivity))
    return a,b


def external_data():
    d = pd.read_csv(MANIFEST,dtype={"compound":str})
    assert len(d)==86 and d.inchikey.is_unique
    d["calc_logp"], d["tpsa"] = compute_descriptors(d.model_input_smiles)
    d["human_log"], d["mouse_log"] = np.log10(d.HLM_uL_min_mg),np.log10(d.MLM_uL_min_mg)
    direct = d[d.category.eq("direct")]
    assert len(direct)==55 and direct.doi.nunique()==5 and direct.source_id.nunique()==5
    check_equal(direct.HLM_uL_min_mg, pd.to_numeric(direct.HLM_reported),"human directly reported values")
    check_equal(direct.MLM_uL_min_mg, pd.to_numeric(direct.MLM_reported),"mouse directly reported values")
    return d


def matrix(frame, names):
    return np.column_stack([np.ones(len(frame)), frame[names].to_numpy(float)])


def predictions(train, test):
    # OLS on raw native units has the same fitted values as training-standardized features.
    out = {}
    for name, columns in MODELS.items():
        if not columns:
            out[name] = test.mouse_log.to_numpy()
            continue
        coef, _, rank, _ = np.linalg.lstsq(matrix(train,columns),train.human_log,rcond=None)
        assert rank==len(columns)+1
        out[name] = matrix(test,columns) @ coef
    return pd.DataFrame(out,index=test.index)


def verify_new_predictions(core, panel, observed, estimates):
    key = ["source_id","compound"] if panel=="asap_external" else ["row_id"]
    expected = observed[key+["human_log","mouse_log","calc_logp","tpsa"]].join(estimates)
    expected = expected.melt(id_vars=key+["human_log","mouse_log","calc_logp","tpsa"],
                             var_name="model",value_name="prediction")
    actual = core[core.panel.eq(panel)]
    aligned = expected.merge(actual,on=key+["model"],suffixes=("_qa","_main"),
                             how="outer",validate="one_to_one",indicator=True)
    assert aligned._merge.eq("both").all()
    return {c:check_equal(aligned[c+"_qa"],aligned[c+"_main"],c)
            for c in ["human_log","mouse_log","calc_logp","tpsa","prediction"]}


def verify_metrics(summary, panel, observed, estimates):
    expected, reported = [], []
    for row in summary[summary.panel.eq(panel)].itertuples():
        if row.scope == "native":
            subset = observed
        elif row.scope == "paper":
            subset = observed[observed.source_id.eq(row.source_id)]
        else:
            subset = observed[observed.category.eq(row.scope)]
        assert len(subset) == row.n
        diff = estimates.loc[subset.index,row.model] - subset.human_log
        assert int(diff.abs().le(np.log10(2)).sum()) == row.within2_count
        expected.extend([diff.abs().mean(),diff.mean()])
        reported.extend([row.mae,row.mean_signed_error])
    return check_equal(expected,reported,panel+" MAE and signed bias")


def interval_rows(cal, cal_pred, external, ext_pred):
    # Separate evaluation below; the following radius loop reads only the calibration table.
    ranks, radii = {}, {}
    for method in MODELS:
        errors = sorted(np.abs(cal.human_log.to_numpy()-cal_pred[method].to_numpy()))
        k = math.ceil((len(errors)+1)*LEVEL)
        assert len(errors)==95 and k==87
        ranks[method],radii[method] = k,errors[k-1]
    base = {"calibration":"ASAP original holdout", "n_calibration":len(cal),
            "nominal_coverage":LEVEL}
    cal_table,cover,per_item = [],[],[]
    for method in MODELS:
        q=radii[method]
        row = dict(**base,method=method,order_statistic=ranks[method],half_width_log10=q,
                   full_width_log10=2*q,point_multiply_or_divide=10**q)
        cal_table.append(row)
        points = external[["category","source_id","compound","HLM_uL_min_mg"]].copy()
        points["method"]=method
        points["point"]=10**ext_pred[method]
        points["lower"]=points.point/(10**q)
        points["upper"]=points.point*(10**q)
        points["covered"]=points.HLM_uL_min_mg.between(points.lower,points.upper)
        assert np.array_equal(points.covered,(external.human_log-ext_pred[method]).abs().le(q))
        per_item.append(points)
        groups = [("all","all",points)]
        groups.extend(("tier",name,g) for name,g in points.groupby("category"))
        groups.extend(("paper",name,g) for name,g in points.groupby("source_id"))
        for scope,group,g in groups:
            cover.append(dict(**row,scope=scope,group=group,n=len(g),hits=int(g.covered.sum()),
                              coverage=float(g.covered.mean()),mae=float(np.abs(np.log10(g.point/g.HLM_uL_min_mg)).mean())))
    return pd.DataFrame(cal_table),pd.DataFrame(cover),pd.concat(per_item)


def main():
    core_path=HERE/"core_predictions.csv"
    core=pd.read_csv(core_path,dtype={"row_id":str,"compound":str})
    metrics=pd.read_csv(HERE/"core_metrics.csv")
    assert set(core.model)==set(MODELS) and len(core)==5*(515+95+86)
    ex=external_data()
    validation={}
    for campaign in ["expansion","asap"]:
        train, held = native_data(campaign)
        calculated=predictions(train,held)
        panel=campaign+"_native"
        validation[panel]=verify_new_predictions(core,panel,held,calculated)
        validation[panel]["mae_and_bias"]=verify_metrics(metrics,panel,held,calculated)
        archive=pd.read_csv(PROJECT/"evaluation"/campaign/"compound_results.csv",dtype={"row_id":str}).set_index("row_id")
        assert set(archive.index)==set(held.row_id)
        validation[panel]["archived_affine"]=check_equal(calculated.affine,archive.loc[held.row_id,"mouse_linear"],campaign)
        if campaign=="asap":
            assert not set(ex.neutral_parent_connectivity)&(set(train.connectivity)|set(held.connectivity))
            calibrated,cal_pred = held,calculated
            external_estimates=predictions(train,ex)
            validation["asap_external"]=verify_new_predictions(core,"asap_external",ex,external_estimates)
            validation["asap_external"]["mae_and_bias"]=verify_metrics(metrics,"asap_external",ex,external_estimates)
            ar=pd.read_csv(OLD/"core_predictions.csv",dtype={"compound":str})
            ar=ar[ar.model_source.eq("asap")&ar.model.eq("mouse_linear")]
            lookup=ex[["source_id","compound"]].join(external_estimates).merge(ar,on=["source_id","compound"],validate="one_to_one")
            assert len(lookup)==86
            validation["asap_external"]["archived_affine"]=check_equal(lookup.affine,lookup.pred_log10,"external archived linear")
    c,v,detail=interval_rows(calibrated,cal_pred,ex,external_estimates)
    baseline=v[(v.scope=="tier")&(v.group=="direct")&(v.method=="affine")].iloc[0]
    old_width=pd.read_csv(OLD/"interval_calibration.csv").query("model=='mouse_linear' and nominal_coverage==0.90").iloc[0]
    check_equal([baseline.half_width_log10],[old_width.half_width_log10],"historical 90% half-width")
    assert baseline.hits==49 and baseline.n==55
    c.to_csv(HERE/"interval_calibration.csv",index=False)
    v.to_csv(HERE/"interval_external_coverage.csv",index=False)
    detail.to_csv(HERE/"interval_external_predictions.csv",index=False)
    hashes={x.name:sha256(x.read_bytes()).hexdigest() for x in [MANIFEST,core_path,HERE/"core_metrics.csv",HERE/"interval_qa.py"]}
    r={"status":"PASS","max_abs_reconstruction_differences":validation,"n_external_intervals_checked":len(detail),
       "n_native_and_external_predictions_checked":len(core),"n_aggregate_metrics_rows_checked":len(metrics),"source_hashes":hashes,
       "direct_panel":v[(v.scope=="tier")&(v.group=="direct")][["method","n","hits","coverage","point_multiply_or_divide","mae"]].to_dict("records")}
    (HERE/"interval_qa.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(v[(v.scope=="tier")&(v.group=="direct")][["method","n","hits","coverage","point_multiply_or_divide","mae"]].to_string(index=False))


if __name__=="__main__":
    main()
