"""Train prespecified interpretable calibrations and apply unchanged to test series."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, rdMolDescriptors
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EXTERNAL = PROJECT / "phase1_audit_20261208" / "冻结模型外部评估可用清单.csv"
PREDICTORS = {
    "affine": [],
    "add_logp": ["calc_logp"],
    "add_tpsa": ["tpsa"],
    "add_logp_tpsa": ["calc_logp", "tpsa"],
}
MODELS = ["mouse_identity", *PREDICTORS]
METRIC_SPECS = [("expansion", "analysis_input.csv", 3531, 515), ("asap", "asap_input.csv", 203, 95)]
N_BOOT = 5000
SEED = 20261210


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def descriptors(frame):
    inputs = frame.smiles.drop_duplicates()
    values = {}
    for s in inputs:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(s)
        values[s] = Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol)
    out = frame.copy()
    out[["calc_logp", "tpsa"]] = np.asarray([values[s] for s in frame.smiles])
    assert np.isfinite(out[["calc_logp", "tpsa"]]).all().all()
    return out


def external_panel():
    frame = pd.read_csv(EXTERNAL, dtype=str, keep_default_na=False)
    frame["smiles"] = frame["model_input_smiles"]
    frame["scaffold"] = frame["murcko_scaffold"]
    for species, col in [("human", "HLM_uL_min_mg"), ("mouse", "MLM_uL_min_mg")]:
        values = frame[col].astype(float)
        assert values.gt(0).all()
        frame[species + "_log"] = np.log10(values)
    frame["row_id"] = frame.source_id + "|" + frame.compound
    assert frame.row_id.is_unique and frame.category.value_counts().to_dict()=={
        "direct":55,"documented_conversion":27,"shared_lab":4}
    return descriptors(frame)


def fit(train, covariates):
    means = train[covariates].mean().to_numpy()
    stds = train[covariates].std(ddof=0).to_numpy()
    assert np.all(stds>0)
    z = (train[covariates].to_numpy()-means)/stds
    design = np.column_stack([np.ones(len(train)), train.mouse_log, z])
    coef,_,rank,_ = np.linalg.lstsq(design, train.human_log, rcond=None)
    assert rank == design.shape[1]
    raw_slopes = coef[2:] / stds
    return dict(intercept_unscaled=float(coef[0] - means@raw_slopes), mouse_log_slope=float(coef[1]),
                **dict(zip(covariates,raw_slopes)))


def calculate_predictions(frame, coefficients):
    value = coefficients["intercept_unscaled"] + coefficients["mouse_log_slope"]*frame.mouse_log
    for col in ["calc_logp","tpsa"]:
        if col in coefficients:
            value = value+coefficients[col]*frame[col]
    return value


def resample_weights(df):
    """Each paper keeps its observed weight. Single-paper native panels follow original evaluation."""
    rng = np.random.default_rng(SEED)
    out = np.zeros((N_BOOT,len(df)),dtype=np.float64)
    for _,idx in df.groupby("source_id",sort=True).indices.items():
        groups, ids = np.unique(df.iloc[idx].scaffold,return_inverse=True)
        samples = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=N_BOOT)
        weights = samples[:,ids]
        out[:,idx] = (len(idx)/len(df)) * weights / weights.sum(axis=1,keepdims=True)
    return out


def summarize(frame, scope, source_id):
    obs = frame.human_log.to_numpy()
    err = frame[MODELS].to_numpy() - obs[:,None]
    ae = np.abs(err)
    delta = ae - ae[:,[MODELS.index("affine")]]
    paper_scaffolds = frame[["source_id","scaffold"]].drop_duplicates().shape[0]
    if paper_scaffolds > 1:
        q = np.quantile(resample_weights(frame)@delta,[.025,.975],axis=0)
    else:
        q = np.full((2,len(MODELS)),np.nan)
    rows=[]
    for i, model in enumerate(MODELS):
        rows.append(dict(panel=frame.panel.iloc[0],scope=scope,source_id=source_id,model=model,
                         n=len(frame),papers=frame.source_id.nunique(),scaffolds=frame.scaffold.nunique(),
                         paper_scaffolds=paper_scaffolds,mae=ae[:,i].mean(),delta_vs_affine=delta[:,i].mean(),
                         delta_lo=q[0,i],delta_hi=q[1,i],within2_count=int((ae[:,i]<=np.log10(2.)).sum()),
                         mean_signed_error=err[:,i].mean(),n_improved_vs_affine=int((delta[:,i]<0).sum())))
    return rows


def main():
    panels=[]; coef_rows=[]; checks={}; paths=[EXTERNAL,HERE/"core_plan.md",Path(__file__)]
    external=external_panel()
    for campaign,filename,n_train,n_test in METRIC_SPECS:
        path=PROJECT/filename
        source=pd.read_csv(path,dtype={"row_id":str},keep_default_na=False)
        use=source[source.human_relation.eq("eq")&source.mouse_relation.eq("eq")].copy()
        for col in ["human_log","mouse_log"]:
            use[col]=use[col].astype(float)
            assert np.isfinite(use[col]).all()
        use=descriptors(use)
        train=use[use.split=="train"]
        test=use[use.split=="test"].copy()
        assert (len(train),len(test))==(n_train,n_test)
        assert not set(train.connectivity)&set(test.connectivity)
        test["category"]="native";test["source_id"]=campaign;test["compound"]=test.row_id;test["doi"]=""
        test["panel"]=campaign+"_native"
        runtime_path=PROJECT/"models"/campaign/"runtime.json"
        archive_path=PROJECT/"evaluation"/campaign/"compound_results.csv"
        runtime=json.loads(runtime_path.read_text("utf-8"))
        archive=pd.read_csv(archive_path,dtype={"row_id":str}).set_index("row_id",verify_integrity=True)
        assert set(archive.index)==set(test.row_id)
        archive=archive.loc[test.row_id]
        assert np.allclose(archive.human_log,test.human_log,rtol=0,atol=1e-12)
        assert np.allclose(archive.mouse_log,test.mouse_log,rtol=0,atol=1e-12)
        paths.extend([path,runtime_path,archive_path])
        frames=[test]
        if campaign=="asap":
            ex=external.copy()
            ex["panel"]="asap_external"
            frames.append(ex)
        for frame in frames:
            frame["training_source"]=campaign
            frame["mouse_identity"]=frame.mouse_log
        for name,cols in PREDICTORS.items():
            coeffs=fit(train,cols)
            if name=="affine":
                assert np.allclose(
                    [coeffs["intercept_unscaled"],coeffs["mouse_log_slope"]],
                    [runtime["mouse_linear_intercept"], runtime["mouse_linear_slope"]],rtol=0,atol=1e-10)
            rec=dict(training_source=campaign,model=name,n_train=n_train,**coeffs)
            for feature in ["calc_logp","tpsa","mouse_log"]:
                rec[feature+"_train_min"]=train[feature].min()
                rec[feature+"_train_max"]=train[feature].max()
                rec[feature+"_train_mean"]=train[feature].mean()
                rec[feature+"_train_std"]=train[feature].std(ddof=0)
            coef_rows.append(rec)
            for frame in frames:
                frame[name]=calculate_predictions(frame,coeffs)
        max_error=np.max(np.abs(archive.mouse_linear.to_numpy()-test.affine.to_numpy()))
        assert max_error<1e-10
        checks[campaign+"_archived_affine_max_abs_difference"]=max_error
        panels.extend(frames)
    old_path=PROJECT/"phase2_frozen_validation"/"core_predictions.csv"
    paths.append(old_path)
    old=pd.read_csv(old_path,dtype={"compound":str})
    old=old[(old.model_source=="asap")&(old.model=="mouse_linear")]
    em=old.merge(panels[-1][["source_id","compound","affine"]],on=["source_id","compound"],validate="one_to_one")
    assert len(em)==86
    checks["external_archived_affine_max_abs_difference"]=float(np.max(abs(em.affine-em.pred_log10)))
    assert checks["external_archived_affine_max_abs_difference"]<1e-10
    all_rows=pd.concat(panels,ignore_index=True)
    id_columns=["panel","training_source","source_id","doi","category","row_id","compound",
                "scaffold","human_log","mouse_log","calc_logp","tpsa"]
    long=all_rows[id_columns+MODELS].melt(id_vars=id_columns,value_vars=MODELS,var_name="model",value_name="prediction")
    assert len(long)==(515+95+86)*len(MODELS)
    assert np.isfinite(long.prediction.to_numpy()).all()
    long.to_csv(HERE/"core_predictions.csv",index=False)
    pd.DataFrame(coef_rows).to_csv(HERE/"core_coefficients.csv",index=False)
    metrics=[]
    with threadpool_limits(limits=1):
        for f in panels:
            if f.panel.iloc[0].endswith("_native"):
                metrics.extend(summarize(f,"native","ALL"))
            else:
                for cat,g in f.groupby("category"):
                    metrics.extend(summarize(g,cat,"ALL"))
                for paper,g in f.groupby("source_id"):
                    metrics.extend(summarize(g,"paper",paper))
    pd.DataFrame(metrics).to_csv(HERE/"core_metrics.csv",index=False)
    checks["plan_sha256"]=digest(HERE/"core_plan.md")
    checks["inputs_sha256"]={str(x.relative_to(PROJECT)):digest(x) for x in paths}
    checks["n_predictions"]=len(long)
    checks["rdkit"]=rdBase.rdkitVersion
    (HERE/"core_checks.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False)+"\n","utf-8")
    print(pd.DataFrame(metrics).query("model in ['affine','add_logp','add_logp_tpsa'] and scope!='paper'")
        [["panel","scope","model","n","mae","delta_vs_affine","delta_lo","delta_hi","within2_count"]].to_string(index=False))


if __name__=="__main__":
    main()
