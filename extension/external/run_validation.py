"""Score both independent panels with frozen source weights and audited source units."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from reproduce import HUMAN_SHIFT, MOUSE_SHIFT

MODELS=["gnn_structure","gnn_mouse_direct","gnn_mouse_residual","rf_structure","rf_mouse","mouse_linear","median_offset"]
PAIRS=[("gnn_mouse_direct","gnn_structure"),("gnn_mouse_residual","gnn_structure"),("rf_mouse","rf_structure"),
       ("gnn_mouse_direct","mouse_linear"),("gnn_mouse_residual","mouse_linear"),("rf_mouse","mouse_linear")]

def stereo_inputs(panel):
    variants=[]
    for row in panel[panel.unassigned_centers.gt(0)].itertuples():
        isomers=EnumerateStereoisomers(Chem.MolFromSmiles(row.smiles))
        smiles=sorted(Chem.MolToSmiles(mol,isomericSmiles=True) for mol in isomers)
        assert len(smiles)==4
        for i,smi in enumerate(smiles):
            new=panel.loc[panel.row_id.eq(row.row_id)].copy()
            new["row_id"]=row.row_id+f"-isomer{i+1}"
            new["smiles"]=smi
            new["structure_key"]=Chem.MolToInchiKey(Chem.MolFromSmiles(smi))
            variants.append(new)
    return pd.concat([panel,*variants],ignore_index=True)

def frozen(source,files):
    output=HERE/f"{source}_predictions.csv"
    subprocess.run([sys.executable,str(PROJECT/"models/predict_frozen.py"),"--input",str(files),"--split","external",
            "--source",str(PROJECT/"models"/source),"--output",str(output),"--models",*MODELS,
            "--mouse-in-shift",str(MOUSE_SHIFT if source=="expansion" else 0),
            "--human-out-shift",str(-HUMAN_SHIFT if source=="expansion" else 0),"--paired-support"],check=True)
    return pd.read_csv(output)

def summarize(panel,preds,source):
    observed=panel.human_log.to_numpy()
    metrics,contrasts,stereo=[],[],[]
    clusters,labels=pd.factorize(panel.scaffold,sort=True)
    draws=np.random.default_rng(20261129).multinomial(len(labels),np.full(len(labels),1/len(labels)),size=5000)
    counts=draws[:,clusters]
    def interval(vector):
        return np.quantile((counts@vector)/counts.sum(axis=1),[.025,.975])
    view=preds.pivot(index="row_id",columns="model",values="prediction").loc[panel.row_id]
    assert np.isfinite(view.to_numpy()).all()
    absolute={model:np.abs(view[model].to_numpy()-observed) for model in MODELS}
    headers={"dataset":panel.dataset.iloc[0],"source":source,"n":len(panel),"scaffolds":len(labels)}
    headers["role"]="strict" if headers["dataset"]=="wuitschik" else "connectivity-only representation sensitivity"
    for model in MODELS:
        estimate=view[model].to_numpy()
        abs_error=absolute[model]
        lo,hi=interval(abs_error)
        metrics.append(dict(**headers,model=model,mae=abs_error.mean(),mae_ci_low=lo,mae_ci_high=hi,
                            within_twofold=np.mean(abs_error<=np.log10(2)),spearman=spearmanr(estimate,observed).statistic,
                            mean_signed_error=np.mean(estimate-observed)))
    for method,reference in PAIRS:
        diffs=absolute[method]-absolute[reference]
        lo,hi=interval(diffs)
        contrasts.append(dict(**headers,model=method,reference=reference,mae_difference=np.mean(diffs),ci_low=lo,ci_high=hi))
    if headers["dataset"]=="blaser":
        for model in MODELS:
            per_id=[]
            for row in panel.itertuples():
                use=preds.row_id.str.startswith(row.row_id+"-isomer") if row.unassigned_centers else preds.row_id.eq(row.row_id)
                per_id.append(np.abs(preds.loc[use&preds.model.eq(model),"prediction"].to_numpy()-row.human_log))
            stereo.append(dict(**headers,model=model,mean_per_compound_minimum_absolute_error=np.mean([x.min() for x in per_id]),
                               mean_per_compound_maximum_absolute_error=np.mean([x.max() for x in per_id]),
                               maximum_within_compound_absolute_error_span=max(np.ptp(x) for x in per_id)))
    return metrics,contrasts,stereo

def main():
    subprocess.run([sys.executable,str(HERE/"prepare_panels.py")],check=True)
    panel=pd.read_csv(HERE/"verified_input.csv")
    files=HERE/"prediction_inputs.csv"
    bridge=pd.read_csv(HERE/"bridge_input.csv")
    pd.concat([stereo_inputs(panel),bridge],ignore_index=True).to_csv(files,index=False)
    metrics,contrasts,stereo,univariate,univariate_rows=[],[],[],[],[]
    facts=pd.read_csv(HERE/"source_pairs.csv").query("human_uL_min_mg>0 and mouse_uL_min_mg>0")
    for source in ("expansion","asap"):
        preds=frozen(source,files)
        for _,group in panel.groupby("dataset"):
            m,c,s=summarize(group,preds,source)
            metrics.extend(m)
            contrasts.extend(c)
            stereo.extend(s)
        full_w=pd.concat([panel.loc[panel.dataset.eq("wuitschik")],bridge],ignore_index=True)
        bridge_metrics,_,_=summarize(full_w,preds,source)
        for row in bridge_metrics:
            row["role"]="catalogue encoding for achiral bridged reference included"
        pd.DataFrame(bridge_metrics).to_csv(HERE/f"{source}_bridge_sensitivity.csv",index=False)
        params=json.loads((PROJECT/"models"/source/"runtime.json").read_text())
        for dataset,table in facts.groupby("dataset"):
            x=np.log10(table.mouse_uL_min_mg.to_numpy())+(MOUSE_SHIFT if source=="expansion" else 0)
            y=np.log10(table.human_uL_min_mg.to_numpy())
            for model,est in (("mouse_linear",params["mouse_linear_intercept"]+params["mouse_linear_slope"]*x),
                              ("median_offset",x+params["median_offset"])):
                est=est-(HUMAN_SHIFT if source=="expansion" else 0)
                err=est-y
                univariate.append(dict(source=source,dataset=dataset,n=len(y),model=model,mae=np.abs(err).mean(),
                                       within_twofold=np.mean(np.abs(err)<=np.log10(2)),spearman=spearmanr(est,y).statistic))
                for i,num in enumerate(table.paper_compound):
                    univariate_rows.append(dict(source=source,dataset=dataset,paper_compound=num,model=model,
                                                human_log=y[i],prediction=est[i]))
    pd.DataFrame(metrics).to_csv(HERE/"external_metrics.csv",index=False)
    pd.DataFrame(contrasts).to_csv(HERE/"external_contrasts.csv",index=False)
    pd.DataFrame(stereo).to_csv(HERE/"blaser_stereo_sensitivity.csv",index=False)
    pd.DataFrame(univariate).to_csv(HERE/"all_positive_mouse_only.csv",index=False)
    pd.DataFrame(univariate_rows).to_csv(HERE/"all_positive_mouse_predictions.csv",index=False)
    print(pd.DataFrame(metrics).pivot(index="model",columns=["dataset","source"],values="mae").round(4))

if __name__=="__main__":
    main()
