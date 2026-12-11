"""Reconstruct native test outcomes and independently replay masked comparisons."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REPS = 5000
SEED = 20261208
PCTS = (10, 20, 40, 60, 80)
RAW_MODELS = ("gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "rf_structure", "rf_mouse", "mouse_linear")
ENCODERS = ("foundation_mouse", "foundation_structure")
PAIRS = (("gnn_mouse_direct", "gnn_structure"), ("rf_mouse", "rf_structure"),
         ("foundation_mouse", "foundation_structure"), ("gnn_mouse_direct", "mouse_linear"),
         ("gnn_mouse_residual", "mouse_linear"), ("rf_mouse", "mouse_linear"),
         ("foundation_mouse", "mouse_linear"), ("gnn_mouse_direct", "rf_mouse"))
DRIVERS = ("mouse_log", "max_train_tanimoto", "human_log")


def close(actual, expected, name, atol=3e-10):
    if not np.allclose(actual, expected, rtol=1e-8, atol=atol):
        raise AssertionError(f"{name}: {actual} != {expected}")


def read_panel(campaign, files):
    source = PROJECT / ("analysis_input.csv" if campaign == "expansion" else "asap_input.csv")
    table_path = PROJECT / "evaluation" / campaign / "compound_results.csv"
    pred_path = PROJECT / "models" / campaign / "predictions.csv"
    foundation_path = PROJECT / "foundation" / "predictions.csv"
    files.update((source, table_path, pred_path, foundation_path))
    source_rows = pd.read_csv(source, dtype={"row_id": str})
    quantitative = source_rows[source_rows.human_relation.eq("eq") & source_rows.mouse_relation.eq("eq")
                               & np.isfinite(source_rows.human_log) & np.isfinite(source_rows.mouse_log)]
    training = quantitative[quantitative.split.eq("train")]
    panel = quantitative[quantitative.split.eq("test")].set_index("row_id", verify_integrity=True).sort_index()
    assert set(training.connectivity).isdisjoint(panel.connectivity)
    expected = 515 if campaign == "expansion" else 95
    assert len(panel) == expected and len(training) == (3531 if campaign == "expansion" else 203)
    native = pd.read_csv(table_path, dtype={"row_id":str}).set_index("row_id", verify_integrity=True)
    assert set(native.index) == set(panel.index)
    native = native.loc[panel.index]
    assert native.structure_key.equals(panel.structure_key)
    close(native[["human_log","mouse_log"]], panel[["human_log","mouse_log"]], "native labels")
    seeds = pd.read_csv(pred_path,dtype={"row_id":str})
    relevant = seeds[seeds.row_id.isin(panel.index) & seeds.model.isin(RAW_MODELS)]
    assert relevant.split.eq("test").all() and relevant.dataset.eq(campaign).all()
    assert not relevant.duplicated(["row_id","model","seed"]).any()
    assert (relevant.structure_key.to_numpy()==panel.loc[relevant.row_id].structure_key.to_numpy()).all()
    for model, model_rows in relevant.groupby("model"):
        expected_seeds = {-1} if model=="mouse_linear" else {17,41,79}
        assert set(model_rows.seed)==expected_seeds and len(model_rows)==expected*len(expected_seeds)
    averaged = relevant.pivot_table(index="row_id",columns="model", values="prediction",aggfunc="mean").loc[panel.index]
    for model in RAW_MODELS:
        close(averaged[model],native[model],model)
        panel[model] = averaged[model]
    coeff = np.linalg.lstsq(np.column_stack((training.mouse_log,np.ones(len(training)))),
                            training.human_log,rcond=None)[0]
    close(coeff[0]*panel.mouse_log+coeff[1],panel.mouse_linear,"training-only mouse calibration")
    foundation = pd.read_csv(foundation_path,dtype={"row_id":str})
    foundation = foundation[foundation.dataset.eq(campaign)].set_index("row_id", verify_integrity=True)
    assert set(foundation.index)==set(panel.index)
    foundation = foundation.loc[panel.index]
    assert panel.structure_key.equals(foundation.structure_key)
    close(foundation[["human_log","mouse_log"]],panel[["human_log","mouse_log"]],"foundation labels")
    panel[list(ENCODERS)] = foundation[list(ENCODERS)]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    reference_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in training.smiles.unique()]
    panel["max_train_tanimoto"] = [max(DataStructs.BulkTanimotoSimilarity(
        generator.GetFingerprint(Chem.MolFromSmiles(s)),reference_fps)) for s in panel.smiles]
    close(panel.max_train_tanimoto,native.max_train_tanimoto,"training-only structural similarities")
    return panel


def key(frame):
    columns = ["campaign","mechanism","driver","direction","strength","missing_rate"]
    frame = frame.copy()
    # Numeric percentages are used for exact row keys regardless of CSV precision.
    frame["missing_rate"] = (frame.missing_rate*100).round().astype(int)
    return frame, columns


def replay(campaign, index, panel, contrasts, models, diag):
    names = list(dict.fromkeys(contrasts.index.get_level_values("model").tolist()
                              +contrasts.index.get_level_values("reference").tolist()
                              +models.index.get_level_values("model").tolist()))
    if "median_offset" in names:
        panel["median_offset"]=pd.read_csv(PROJECT/"evaluation"/campaign/"compound_results.csv",
              dtype={"row_id":str}).set_index("row_id").loc[panel.index,"median_offset"]
    if "train_median" in names:
        panel["train_median"]=pd.read_csv(PROJECT/"evaluation"/campaign/"compound_results.csv",
              dtype={"row_id":str}).set_index("row_id").loc[panel.index,"train_median"]
    n=len(panel)
    ranks=np.column_stack([(rankdata(panel[col],method="average")-1)/(n-1) for col in DRIVERS])
    ordered_names={name:i for i,name in enumerate(names)}
    outcomes=panel.human_log.to_numpy()
    fore=panel[names].to_numpy()
    losses=np.abs(fore-outcomes[:,None])
    pairs=np.array([[ordered_names[a],ordered_names[b]] for a,b in PAIRS])
    gap=np.abs(fore[:,pairs[:,0]]-fore[:,pairs[:,1]])
    effect=losses[:,pairs[:,0]]-losses[:,pairs[:,1]]
    # Each hidden record can attain both limits for the paired effect, using
    # the two predicted outcomes themselves. This holds on the log scale.
    low_extreme=np.minimum(-gap,gap)
    high_extreme=np.maximum(-gap,gap)
    assert np.all(effect>=low_extreme-1e-12) and np.all(effect<=high_extreme+1e-12)
    features=np.column_stack((ranks,losses,effect,gap))
    totals=features.sum(axis=0)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,index]))
    # Independent Gumbel implementation of weighted order sampling.
    gumbel=-np.log(-np.log(rng.random((n,REPS)).T))
    schema=[("MCAR","none","random",1)]
    for i,driver in enumerate(DRIVERS):
        for direction in ("low","high"):
            for strength in (4,16):
                schema.append(("MNAR" if driver=="human_log" else "MAR",driver,direction,strength))
    mcar=[]
    for mechanism,driver,direction,strength in schema:
        score=gumbel
        if strength>1:
            signed=ranks[:,DRIVERS.index(driver)] if direction=="high" else 1-ranks[:,DRIVERS.index(driver)]
            score=gumbel+np.log(strength)*signed
        hidden_order=np.argsort(-score,axis=1)
        hidden_totals=np.zeros((REPS,features.shape[1]))
        previous_k=0
        for pct in PCTS:
            k=(n*pct+50)//100
            obs=n-k
            # Sum disjoint slices of the ordered records separately; masks are nested.
            for start in range(0,REPS,125):
                stop=min(REPS,start+125)
                sample=hidden_order[start:stop,previous_k:k]
                hidden_totals[start:stop]+=features[sample].sum(axis=1)
            previous_k=k
            observed=(totals[None,:]-hidden_totals)/obs
            identity=(campaign,mechanism,driver,direction,strength,pct)
            diagnostic=diag.loc[identity]
            assert diagnostic.n_hidden==k and diagnostic.n_observed==obs and diagnostic.n_total==n
            masked_ids=panel.index[np.sort(hidden_order[0,:k])]
            assert sha256("|".join(masked_ids).encode("utf-8")).hexdigest()==diagnostic.replicate0_hidden_ids_sha256
            for j,col in enumerate(DRIVERS):
                close(hidden_totals[:,j].mean()/k,diagnostic[f"hidden_{col}_rank"],"hidden rank mean")
                close(observed[:,j].mean(),diagnostic[f"observed_{col}_rank"],"retained rank mean")
                if col==driver:
                    difference=diagnostic[f"hidden_{col}_rank"]-diagnostic[f"observed_{col}_rank"]
                    assert difference*(1 if direction=="high" else -1)>0
            offset=3
            for j,name in enumerate(names):
                summary=models.loc[(*identity,name)]
                sample=observed[:,offset+j]
                mean=losses[:,j].mean()
                close([summary.full_mae,summary.mean_observed_mae,summary.bias],[mean,sample.mean(),sample.mean()-mean],"MAE")
                close([summary.observed_mae_q025,summary.observed_mae_q975],np.quantile(sample,[.025,.975]),"MAE distribution")
                close(summary.observed_mae_sd,sample.std(ddof=1),"MAE replicate SD")
            offset+=len(names)
            for j,(a,b) in enumerate(PAIRS):
                q=contrasts.loc[(*identity,a,b)]
                sample=observed[:,offset+j]
                population=effect[:,j].mean()
                low=(obs*sample-hidden_totals[:,offset+len(PAIRS)+j])/n
                high=(obs*sample+hidden_totals[:,offset+len(PAIRS)+j])/n
                assert (low<=population+1e-11).all() and (population<=high+1e-11).all()
                count=int(np.count_nonzero(sample*population<0))
                resolved=int(np.count_nonzero(high<0 if population<0 else low>0))
                close([q.full_delta,q.mean_observed_delta,q.bias],
                      [population,sample.mean(),sample.mean()-population],"paired effects")
                close([q.observed_delta_q025,q.observed_delta_q975],np.quantile(sample,[.025,.975]),"effect distribution")
                close(q.observed_delta_sd,sample.std(ddof=1),"replicate SD")
                close([q.bound_lower_mean,q.bound_upper_mean,q.bound_width_mean],[low.mean(),high.mean(),(high-low).mean()],"ID bounds")
                assert q.reversal_count==count and q.tie_count==np.count_nonzero(sample==0)
                assert q.sign_identified_count==resolved
                p=count/REPS
                close([q.reversal_rate,q.reversal_mcse,q.sign_identified_rate],
                      [p,np.sqrt(p*(1-p)/REPS),resolved/REPS],"reversal rate / sampling error")
                if mechanism=="MCAR":
                    # Exact variance for an unweighted sample mean without replacement.
                    finite_sd=np.std(effect[:,j],ddof=1)*np.sqrt((1-obs/n)/obs)
                    z=(sample.mean()-population)/(finite_sd/np.sqrt(REPS))
                    ratio=sample.std(ddof=1)/finite_sd
                    assert abs(z)<6 and .92<ratio<1.08
                    width_mean=2*(k/n)*gap[:,j].mean()
                    width_se=(2*k/n)*gap[:,j].std(ddof=1)*np.sqrt((1-k/n)/k/REPS)
                    if width_se>1e-14: assert abs((high-low).mean()-width_mean)<6*width_se
                    mcar.append((abs(z),abs(ratio-1)))
    return {"n":n,"cells":len(schema)*len(PCTS),"model_rows_checked":len(schema)*len(PCTS)*len(names),
            "paired_contrast_rows_checked":len(schema)*len(PCTS)*len(PAIRS),"MCAR_max_abs_z_for_mean":max(a for a,_ in mcar),
            "MCAR_max_relative_SD_error":max(b for _,b in mcar)}


def main():
    files=set()
    def load_table(name,more):
        p=HERE/name
        files.add(p)
        frame,columns=key(pd.read_csv(p,keep_default_na=False))
        return frame.set_index(columns+more,verify_integrity=True).sort_index()
    contrasts=load_table("contrast_sensitivity.csv",["model","reference"])
    models=load_table("model_mae.csv",["model"])
    diagnostics=load_table("mechanism_diagnostics.csv",[])
    released_path=HERE/"complete_panel.csv"
    released=pd.read_csv(released_path,dtype={"row_id":str})
    files.add(released_path)
    summary={}
    for index,campaign in enumerate(("expansion","asap")):
        panel=read_panel(campaign,files)
        source_rows=released[released.campaign.eq(campaign)].set_index("row_id",verify_integrity=True).sort_index()
        assert panel.index.equals(source_rows.index) and panel.structure_key.equals(source_rows.structure_key)
        required=list(DRIVERS)+list(RAW_MODELS)+list(ENCODERS)
        close(panel[required],source_rows[required],"published complete panel")
        summary[campaign]=replay(campaign,index,panel,contrasts,models,diagnostics)
    assert len(contrasts)==sum(obj["paired_contrast_rows_checked"] for obj in summary.values())
    assert len(models)==sum(obj["model_rows_checked"] for obj in summary.values())
    assert len(diagnostics)==sum(obj["cells"] for obj in summary.values())
    files.update([HERE/"analysis_plan.md",Path(__file__).resolve()])
    report={"status":"PASS","seed":SEED,"replicates":REPS,"campaigns":summary,
            "verification":"Raw test-label and identity joins, seed ensemble replay, training-only structural similarity, independent weighted order and mask outcomes, finite-population MCAR variance and mean, all aggregate contrasts and bounds.",
            "sha256":{str(p.relative_to(PROJECT)):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}
    (HERE/"independent_qa.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
