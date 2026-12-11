from pathlib import Path
from collections import Counter
import re
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent
SPECS = {"expansion": ("SMILES", "HLM CLint", "MLM CLint"), "asap": ("CXSMILES", "HLM", "MLM")}


def measurement(text, asap):
    if pd.isna(text) or not str(text).strip():
        return "missing", np.nan
    match = re.fullmatch(r"\s*([<>]?)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*", str(text))
    if not match:
        raise ValueError(f"Unexpected measurement: {text}")
    operator, amount = match.group(1), float(match.group(2))
    if amount == 0 and not asap:
        return ("lt_zero" if operator == "<" else "zero"), np.nan
    if asap and amount < 10:
        return "lt", 1.0
    if amount <= 0:
        raise ValueError(f"Negative measurement: {text}")
    return {"": "eq", "<":"lt", ">":"gt"}[operator], np.log10(amount)


def structures(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"Unparsed or multicomponent molecule: {text}")
    smiles = Chem.MolToSmiles(mol)
    stereo_key = Chem.MolToCXSmiles(mol, Chem.SmilesWriteParams(), Chem.CXSmilesFields.CX_ENHANCEDSTEREO)
    connectivity = Chem.MolToInchiKey(mol).split("-")[0]
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "ACYCLIC"
    return smiles, stereo_key, connectivity, scaffold


def run(dataset):
    if dataset == "expansion":
        folder = ROOT / "data" / dataset
        source = pd.read_csv(folder / "expansion_data_raw.csv", dtype=str)
        partition = pd.concat([pd.read_csv(folder / f"expansion_data_{s}.csv", usecols=["Molecule Name"]).assign(split=s) for s in ["train", "test"]])
        source = source.merge(partition, on="Molecule Name", validate="1:1", how="inner")
    else:
        source = pd.read_csv(ROOT / "data/external/ADMET.csv", dtype=str)
        source["split"] = source.Set.str.lower()
    print(dataset, len(source), flush=True)
    scol, hcol, mcol = SPECS[dataset]
    rows = []
    for _, rec in source.iterrows():
        s, identity, conn, scaf = structures(rec[scol])
        hrel, hl = measurement(rec[hcol], dataset == "asap")
        mrel, ml = measurement(rec[mcol], dataset == "asap")
        rows.append(dict(dataset=dataset, split=rec["split"], row_id=rec["Molecule Name"], smiles=s,
                         structure_key=identity, connectivity=conn, scaffold=scaf,
                         human_log=hl, mouse_log=ml, human_relation=hrel, mouse_relation=mrel,
                         human_raw=rec[hcol], mouse_raw=rec[mcol]))
    df = pd.DataFrame(rows).sort_values(["split","row_id"])
    train_keys = set(df.loc[df.split.eq("train"), "connectivity"])
    cross = df.split.eq("test") & df.connectivity.isin(train_keys)
    df["action"] = np.where(cross, "excluded_training_connectivity", "included")
    result = []
    for (_, key), part in df.loc[~cross].groupby(["split","structure_key"], sort=False):
        paired = part[part.human_relation.eq("eq") & part.mouse_relation.eq("eq")]
        if len(paired):
            rec = paired.iloc[0].copy()
            rec["human_log"] = paired.human_log.median()
            rec["mouse_log"] = paired.mouse_log.median()
        else:
            rank = part.human_relation.eq("eq").astype(int)*8 + part.mouse_relation.eq("eq").astype(int)*4 + part.human_log.notna().astype(int)*2 + part.mouse_log.notna().astype(int)
            rec = part.loc[rank.idxmax()].copy()
        df.loc[part.index, "representative_id"] = rec["row_id"]
        df.loc[part.index.difference([rec.name]),"action"] = "grouped_same_structure"
        rec["n_source_with_identity"] = len(part)
        rec["paired_exact_replicates"] = len(paired)
        rec["contributing_pair_ids"] = "|".join(paired.row_id)
        result.append(rec)
    cleaned = pd.DataFrame(result).drop(columns=["action","human_raw","mouse_raw"])
    out = "analysis_input.csv" if dataset == "expansion" else "asap_input.csv"
    cleaned.to_csv(ROOT / out,index=False)
    df.to_csv(ROOT / f"{dataset}_audit.csv",index=False)
    for sp, p in cleaned.groupby("split"):
        elig=p[p.human_relation.eq("eq")&p.mouse_relation.eq("eq")]
        print(sp,len(p),len(elig),elig.scaffold.nunique(),flush=True)
    print(df.action.value_counts(),flush=True)
    return cleaned

if __name__ == "__main__":
    source = run("expansion")
    independent = run("asap")
    overlap = sorted(set(source.connectivity) & set(independent.connectivity))
    pd.DataFrame({"shared_connectivity": overlap}).to_csv(ROOT/"cross_campaign_identity.csv",index=False)
    print("Cross-campaign shared connectivities:",len(overlap))
