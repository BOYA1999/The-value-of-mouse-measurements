"""Reconstruct the four independently named parents and run unchanged source models."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from prepare_data import structures
from reproduce import HUMAN_SHIFT, MOUSE_SHIFT

MODELS = ["gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "rf_structure",
          "rf_mouse", "mouse_linear", "median_offset"]
SUBS = {"hydrogen": "", "ethyl": "(CC)", "methyl": "(C)", "methoxy": "(OC)"}
N_ALKYL = {"cycloheptyl": "C3CCCCCC3", "cyclooctyl": "C3CCCCCCC3",
           "n-hexyl": "CCCCCC", "adamantan-1-yl": "C34CC5CC(CC(C5)C3)C4"}


def prepare():
    ledger = pd.read_csv(HERE / "table3.csv")
    rows = []
    for item in ledger.dropna(subset=["kancharla2015_id"]).itertuples():
        # Ring B is traversed in the order C2-C3-C4-C5-N1.
        smiles = ("c1cc[nH]c1-c2c" + SUBS[item.ringB_C3] + "c" + SUBS[item.ringB_C4]
                  + "c(C=N" + N_ALKYL[item.imine_N_substituent] + ")[nH]2")
        canonical, _, connectivity, scaffold = structures(smiles)
        mol = Chem.MolFromSmiles(canonical)
        aromatic_pyrrole = Chem.MolFromSmarts("[nH]1cccc1")
        assert len(mol.GetSubstructMatches(aromatic_pyrrole)) == 2
        assert mol.HasSubstructMatch(Chem.MolFromSmiles(N_ALKYL[item.imine_N_substituent]))
        rows.append(dict(dataset="kumar", split="external", row_id="Kumar-" + item.codename,
                         paper_compound=item.paper_compound, codename=item.codename,
                         kancharla2015_id=int(item.kancharla2015_id), smiles=canonical,
                         structure_key=Chem.MolToInchiKey(mol), connectivity=connectivity,
                         formula=rdMolDescriptors.CalcMolFormula(mol), scaffold=scaffold,
                         human_uL_min_mg=item.human_uL_min_mg, mouse_uL_min_mg=item.mouse_uL_min_mg,
                         human_log=np.log10(item.human_uL_min_mg), mouse_log=np.log10(item.mouse_uL_min_mg),
                         human_relation="eq", mouse_relation="eq"))
    verified = pd.DataFrame(rows)
    assert len(ledger) == 13 and len(verified) == verified.connectivity.nunique() == 4
    overlaps = []
    for filename in ["analysis_input.csv", "asap_input.csv", "evaluation/primary_audit/rsc_verified_input.csv",
                     "extension/external/verified_input.csv"]:
        known = set(pd.read_csv(ROOT / filename, usecols=["connectivity"]).connectivity)
        shared = verified[verified.connectivity.isin(known)]
        overlaps.append(dict(other=filename, n_verified=len(verified), n_overlapping=len(shared)))
        if len(shared):
            raise ValueError(f"Structure overlap with {filename}: {shared.codename.tolist()}")
    pd.DataFrame(overlaps).to_csv(HERE / "identity_overlap.csv", index=False)
    verified.to_csv(HERE / "verified_input.csv", index=False)
    return verified


def run():
    verified = prepare()
    metrics = []
    for source in ["expansion", "asap"]:
        output = HERE / f"{source}_predictions.csv"
        subprocess.run([sys.executable, str(ROOT / "models/predict_frozen.py"),
                        "--source", str(ROOT / "models" / source), "--input", str(HERE / "verified_input.csv"),
                        "--split", "external", "--output", str(output), "--paired-support", "--models", *MODELS,
                        "--mouse-in-shift", str(MOUSE_SHIFT if source == "expansion" else 0.0),
                        "--human-out-shift", str(-HUMAN_SHIFT if source == "expansion" else 0.0)], check=True)
        predictions = pd.read_csv(output)
        assert len(predictions) == 4 * len(MODELS) and np.isfinite(predictions.prediction).all()
        for model, data in predictions.groupby("model"):
            errors = data.prediction - data.human_log
            metrics.append(dict(source=source, model=model, n=len(data), scaffolds=verified.scaffold.nunique(),
                                mae=errors.abs().mean(), mean_signed_error=errors.mean(),
                                within_twofold=(errors.abs() <= np.log10(2)).mean()))
    summary = pd.DataFrame(metrics)
    summary.to_csv(HERE / "metrics.csv", index=False)
    print(summary.pivot(index="source", columns="model", values="mae").round(4).to_string())


if __name__ == "__main__":
    run()
