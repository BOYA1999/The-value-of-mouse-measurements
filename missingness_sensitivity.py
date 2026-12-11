"""Partial identification of policy differences when the human assay is missing."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
def run():
    rows = pd.read_csv(ROOT/"bounds"/"test_policy_rows.csv")
    result = []
    for name, subset in rows.groupby("dataset"):
        input_path = "asap_input.csv" if name=="asap" else "analysis_input.csv"
        ds = pd.read_csv(ROOT/input_path).query("split == 'test'").set_index("row_id")
        known = subset[subset.human_relation.isin(["eq","lt","gt"])]
        assert len(known)==ds.human_relation.isin(["eq","lt","gt"]).sum()
        predictions = pd.read_csv(ROOT/"models"/name/"predictions.csv")
        wide = predictions.pivot_table(index="row_id",columns="model",values="prediction",aggfunc="mean")
        missing = ds[ds.human_relation.eq("missing")].join(wide[["gnn_structure","gnn_mouse_direct"]])
        available = missing.mouse_relation.eq("eq")
        assert missing.gnn_structure.notna().all() and missing.loc[available,"gnn_mouse_direct"].notna().all()
        difference = (missing.gnn_mouse_direct-missing.gnn_structure).abs().where(available,0.)
        changed = difference.gt(1e-12)
        n = len(known)+len(missing)
        low = known.delta_mae_inf.sum()
        high = known.delta_mae_sup.sum()
        imprecise = known[known.human_relation.ne("eq")]
        possible = (imprecise.policy_prediction-imprecise.gnn_structure).abs().sum()
        low_relaxed = low-imprecise.delta_mae_inf.sum()-possible-difference.sum()
        high_relaxed = high-imprecise.delta_mae_sup.sum()+possible+difference.sum()
        if not len(known) or not any(changed):
            raise ValueError("Insufficient evidence for the missingness sensitivity")
        result.append(dict(dataset=name,all_structures=len(ds),informative_human=len(known),missing_human=len(missing),
            missing_with_modified_prediction=int(changed.sum()),excluded_nonpositive_or_invalid=len(ds)-n,evaluable_universe=n,
            known_delta_inf=low/len(known),known_delta_sup=high/len(known),
            full_delta_inf=(low-difference.sum())/n,full_delta_sup=(high+difference.sum())/n,
            full_delta_inf_ignoring_all_bounds=low_relaxed/n,full_delta_sup_ignoring_all_bounds=high_relaxed/n,
            tipping_mean_harm_missing_changed_best_known=-low/changed.sum(),tipping_mean_harm_missing_changed_worst_known=-high/changed.sum(),
            max_possible_mean_harm_missing_changed=difference.sum()/changed.sum()))
    pd.DataFrame(result).to_csv(ROOT/"missingness_sensitivity.csv",index=False)

if __name__=="__main__":
    run()

