"""Compare deterministic assay orders on the same masked GNN test outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_audit import CAMPAIGNS, ROOT, inputs, reveal

HERE = Path(__file__).resolve().parent


def main():
    records = []
    for dataset in CAMPAIGNS:
        raw = inputs(dataset, "GNN")
        test = raw.loc[raw.mouse_available & raw.human_relation.eq("eq")].copy()
        pred = pd.read_csv(ROOT / "models" / dataset / "predictions.csv")
        linear = pred.loc[pred.model.eq("mouse_linear") & pred.split.eq("test")].groupby("row_id").prediction.mean()
        test = test.join(linear.rename("mouse_only"),on="row_id").sort_values("row_id").reset_index(drop=True)
        assert test.mouse_only.notna().all()
        test["structure_mouse_linear_gap"] = (test.baseline-test.mouse_only).abs()
        test["predicted_human_clearance"] = test.policy
        # Round-robin scaffold representation with high disagreement first within each scaffold.
        test["scaffold"] = test.scaffold.fillna("")
        by_scaffold = test.sort_values(["w","row_id"],ascending=[False,True],kind="stable")
        by_scaffold["layer"] = by_scaffold.groupby("scaffold", sort=False).cumcount()
        rr = by_scaffold.sort_values(["layer","w","row_id"],ascending=[True,False,True],kind="stable")
        orders = {col:test.sort_values([col,"row_id"],ascending=[False,True],kind="stable").index.to_numpy()
                  for col in ("w","structure_mouse_linear_gap","predicted_human_clearance")}
        orders["scaffold_round_robin_then_w"] = rr.index.to_numpy()
        y = test.human_log.to_numpy()
        delta = np.abs(test.policy.to_numpy()-y)-np.abs(test.baseline.to_numpy()-y)
        for method, order in orders.items():
            lo, hi, first = reveal(order,test.w.to_numpy(),delta)
            quarter = int(np.ceil(.25*len(y)))
            records.append(dict(dataset=dataset,ordering=method,n=len(y),first_k=first,
                                k_quarter=quarter,width_at_quarter=(hi-lo)[quarter],
                                n_scaffolds_at_quarter=test.iloc[order[:quarter]].scaffold.nunique()))
    results = pd.DataFrame(records)
    results.to_csv(HERE/"alternative_orders.csv",index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

