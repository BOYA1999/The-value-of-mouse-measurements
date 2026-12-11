"""Independent recalculation from Kumar et al., ACS Infect. Dis., Table 3, DOI 10.1021/acsinfecdis.4c00659."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KAR = [425,457,458,790,647,648,651,675,676,677,718,719,720]
HUMAN = [79.3,105,82.1,34.0,15.2,30.7,18.1,11.3,24.4,16.2,22.5,29.1,14.8]
MOUSE = [136,101,139,69.5,67.5,123,127,86.4,113,132,143,12.8,56.5]


def main():
    rows = []
    for name in ("expansion","asap"):
        pars = json.loads((ROOT/"models"/name/"runtime.json").read_text())
        x = np.log10(MOUSE)+(np.log10(3.915) if name=="expansion" else 0.)
        y = np.log10(HUMAN)
        shift = np.log10(1.17) if name=="expansion" else 0.
        for model,pred in [("mouse_linear",x*pars["mouse_linear_slope"]+pars["mouse_linear_intercept"]),
                           ("median_offset",x+pars["median_offset"])]:
            for i,(p,target) in enumerate(zip(pred-shift,y)):
                rows.append(dict(source=name,model=model,paper_id=i+1,codename=f"KAR{KAR[i]}",
                                 human_uL_min_mg=HUMAN[i],mouse_uL_min_mg=MOUSE[i],prediction_log10=p,
                                 absolute_error=abs(p-target),within_twofold=(abs(p-target)<=np.log10(2))))
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE/"crosscheck_predictions.csv",index=False)
    print(frame.groupby(["source","model"]).absolute_error.mean())


if __name__=="__main__":
    main()

