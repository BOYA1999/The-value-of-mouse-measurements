"""Apply existing source-model weights on target structures without fitting."""
import argparse
import json
import os
from pathlib import Path

from fit import (GraphRegressor, MODES, chunks, features, joblib, neural_predict, np, pack, pd, put, torch)


def predict(a):
    meta = json.loads((a.source/"runtime.json").read_text(encoding="utf-8"))
    if not meta["complete"]:
        raise ValueError("Source fit not complete")
    data = pd.read_csv(a.input,dtype={"row_id":str,"structure_key":str})
    keep = data.split.eq(a.split) & data.mouse_relation.eq("eq") & np.isfinite(data.mouse_log)
    if a.paired_support:
        keep &= data.human_relation.eq("eq") & np.isfinite(data.human_log)
    data = data[keep].reset_index(drop=True)
    if not len(data):
        raise ValueError("No eligible target rows")
    source_units = data.mouse_log.to_numpy()+a.mouse_in_shift
    gs = [features(s) for s in data.smiles]
    x = np.asarray([np.concatenate((g[4],g[3])) for g in gs],dtype=np.float32)
    ids = np.arange(len(data))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    batches = [(b,pack(gs,b,device)) for b in chunks(ids,meta["config"]["batch_size"])]
    output = []
    for model in a.models:
        preds = []
        if model=="mouse_linear":
            preds = [meta["mouse_linear_intercept"]+meta["mouse_linear_slope"]*source_units]
        elif model=="median_offset":
            preds = [source_units+meta["median_offset"]]
        else:
            for seed in meta["config"]["seeds"]:
                weights = a.source/"weights"
                if model in MODES:
                    ck = torch.load(weights/f"{model}_{seed}.pt",map_location=device,weights_only=True)
                    net = GraphRegressor().to(device)
                    net.load_state_dict(ck["state"])
                    preds.append(neural_predict(net,model,ck["stats"],batches,source_units,device))
                else:
                    forest = joblib.load(weights/f"{model}_{seed}.joblib")
                    feats = np.column_stack((x,source_units)) if model=="rf_mouse" else x
                    preds.append(forest.predict(feats))
        sub = data[["dataset","split","row_id","structure_key","scaffold","human_log","mouse_log",
                    "human_relation","mouse_relation"]].copy()
        sub["model"] = model
        sub["prediction"] = np.mean(preds,axis=0)+a.human_out_shift
        output.append(sub)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    put(pd.concat(output),a.output)
    print(f"Saved {len(data)} target structures for {len(output)} frozen models to {a.output}")


if __name__=="__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--split",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--models",nargs="+",default=["gnn_mouse_direct","gnn_mouse_residual","rf_mouse","mouse_linear","median_offset"])
    p.add_argument("--mouse-in-shift",type=float,default=0.)
    p.add_argument("--human-out-shift",type=float,default=0.)
    p.add_argument("--paired-support",action="store_true")
    predict(p.parse_args())
