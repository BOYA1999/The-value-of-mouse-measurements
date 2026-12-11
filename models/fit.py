"""Reproduce paired-species clearance experiments. See METHODS.md for the protocol."""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
import joblib
import numpy as np
import pandas as pd
import rdkit
import sklearn
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MODES = ("gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
ATOM = (120, 10, 13, 10, 10, 2, 2, 10)
EDGE = (5, 2, 2, 10)


def offsets(cards):
    return np.cumsum((0,) + cards[:-1], dtype=np.int64)


def features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid structure {smiles}")
    atoms = [(min(a.GetAtomicNum(),119), min(a.GetTotalDegree(),9),
              max(0,min(12,a.GetFormalCharge()+6)), min(a.GetTotalNumHs(),9),
              min(int(a.GetHybridization()),9), int(a.GetIsAromatic()), int(a.IsInRing()),
              min(int(a.GetChiralTag()),9)) for a in mol.GetAtoms()]
    ends, bonds = [], []
    for b in mol.GetBonds():
        i,j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        kind = b.GetBondType()
        feat = (BONDS.index(kind) if kind in BONDS else 4, int(b.GetIsConjugated()),int(b.IsInRing()),min(int(b.GetStereo()),9))
        ends.extend(((i,j),(j,i)))
        bonds.extend((feat,feat))
    desc = np.asarray([
        Descriptors.MolWt(mol)/400, Crippen.MolLogP(mol)/4, rdMolDescriptors.CalcTPSA(mol)/100,
        Lipinski.NumHDonors(mol)/3, Lipinski.NumHAcceptors(mol)/6, Lipinski.NumRotatableBonds(mol)/6,
        Lipinski.RingCount(mol)/4, Lipinski.NumAromaticRings(mol)/3, Lipinski.FractionCSP3(mol),
        mol.GetNumHeavyAtoms()/30, Chem.GetFormalCharge(mol)/2, rdMolDescriptors.CalcLabuteASA(mol)/160,
    ], dtype=np.float32)
    fp = np.zeros(1024,dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(MORGAN.GetFingerprint(mol),fp)
    return (np.asarray(atoms,dtype=np.int64)+offsets(ATOM),np.asarray(ends,dtype=np.int64).reshape(-1,2),
            np.asarray(bonds,dtype=np.int64).reshape(-1,4)+offsets(EDGE),desc,fp)


def pack(graphs,ids,device):
    gs = [graphs[i] for i in ids]
    sizes = [len(g[0]) for g in gs]
    shifts = np.cumsum([0]+sizes[:-1],dtype=np.int64)
    tensors = (np.concatenate([g[0] for g in gs]),
               np.concatenate([g[1]+s for g,s in zip(gs,shifts)]).T.copy(),
               np.concatenate([g[2] for g in gs]),
               np.repeat(np.arange(len(ids),dtype=np.int64),sizes),
               np.asarray(sizes,dtype=np.float32)[:,None],np.stack([g[3] for g in gs]))
    return tuple(torch.from_numpy(a).to(device) for a in tensors)


class GraphRegressor(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.atoms = nn.Embedding(sum(ATOM),width)
        self.bonds = nn.Embedding(sum(EDGE),width)
        self.transforms = nn.ModuleList(nn.Linear(width,width) for _ in range(3))
        self.updates = nn.ModuleList(
            nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.08),
                          nn.Linear(width,width)) for _ in range(3))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.head = nn.Sequential(nn.Linear(2*width+13,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Dropout(.1),nn.Linear(96,1))

    def forward(self,batch,mouse):
        atoms,ends,bonds,member,sizes,desc = batch
        h = self.atoms(atoms).sum(1)/math.sqrt(len(ATOM))
        edge = self.bonds(bonds).sum(1)/math.sqrt(len(EDGE))
        src,dst = ends
        for transform,update,norm in zip(self.transforms,self.updates,self.norms):
            messages = F.silu(h[src]+transform(edge))
            sums = torch.zeros_like(h).index_add_(0,dst,messages)
            h = norm(h+update(torch.cat((h,sums),1)))
        pool = h.new_zeros((len(mouse),h.shape[1])).index_add_(0,member,h)
        x = torch.cat((pool/sizes,pool/sizes.sqrt(),desc,mouse[:,None]),1)
        return self.head(x).flatten()


def chunks(ids,size):
    return [ids[i:i+size] for i in range(0,len(ids),size)]


def train_stats(mode,ids,hum,mouse):
    m,y = mouse[ids],hum[ids]
    target = y-m if mode=="gnn_mouse_residual" else y
    return [float(np.mean(m)),max(float(np.std(m)),.1),float(np.mean(target)),max(float(np.std(target)),.1)]


def mouse_tensor(vals,mode,stats,device):
    z = np.zeros_like(vals) if mode=="gnn_structure" else (vals-stats[0])/stats[1]
    return torch.as_tensor(z,dtype=torch.float32,device=device)


@torch.inference_mode()
def neural_predict(net,mode,stats,batches,mouse,device):
    net.eval()
    preds = []
    for ids,batch in batches:
        m = mouse[ids]
        zn = net(batch,mouse_tensor(m,mode,stats,device))
        p = zn.cpu().numpy()*stats[3]+stats[2]
        preds.append(p+m if mode=="gnn_mouse_residual" else p)
    return np.concatenate(preds) if preds else np.array([])


def fit_net(mode,seed,graphs,tid,vid,human,mouse,device,epochs,bs):
    torch.manual_seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    net = GraphRegressor().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    stats = train_stats(mode,tid,human,mouse)
    vb = [(ids,pack(graphs,ids,device)) for ids in chunks(vid,bs)]
    best,best_mae,history = 0,math.inf,[]
    for epoch in range(1,epochs+1):
        net.train()
        for ids in chunks(rng.permutation(tid),bs):
            graph = pack(graphs,ids,device)
            m,y = mouse[ids],human[ids]
            target = y-m if mode=="gnn_mouse_residual" else y
            target = torch.as_tensor((target-stats[2])/stats[3],dtype=torch.float32,device=device)
            yp = net(graph,mouse_tensor(m,mode,stats,device))
            loss = F.smooth_l1_loss(yp,target,beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step()
        if vb:
            mae = mean_absolute_error(human[vid],neural_predict(net,mode,stats,vb,mouse,device))
            history.append((epoch,mae))
            if mae < best_mae - 1e-6:
                best,best_mae = epoch,mae
            if epoch-best >= 7:
                break
    return net,stats,best,history


def frame(df,ids,model,seed,pred):
    rows = df.loc[ids,["dataset","split","row_id","structure_key","scaffold","human_relation",
                       "mouse_relation","human_log","mouse_log"]].copy()
    rows["model"],rows["seed"],rows["prediction"] = model,seed,pred
    return rows


def put(df,path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)

def run(a):
    t0 = time.monotonic()
    out = a.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    weights = out/"weights"
    weights.mkdir(exist_ok=True)
    def load(path):
        return pd.read_csv(path,dtype={"row_id":str,"structure_key":str,"scaffold":str})
    df = load(a.input)
    df["transport"] = False
    dropped = 0
    if a.transport_input:
        target = load(a.transport_input)
        target = target[target.split.eq("test")].copy()
        training_keys = set(df.loc[df.split.eq("train"),"structure_key"])
        dropped = int(target.structure_key.isin(training_keys).sum())
        target = target[~target.structure_key.isin(training_keys)]
        target["split"] = "external"
        target["transport"] = True
        df = pd.concat((df,target),ignore_index=True)
        a.transport_out.mkdir(exist_ok=True,parents=True)
    for col in ("human_log","mouse_log"):
        df[col] = pd.to_numeric(df[col],errors="coerce")
    if df.duplicated(["dataset","split","row_id"]).any():
        raise ValueError("Nonunique dataset/split/row_id")
    pair = df.human_relation.eq("eq") & df.mouse_relation.eq("eq") & np.isfinite(df.human_log) & np.isfinite(df.mouse_log)
    train = df.index[df.split.eq("train") & pair].to_numpy()
    heldout = df.split.isin(["test","external"])
    all_eval = df.index[heldout].to_numpy()
    paired_eval = df.index[heldout & df.mouse_relation.eq("eq") & np.isfinite(df.mouse_log)].to_numpy()
    if not len(train) or not len(paired_eval):
        raise ValueError("No eligible train/evaluation rows")
    if set(df.loc[train,"structure_key"]) & set(df.loc[all_eval,"structure_key"]):
        raise ValueError("Train/evaluation structure overlap")
    print(f"Train exact/exact={len(train)}, all heldout={len(all_eval)}, mouse-exact heldout={len(paired_eval)}",flush=True)
    groups = df.loc[train,"scaffold"].fillna("__acyclic__")
    split = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261129)
    fit_ix,val_ix = next(split.split(train,groups=groups))
    dev,val = train[fit_ix], train[val_ix]
    assignments = df.loc[train,["dataset","row_id","structure_key","scaffold"]].copy()
    assignments["role"] = np.where(assignments.index.isin(val),"validate","fit")
    put(assignments,out/"validation_assignments.csv")
    cache,graphs = {},{}
    for i in np.union1d(train,all_eval):
        smi = df.at[i,"smiles"]
        if smi not in cache:
            cache[smi] = features(smi)
        graphs[i] = cache[smi]
    x = np.zeros((len(df),1036),dtype=np.float32)
    for i,g in graphs.items():
        x[i] = np.concatenate((g[4],g[3]))
    mouse = df.mouse_log.to_numpy(copy=True)
    human = df.human_log.to_numpy(copy=True)
    mouse[df.transport] += a.mouse_in_shift
    train_cols = ["dataset","row_id","structure_key","smiles","scaffold","human_log","mouse_log"]
    training_csv = df.loc[train,train_cols].to_csv(index=False,lineterminator="\n").encode()
    config = dict(training_sha256=hashlib.sha256(training_csv).hexdigest(),seeds=a.seeds,epochs=a.epochs,
                  batch_size=a.batch_size,width=64,trees=a.trees,validation_seed=20261129,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    signature = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device={device}, configuration={signature[:12]}",flush=True)
    torch.set_num_threads(a.jobs)
    torch.use_deterministic_algorithms(True)
    runfile = out/"runtime.json"
    if runfile.exists() and a.resume:
        previous = json.loads(runfile.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError("Training configuration changed. Use a fresh output folder")
    meta = dict(config=config,signature=signature,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                torch=torch.__version__,sklearn=sklearn.__version__,rdkit=rdkit.__version__,device=str(device),
                gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,fit_n=len(dev),val_n=len(val),
                train_n=len(train),heldout_n=len(all_eval),complete=False)
    runfile.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    predictions = []
    def add(ids, model, seed, pred):
        p = np.array(pred,dtype=float) + df.loc[ids,"transport"].to_numpy()*a.human_out_shift
        pf = frame(df,ids,model,seed,p)
        pf["transport"] = df.loc[ids,"transport"].to_numpy()
        predictions.append(pf)
    def save_results(filename):
        full = pd.concat(predictions)
        put(full[~full.transport].drop(columns="transport"),out/filename)
        if a.transport_input:
            put(full[full.transport].drop(columns="transport"),a.transport_out/filename)
    offset = float(np.median(human[train]-mouse[train]))
    add(paired_eval,"median_offset",-1,mouse[paired_eval]+offset)
    lin = LinearRegression().fit(mouse[train,None],human[train])
    add(paired_eval,"mouse_linear",-1,lin.predict(mouse[paired_eval,None]))
    add(all_eval,"median_human",-1,np.full(len(all_eval),np.median(human[train])))
    meta.update(mouse_linear_intercept=float(lin.intercept_),mouse_linear_slope=float(lin.coef_[0]),median_offset=offset)
    for seed in a.seeds:
        for mode in ("rf_structure","rf_mouse"):
            path = weights/f"{mode}_{seed}.joblib"
            ids = paired_eval if mode=="rf_mouse" else all_eval
            feats = np.column_stack((x,mouse)) if mode=="rf_mouse" else x
            if a.resume and path.exists():
                forest = joblib.load(path)
            else:
                forest = RandomForestRegressor(n_estimators=a.trees,min_samples_leaf=2,max_features=.5,
                                               n_jobs=a.jobs,random_state=seed)
                forest.fit(feats[train],human[train])
                joblib.dump(forest,path,compress=3)
            add(ids,mode,seed,forest.predict(feats[ids]))
            print(f"Completed {mode} seed={seed} t={time.monotonic()-t0:.1f}s",flush=True)
    save_results("predictions.partial.csv")
    for seed in a.seeds:
        for mode in MODES:
            path = weights/f"{mode}_{seed}.pt"
            if a.resume and path.exists():
                ck = torch.load(path,map_location=device,weights_only=True)
                net = GraphRegressor().to(device)
                net.load_state_dict(ck["state"])
                best,stats = ck["epochs"],ck["stats"]
            else:
                _,_,best,history = fit_net(mode,seed,graphs,dev,val,human,mouse,device,a.epochs,a.batch_size)
                if best==0:
                    raise ValueError("No finite validation metric")
                put(pd.DataFrame(history,columns=["epoch","validation_mae"]),weights/f"{mode}_{seed}_validation.csv")
                net,stats,_,_ = fit_net(mode,seed,graphs,train,np.array([],dtype=int),human,mouse,device,best,a.batch_size)
                torch.save(dict(state=net.state_dict(),epochs=best,stats=stats),path)
            ids = all_eval if mode=="gnn_structure" else paired_eval
            batches = [(b,pack(graphs,b,device)) for b in chunks(ids,a.batch_size)]
            add(ids,mode,seed,neural_predict(net,mode,stats,batches,mouse,device))
            print(f"Completed {mode} seed={seed} selected_epochs={best} t={time.monotonic()-t0:.1f}s",flush=True)
            save_results("predictions.partial.csv")
    save_results("predictions.csv")
    (out/"predictions.partial.csv").unlink(missing_ok=True)
    meta.update(complete=True,elapsed_seconds=round(time.monotonic()-t0,2))
    runfile.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    if a.transport_input:
        (a.transport_out/"predictions.partial.csv").unlink(missing_ok=True)
        transport_info = dict(source_input=a.input.name,target_input=a.transport_input.name,
                              source_model_signature=signature,mouse_log_input_shift=a.mouse_in_shift,
                              human_log_prediction_shift=a.human_out_shift,excluded_source_training_overlap=dropped)
        (a.transport_out/"transport.json").write_text(json.dumps(transport_info,indent=2),encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--transport-input",type=Path)
    p.add_argument("--transport-out",type=Path)
    p.add_argument("--mouse-in-shift",type=float,default=0.)
    p.add_argument("--human-out-shift",type=float,default=0.)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,41,79])
    p.add_argument("--epochs",type=int,default=35)
    p.add_argument("--batch-size",type=int,default=96)
    p.add_argument("--trees",type=int,default=300)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--device",choices=["cpu","cuda"])
    p.add_argument("--resume",action="store_true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    run(p.parse_args())

