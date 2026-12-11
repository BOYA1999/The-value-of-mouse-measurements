"""Run the paired-clearance analyses with their public splits and frozen settings."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from urllib.request import urlopen
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMPAIGNS = {"expansion": "analysis_input.csv", "asap": "asap_input.csv"}
MOUSE_SHIFT = math.log10(3.915)
HUMAN_SHIFT = math.log10(1.17)
MODEL = "ibm-research/MoLFormer-XL-both-10pct"
REVISION = "361063d0ad524ef77cf39b08469f6be770dc550f"
FILES = {
    "model.safetensors": "0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6",
    "config.json": "3ef9eaac8c7ca6282fd6256ed038d151bd4ff42a4ff855367e0d7197bbc1c284",
    "modeling_molformer.py": "6f1ef72022de2c69e95661899422a7bb39a40a2cc5a6cb6216f14e9b7d84559c",
    "configuration_molformer.py": "b88ea8d4b7b5e54f4f186cc7a230eff308928020a030f153a038fd12c05e3bed",
    "tokenizer.json": "3df1f2219653c44fac9fa03b7f788b372eb2544ecc176737bb9aca8411b471a5",
    "tokenizer_config.json": "56f93dc43e4383fcfc6342e09d782ef38d48ef227215a4a92ff8762fd5b8ff3e",
}
STAGES = ("data","train","evaluate","support","calibrate","coverage","confirm","foundation","external-paper","figures","check")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def command(a, script, *args):
    if not (ROOT/script).is_file():
        raise FileNotFoundError(ROOT/script)
    cmd = [sys.executable, script, *map(str,args)]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not a.dry_run:
        subprocess.run(cmd,cwd=ROOT,check=True)


def directions():
    for src, target in (("expansion","asap"),("asap","expansion")):
        sign = 1 if src=="expansion" else -1
        yield src, target, f"{src}_to_{target}", ["--mouse-in-shift",sign*MOUSE_SHIFT,
                                                 "--human-out-shift",-sign*HUMAN_SHIFT]


def run_data(a):
    command(a,"data/expansion/fetch_and_verify.py",*(["--offline"] if a.offline else []))
    command(a,"data/external/prepare_asap.py",*([] if a.offline else ["--retrieve"]))
    command(a,"prepare_data.py")


def train(a):
    for src,target,direction,shifts in directions():
        command(a,"models/fit.py","--input",CAMPAIGNS[src],"--output",f"models/{src}","--transport-input",
                CAMPAIGNS[target],"--transport-out",f"models/{direction}",*shifts,
                *(["--resume"] if a.resume else []),*(["--device",a.device] if a.device else []))


def evaluate(a):
    for name, path in CAMPAIGNS.items():
        command(a,"evaluation/evaluate.py","--input",path,"--predictions",f"models/{name}/predictions.csv",
                "--out",f"evaluation/{name}")
    for src,target,direction,_ in directions():
        command(a,"evaluation/evaluate.py","--input",CAMPAIGNS[target],"--source-input",CAMPAIGNS[src],
                "--predictions",f"models/{direction}/predictions.csv","--out",f"evaluation/{direction}")


def support(a):
    for src,target,direction,shifts in directions():
        command(a,"models/predict_frozen.py","--source",f"models/{src}","--input",CAMPAIGNS[target],
                "--split","train","--output",f"models/{direction}/support_predictions.csv",*shifts,"--paired-support")


def coverage(a):
    command(a,"bounds/evaluate_bounds.py")
    command(a,"missingness_sensitivity.py")
    command(a,"practical_comparator/evaluate_practical.py","--stage","both")

def foundation(a):
    folder = ROOT/"foundation"
    if a.reuse_embeddings:
        print("Verify frozen embedding hash and reuse the stored matrix.",flush=True)
        if not a.dry_run:
            meta = json.loads((folder/"encoder_manifest.json").read_text(encoding="utf-8"))
            if meta["revision"] != REVISION or sha(folder/"embeddings.npy") != meta["embeddings_sha256"]:
                raise ValueError("Embedding snapshot or matrix checksum mismatch")
    else:
        snapshot = a.snapshot
        if not snapshot:
            snapshot = Path.home()/".cache"/"huggingface"/"hub"/("models--"+MODEL.replace("/","--"))/"snapshots"/REVISION
        if a.download_foundation:
            print(f"Resolve {MODEL}@{REVISION}, {len(FILES)} required files.",flush=True)
            if not a.dry_run:
                from huggingface_hub import snapshot_download
                kwargs = {"local_dir":str(a.snapshot)} if a.snapshot else {}
                snapshot = Path(snapshot_download(repo_id=MODEL,revision=REVISION,allow_patterns=list(FILES),**kwargs))
        print("Verify the six encoder snapshot checksums.",flush=True)
        if not a.dry_run:
            for name,digest in FILES.items():
                if not (snapshot/name).is_file():
                    raise FileNotFoundError(f"Missing {snapshot/name}. Use --download-foundation or --snapshot.")
                if sha(snapshot/name) != digest:
                    raise ValueError(f"Unexpected snapshot checksum for {name}")
        command(a,"foundation/embed.py","--snapshot",snapshot,*(["--device",a.device] if a.device else []))
    command(a,"foundation/evaluate.py")


def external_paper(a):
    area = "evaluation/primary_audit"
    roster = f"{area}/rsc_verified_input.csv"
    raw = ROOT/"data/external/chembl/ChEMBL_MLM_CL_unscaled_raw.parquet"
    expected = "48a24abaf058c09c52d1e61b04a191fb90e8297a44b0480574a02eee5e4676c0"
    raw_url = ("https://raw.githubusercontent.com/OpenADMET/data-catalogs/"
               "c95aff3aa35e0adfb2f684889b495d39948fdf71/catalogs/activities/ChEMBL_Microsomal/"
               "ChEMBL35_Microsome/unscaled/ChEMBL_MLM_CL_unscaled_raw.parquet")
    if not a.dry_run:
        if not raw.is_file() and not a.offline:
            with urlopen(raw_url,timeout=90) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest()!=expected:
                raise ValueError("Unexpected ChEMBL record download checksum")
            raw.parent.mkdir(parents=True,exist_ok=True)
            raw.write_bytes(payload)
        if not raw.is_file() or sha(raw)!=expected:
            raise ValueError(f"Missing or unexpected ChEMBL structure-reference snapshot: {raw}")
    command(a,f"{area}/verify_structures.py")
    names = ["gnn_structure","gnn_mouse_direct","gnn_mouse_residual","rf_structure","rf_mouse","mouse_linear","median_offset"]
    for src in CAMPAIGNS:
        # The independent paper expresses both species in uL/min/mg microsomal protein.
        shifts = [MOUSE_SHIFT,-HUMAN_SHIFT] if src=="expansion" else [0.,0.]
        command(a,"models/predict_frozen.py","--source",f"models/{src}","--input",roster,
                "--split","external","--output",f"{area}/{src}_predictions.csv","--models",*names,
                "--mouse-in-shift",shifts[0],"--human-out-shift",shifts[1],"--paired-support")
    command(a,f"{area}/score_frozen.py")


def check(a):
    required = ["evaluation/primary_audit/external_metrics.csv","evaluation/primary_audit/external_contrasts.csv","missingness_sensitivity.csv","recalibration.csv","confirmation.csv","bounds/exact.csv","practical_comparator/contrasts.csv",
                "foundation/metrics.csv","figures/Figure1.png","figures/Figure2.png"]
    for src,tgt,direction,_ in directions():
        required.extend([f"models/{src}/predictions.csv",f"models/{direction}/predictions.csv",
                         f"models/{direction}/support_predictions.csv",f"evaluation/{src}/metrics.csv",
                         f"evaluation/{direction}/metrics.csv"])
    if a.dry_run:
        print("Verify result files and four held-out populations (native and transported).",flush=True)
        return
    for rel in required:
        path = ROOT/rel
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    for source,target,direction,_ in directions():
        for run, expected in [(source,{"expansion":515,"asap":95}[source]),
                              (direction,{"expansion":515,"asap":95}[target])]:
            with (ROOT/"evaluation"/run/"compound_results.csv").open(encoding="utf-8",newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows)!=expected or len({r["row_id"] for r in rows})!=expected:
                raise ValueError(f"Unexpected held-out population for {run}")
            if any(not math.isfinite(float(r["gnn_mouse_direct"])) for r in rows):
                raise ValueError(f"Nonfinite conditional predictions in {run}")
    with (ROOT/"evaluation/primary_audit/external_metrics.csv").open(encoding="utf-8",newline="") as stream:
        third = list(csv.DictReader(stream))
    if len(third)!=14 or any(int(row["n"])!=14 or int(row["scaffolds"])!=8 for row in third):
        raise ValueError("Independent single-paper table did not contain two by seven models on the verified 14 compounds")
    print("Verified four campaign test populations and the independent 14-compound series.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=(*STAGES,"all"),nargs="?",default="all")
    p.add_argument("--offline",action="store_true",help="Require the local assay source snapshots")
    p.add_argument("--download-foundation",action="store_true",help="Fetch the exact tested public IBM encoder revision")
    p.add_argument("--snapshot",type=Path,help="Directory containing the six pinned MoLFormer files")
    p.add_argument("--reuse-embeddings",action="store_true",help="Verify the stored array instead of rerunning the frozen encoder")
    p.add_argument("--resume",action="store_true",help="Reuse native model weights with matching configuration/training hash")
    p.add_argument("--device",choices=["cpu","cuda"],help="Override device for graph training and MoLFormer encoding")
    p.add_argument("--dry-run",action="store_true",help="Print commands without modifying result files")
    a = p.parse_args()
    if a.download_foundation and (a.offline or a.reuse_embeddings):
        p.error("--download-foundation conflicts with --offline / --reuse-embeddings")
    if a.snapshot:
        a.snapshot = a.snapshot.resolve()
    steps = {"data":run_data, "train":train, "evaluate":evaluate, "support":support,
             "calibrate":lambda args:command(args,"calibrate_site.py"), "coverage":coverage,
             "confirm":lambda args:command(args,"confirm_assays.py"), "foundation":foundation, "external-paper":external_paper,
             "figures":lambda args:command(args,"figures/plot_results.py"), "check":check}
    for stage in (STAGES if a.stage=="all" else [a.stage]):
        print(f"\n[{stage}]",flush=True)
        steps[stage](a)


if __name__=="__main__":
    main()

