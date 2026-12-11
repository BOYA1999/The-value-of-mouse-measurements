"""Recreate the local ExpansionRx source snapshot and audit. Python 3.10+, standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ZENODO = "https://zenodo.org/records/21504733/files/"
HF = "https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data/resolve/6b898ccc43d10d25b230fb09e22a6e30c30022b5/"
FILES = {
    "expansion_data_train.csv": ("f9134d06cc565826a8150f577d380557", "c5214ad8c8a4d7d4d09082fcce24fe16c97a980a1e0873b91b8c8e474b79f6e4"),
    "expansion_data_test.csv": ("93a0ab4abdecbd108b1a928ddb70bd59", "e21c0ef19795317216287e924e00ca3ef9388b7032a7fa4c7f27e2580372c85e"),
    "expansion_data_raw.csv": ("27fae3d509fb1d9fd97cc94a4c9cccec", "f674ec74cca1146bc386f832a32d4b8d921d3c312f92cb436cc005901c724a3c"),
    "README.md": ("dd24ad6e8af26790c4b6d5ba6992c4c7", "cb8a82b1414ab82bce1a50822d916327a414ea51e5cb129a01c855621e3d33d8"),
}
ENDPOINTS = ("HLM CLint", "MLM CLint")

def verify(data, name):
    expected_md5, expected_sha = FILES[name]
    if hashlib.md5(data).hexdigest() != expected_md5 or hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"{name}: published release checksum mismatch")

def ensure_source(name, offline):
    path = HERE / name
    if path.exists():
        payload = path.read_bytes()
        verify(payload, name)
    else:
        if offline:
            raise FileNotFoundError(path)
        errors = []
        for url in (ZENODO + name + "?download=1", HF + name):
            try:
                with urlopen(Request(url, headers={"User-Agent":"ExpansionRx-reproducibility/1"}), timeout=90) as response:
                    payload = response.read()
                verify(payload, name)
                break
            except Exception as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError(f"{name}: download failed: {errors}")
        path.write_bytes(payload)
    return {"file": name, "bytes": len(payload), "zenodo_md5": FILES[name][0],
            "sha256": FILES[name][1], "zenodo": ZENODO + name + "?download=1", "pinned_huggingface": HF + name}

def flag(value):
    v = value.strip()
    if not v:
        return "missing"
    if v[0] in "<>":
        if not math.isfinite(float(v[1:])):
            raise ValueError(v)
        return "left_censored" if v[0] == "<" else "right_censored"
    x = float(v)
    if not math.isfinite(x) or x < 0:
        raise ValueError(v)
    return "numeric_zero" if x == 0 else "exact_positive"

def read_rows(split):
    with (HERE / f"expansion_data_{split}.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {r["Molecule Name"]: r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"{split}: duplicate identifier")
    return keyed

def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--offline",action="store_true",help="Require local source bytes and validate them.")
    settings = args.parse_args()
    files = [ensure_source(n, settings.offline) for n in FILES]
    data = {s:read_rows(s) for s in ("raw","train","test")}
    if data["train"].keys() & data["test"].keys():
        raise ValueError("Official train and test IDs intersect.")
    counts = {}
    for split, keyed in data.items():
        counts[split] = {"rows":len(keyed),"endpoint_counts": {
            c:dict(Counter(flag(row[c]) for row in keyed.values())) for c in ENDPOINTS
        },"both_exact_positive":sum(all(flag(r[c]) == "exact_positive" for c in ENDPOINTS) for r in keyed.values())}
        if split == "raw":
            continue
        for k,r in keyed.items():
            raw=data["raw"][k]
            if raw["SMILES"] != r["SMILES"]:
                raise ValueError(f"{split}: structure disagreement for {k}")
            for c in ENDPOINTS:
                raw_kind = flag(raw[c])
                if raw_kind in {"exact_positive","numeric_zero"}:
                    if r[c]=="" or float(raw[c]) != float(r[c]):
                        raise ValueError(f"{split}: label disagreement {k} {c}")
                elif r[c]:
                    raise ValueError(f"{split}: unexpected ML-ready value {k} {c}")
        counts[split]["raw_flags_by_official_id"] = {c: dict(Counter(flag(data["raw"][k][c]) for k in keyed)) for c in ENDPOINTS}
    raw_only=sorted(data["raw"].keys() - data["train"].keys() - data["test"].keys())
    report={"dataset":"OpenADMET-ExpansionRx blind challenge data","version":"Zenodo v1",
            "doi":"10.5281/zenodo.21504733","source_metadata":"https://zenodo.org/records/21504733","split_reference":"https://openadmet.ghost.io/the-openadmet-expansionrx-blind-challenge-has-come-to-an-end/","license":"CC BY 4.0","unit_both_endpoints":"mL/min/kg",
            "files":files,"rows":counts,"unassigned_raw_ids":raw_only,
            "notes":["Organizer-supplied train and postchallenge test IDs; chronological challenge split.",
                     "The raw Hugging Face loader labels its entire CSV train; never use that as the official partition.",
                     "Complete positive pairs are counted before chemical deduplication.",
                     "ML-ready omissions pool censored and missing outcomes. Raw numeric zeros are retained as a separate reported category.",
                     "No individual assay timestamp is provided; MLM availability at HLM prediction time is a retrospective scenario."]}
    (HERE / "source_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"official_rows":{s:r["rows"] for s,r in counts.items()},"unassigned_raw_rows":len(raw_only)}))
if __name__ == "__main__":
    main()

