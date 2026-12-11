"""Rebuild an auditable ASAP paired-clearance ledger and the source-based exact subset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
SOURCE_URL = "https://zenodo.org/records/15582067/files/ADMET.csv?download=1"
EXPECTED_MD5 = "d5e7c48c42b7ce3efed7e7b9b18bd1c9"
EXPECTED_SHA256 = "3388480e9a312c17c9b621352f9414b0456ac19fc44604570e82a112e2200603"
KNOWN_LIMIT = 10.0


def quality(value: str) -> str:
    if not value.strip():
        return "missing"
    return "below_10" if float(value) < KNOWN_LIMIT else "reported_in_range"


def export(rows, destination: str) -> None:
    with (HERE / destination).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieve", action="store_true", help="Fetch the source from Zenodo if missing.")
    args = parser.parse_args()
    raw = HERE / "ADMET.csv"
    if not raw.exists() and args.retrieve:
        with urllib.request.urlopen(SOURCE_URL, timeout=90) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest() != EXPECTED_MD5:
            raise ValueError("Downloaded data does not match the Zenodo deposit.")
        raw.write_bytes(data)
    data = raw.read_bytes()
    if hashlib.md5(data).hexdigest() != EXPECTED_MD5 or hashlib.sha256(data).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Unexpected source encoding or contents; expected original bytes.")
    ledger = []
    with raw.open("r", encoding="utf-8", newline="") as stream:
        for row_id, row in enumerate(csv.DictReader(stream)):
            mol = Chem.MolFromSmiles(row["CXSMILES"])
            canonical_smiles, key, connectivity, scaffold = "", "", "", ""
            if mol is not None:
                parent = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))
                Chem.SanitizeMol(parent)
                key = Chem.MolToInchiKey(parent)
                connectivity = key.split("-")[0]
                canonical_smiles = Chem.MolToSmiles(parent)
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent, includeChirality=False)
            human = row["HLM"]
            mouse = row["MLM"]
            human_flag, mouse_flag = quality(human), quality(mouse)
            accepted = bool(connectivity and human_flag == mouse_flag == "reported_in_range")
            ledger.append({
                "source_row_0based": row_id, "compound_id": row["Molecule Name"], "source_set": row["Set"],
                "cxsmiles": row["CXSMILES"], "parent_smiles": canonical_smiles, "parent_inchikey": key,
                "connectivity": connectivity, "murcko_scaffold": scaffold, "hlm_ul_min_mg_raw": human,
                "mlm_ul_min_mg_raw": mouse, "hlm_status": human_flag, "mlm_status": mouse_flag,
                "exact_pair_eligible": int(accepted)
            })
    eligible = [r for r in ledger if r["exact_pair_eligible"]]
    for recs, name in ((ledger, "asap_assay_ledger.csv"), (eligible, "asap_exact_pairs.csv")):
        export(recs, name)
    counts = {}
    for partition in ("Train", "Test"):
        rows = [r for r in ledger if r["source_set"] == partition]
        exact = [r for r in rows if r["exact_pair_eligible"]]
        counts[partition] = {
            "source_rows": len(rows),
            "paired_nonmissing": sum(bool(r["hlm_ul_min_mg_raw"] and r["mlm_ul_min_mg_raw"]) for r in rows),
            "hlm_status_counts": dict(Counter(r["hlm_status"] for r in rows)),
            "mlm_status_counts": dict(Counter(r["mlm_status"] for r in rows)),
            "paired_eligible_rows": len(exact),
            "paired_distinct_parent_connectivities": len({r["connectivity"] for r in exact}),
            "paired_distinct_cxsmiles": len({r["cxsmiles"] for r in exact}),
            "paired_distinct_murcko_scaffolds": len({r["murcko_scaffold"] for r in exact}),
        }
    keys = [{r["connectivity"] for r in eligible if r["source_set"] == part} for part in ("Train", "Test")]
    counts["overlap_between_eligible_partitions_connectivities"] = len(keys[0] & keys[1])
    counts["rdkit_version"] = rdBase.rdkitVersion
    counts["invalid_structure_rows"] = sum(not bool(r["connectivity"]) for r in ledger)
    counts["source_md5"] = EXPECTED_MD5
    counts["source_sha256"] = EXPECTED_SHA256
    counts["source_url"] = SOURCE_URL
    (HERE / "asap_audit.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
