"""Rebuild the frozen manuscript comparison universe without fitting models."""
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCES = {
    "expansion": ("OpenADMET–ExpansionRx", "10.5281/zenodo.21504733", "10.26434/chemrxiv.15009342/v2", "mL/min/kg", "Raw HLM/MLM CLint on the native scaled basis; laboratory scaling factors unavailable.", "data/expansion/source_audit.json"),
    "asap": ("ASAP/Bienta", "10.5281/zenodo.15582067", "10.1021/acs.jcim.5c02106|10.17504/protocols.io.5qpvokdb9l4o/v1", "uL/min/mg microsomal protein", "Paired values must both be at least 10. Same release across Zenodo and Polaris.", "data/external/ASAP_SOURCE.md"),
    "koovits": ("Koovits et al.", "10.1039/D0MD00165A", "", "uL/min/mg microsomal protein", "Table 1, SI; compounds 16 and 28 excluded from strict comparison.", "evaluation/primary_audit/README.md"),
    "wuitschik": ("Wuitschik et al.", "10.1002/anie.200800450", "10.1021/jm9018788|10.3929/ethz-a-005697432", "uL/min/mg microsomal protein", "Table 1; 2010 article and dissertation supply crosswalks for this source. Printed values used.", "extension/external/README.md"),
    "blaser": ("Blaser et al.", "10.1016/j.bmc.2019.02.025", "", "uL/min/mg microsomal protein", "Table 3. Twenty connectivity-matched including 19 unspecified stereo; two lack independent concordance.", "extension/external/README.md"),
    "kumar": ("Kumar et al.", "10.1021/acsinfecdis.4c00659", "10.1021/acs.jmedchem.5b00560", "uL/min/mg microsomal protein", "Table 3. Four parent structures mapped with 2015 report; imine geometry unresolved.", "extension/kumar/README.md"),
}
FIELDS = ("source_id split row_id role exact_pair graph_development_role model_seeds "
          "smiles source_identity full_inchikey connectivity neutral_parent_inchikey neutral_parent_connectivity scaffold "
          "human_relation mouse_relation notes").split()
rows = []
inputs = set()
uncharger = rdMolStandardize.Uncharger()


def read(name):
    inputs.add(name)
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data, fields):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def add(source, split, id_, role, smiles="", identity="", conn="", dev="", h="", m="", notes=""):
    key = neutral_key = scaffold = ""
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
        key = Chem.MolToInchiKey(mol)
        if conn:
            assert key.split("-")[0] == conn
        neutral_key = Chem.MolToInchiKey(uncharger.uncharge(mol))
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "ACYCLIC"
    rows.append(dict(zip(FIELDS, (
        source, split, id_, role, int(h == m == "eq"), dev, "17|41|79" if dev else "",
        smiles, identity, key, key.split("-")[0], neutral_key, neutral_key.split("-")[0], scaffold,
        h, m, notes))))


def positive(x):
    return "missing" if not x else ("eq" if float(x) > 0 else "zero")


def campaign(source, table):
    assignment = {r["row_id"]: r["role"] for r in read(f"models/{source}/validation_assignments.csv")}
    n = 0
    for r in read(table):
        exact = r["human_relation"] == r["mouse_relation"] == "eq"
        split = r["split"]
        dev = assignment.get(r["row_id"], "")
        assert bool(dev) == (exact and split == "train")
        n += bool(dev)
        if split == "train":
            role = "supervised_development_pair" if exact else "train_roster_without_exact_pair"
        else:
            role = "quantitative_test_pair" if exact else "test_roster_without_exact_pair"
        add(source, split, r["row_id"], role, r["smiles"], r["structure_key"], r["connectivity"],
            dev=dev, h=r["human_relation"], m=r["mouse_relation"],
            notes="n_source_records=" + r["n_source_with_identity"])
    assert n == len(assignment)


campaign("expansion", "analysis_input.csv")
campaign("asap", "asap_input.csv")
decisions = {r["paper_compound"]: r for r in read("evaluation/primary_audit/rsc_structure_decisions.csv")}
for r in read("evaluation/primary_audit/rsc_table1.csv"):
    d = decisions.get(r["paper_compound"], {})
    role = ("external_strict_graph" if d.get("decision") == "eligible" else
            "external_provisional_identity" if d else "external_unmapped")
    add("koovits", "external", r["paper_compound"], role, d.get("smiles", ""), d.get("structure_key", ""),
        h=r["human_relation"], m=r["mouse_relation"], notes=d.get("decision", "No identity in the archived structure-verification table."))
for r in read("extension/external/structure_and_measurement_audit.csv"):
    source = r["dataset"]
    strict = r["strict_graph_eligible"] == "True"
    if source == "blaser":
        role = "external_connectivity_sensitivity" if r["status"] == "eligible" else "external_provisional_identity"
    elif strict:
        role = "external_strict_graph"
    elif r["journal_compound"] == "9":
        role = "external_bridge_sensitivity"
    else:
        role = "external_nonquantitative"
    add(source, "external", r["journal_compound"], role, r["smiles"], r["structure_key"], r["connectivity"],
        h=positive(r["human_uL_min_mg"]), m=positive(r["mouse_uL_min_mg"]),
        notes=r["status"] + " | " + r["representation"] + " | local_row_id=" + r["row_id"])
kumar = {r["paper_compound"]: r for r in read("extension/kumar/verified_input.csv")}
for r in read("extension/kumar/table3.csv"):
    d = kumar.get(r["paper_compound"], {})
    role = "external_neutral_parent_sensitivity" if d else "external_unmapped"
    add("kumar", "external", r["paper_compound"], role, d.get("smiles", ""), d.get("structure_key", ""),
        d.get("connectivity", ""), h=positive(r["human_uL_min_mg"]), m=positive(r["mouse_uL_min_mg"]),
        notes=r["codename"] + (" | unspecified imine geometry" if d else " | no independent code crosswalk"))

assert len({(r["source_id"], r["split"], r["row_id"]) for r in rows}) == len(rows)
write("baseline_structures.csv", rows, FIELDS)
summary = []
for (source, split), count in Counter((r["source_id"], r["split"]) for r in rows).items():
    sub = [r for r in rows if r["source_id"] == source and r["split"] == split]
    x = SOURCES[source]
    n_exact = sum(r["exact_pair"] for r in sub)
    summary.append(dict(source_id=source, name=x[0], primary_endpoint_doi=x[1], related_dois=x[2],
                        split=split, ledger_rows=count, positive_exact_pairs=n_exact,
                        structure_keys=sum(bool(r["full_inchikey"]) for r in sub),
                        unique_connectivities=len({r["connectivity"] for r in sub if r["connectivity"]}),
                        quantitative_scaffolds=len({r["scaffold"] for r in sub if r["scaffold"] and r["exact_pair"]}),
                        strict_graph_rows=sum(r["role"] == "external_strict_graph" for r in sub),
                        native_unit=x[3], scope_and_limitations=x[4], provenance=x[5]))
counts = {(r["source_id"], r["split"]):r["positive_exact_pairs"] for r in summary}
assert counts == {("expansion","train"):3531, ("expansion","test"):515, ("asap","train"):203, ("asap","test"):95,
                  ("koovits","external"):16, ("wuitschik","external"):21, ("blaser","external"):22, ("kumar","external"):13}
write("baseline_sources.csv", summary, list(summary[0]))

delivered = next(ROOT.glob("*/01_论文正文_带图.docx"))
master = ROOT / "extension/paper/Manuscript.docx"
digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
with zipfile.ZipFile(delivered) as z:
    body = ElementTree.fromstring(z.read("word/document.xml"))
    doc_text = " ".join(el.text or "" for el in body.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))
assert "515" in doc_text and "95" in doc_text
provenance = {"rdkit": rdBase.rdkitVersion, "delivered_word_file": str(delivered.relative_to(ROOT)),
              "delivered_word_sha256": digest(delivered), "master_word_sha256": digest(master),
              "matches_master_word": digest(delivered) == digest(master), "input_sha256": {name: digest(ROOT/name) for name in sorted(inputs)}}
(OUT / "baseline_provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
print("Index rows", len(rows), "Nonblank structure IDs", sum(bool(r["full_inchikey"]) for r in rows))
