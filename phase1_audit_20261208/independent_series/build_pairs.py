"""Rebuild curated, unit-normalized study rows offline from the two traceable input tables."""
import csv
from collections import Counter
from pathlib import Path

from rdkit import Chem

BASE = Path(__file__).resolve().parent
PAPERS = {
    "Nair2017": ("10.1038/ja.2017.79", "Results, Pharmacokinetics of DNAC-2; Fig 1A identity", "SRI Biosciences", "uL/min/mg protein", 1),
    "MacLeod2024": ("10.1073/pnas.2315069121", "Fig 1A, untreated human and wild-type mouse, columns 1,3", "Dundee DDU; GSK", "mL/min/g liver", 1000 / 52.5),
    "Wempe2012": ("10.2133/dmpk.DMPK-11-RG-091", "Table 1", "Wempe et al.", "uL/min/mg protein", 1),
    "MacLeod2025": ("10.1021/acsinfecdis.5c00681", "Fig 4A, human and wild-type mouse, columns 1,3", "Dundee DDU; GSK", "mL/min/mg protein", 1000),
    "Quadros2024": ("10.1128/aac.00143-24", "Table 1", "Quadros et al., H3D collaboration", "uL/min/mg protein", 1),
}


def read_table(filename):
    with (BASE / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def name_structures():
    structures = {}
    for row in read_table("structure_inputs.tsv"):
        representation = row["representation"]
        molecule = Chem.MolFromInchi(representation) if representation.startswith("InChI=") else Chem.MolFromSmiles(representation)
        key = Chem.MolToInchiKey(molecule)
        assert not row["expected_inchikey"] or key == row["expected_inchikey"], row["name"]
        assert row["name"] not in structures
        unassigned = sum(centre[1] == "?" for centre in Chem.FindMolChiralCenters(molecule, includeUnassigned=True))
        structures[row["name"]] = {
            "canonical_isomeric_smiles": Chem.MolToSmiles(molecule),
            "inchikey": key, "connectivity_key": key.partition("-")[0],
            "unassigned_tetrahedral_centers": unassigned,
            "structure_accession": row["accession"], "structure_url": row["structure_url"],
        }
    return structures


def screening(paper, human, mouse, structural):
    if paper == "Nair2017":
        return "assay_sensitivity_only", "Cofactors unspecified, HLM half-life approximately 630 min vs 120-min sampling window, assay limit not supplied"
    if paper == "Wempe2012":
        return "assay_sensitivity_only", "NADPH plus UDPGA and alamethicin; hydrochlorides tested, parent structures indexed"
    if paper == "MacLeod2025":
        return "quarantine_source_discrepancy", "Paper states 0.011 to 0.1 mL/min/mg limits; figure extends to 1. No correction was assumed; same research group as MacLeod2024"
    if paper == "Quadros2024":
        return "design_sensitivity_only", "Author-reported intrinsic clearance from a single-time-point experiment; rapid turnover close to the 30-min depletion floor"
    if not 0.5 < human < 50 or not 0.5 < mouse < 50:
        return "quarantine_reporting_boundary", "At or outside figure scale boundaries of 0.5 to 50; cannot establish an uncensored quantitative pair"
    if structural["unassigned_tetrahedral_centers"]:
        return "structure_sensitivity_only", "Unassigned tetrahedral stereochemistry in curated name-to-parent record"
    return "primary_candidate", "Both interior numerical values and a structure matched by published drug name; subject to cross-project duplicate check"


def main():
    structures = name_structures()
    out = []
    for row in read_table("assay_entries.tsv"):
        paper = row["paper_id"]
        doi, anchor, lab, unit, factor = PAPERS[paper]
        human, mouse = (float(row[k]) for k in ("human_printed", "mouse_printed"))
        structural = structures.get(row["compound"], {})
        tier, why = screening(paper, human, mouse, structural)
        out.append({**row, "doi": doi, "origin_unit": unit, "unit_multiplier": f"{factor:.12g}",
                    "hlm_ul_min_mg": f"{human * factor:.9g}", "mlm_ul_min_mg": f"{mouse * factor:.9g}",
                    **structural, "structure_status": "name_or_figure_matched" if structural else "not_keyed",
                    "anchor": anchor, "laboratory_or_group": lab, "source_eligibility":tier, "reason":why})
    assert len(out) == len({(r["paper_id"],r["compound"]) for r in out})
    fields = list(out[0])
    with (BASE / "paired_records.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)
    print(Counter((row["paper_id"],row["source_eligibility"]) for row in out))


if __name__ == "__main__":
    main()
