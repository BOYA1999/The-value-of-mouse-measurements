"""Reconcile published table entries and numbered compound records without fitting a model."""
from pathlib import Path

import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DOI1 = "10.1016/j.ejmech.2021.113194"
DOI2 = "10.1016/j.ejmech.2021.113805"
DB = pd.read_csv(HERE.parent / "database" / "database_candidate_pairs.csv")
PUBLIC_DOC = "https://www.ebi.ac.uk/chembl/api/data/compound_record.json?document_chembl_id=CHEMBL4732183&limit=100"


def main():
    primary = pd.read_csv(HERE / "cyclopentane_primary_table.csv", dtype=str).fillna("")
    primary["compound"] = primary["compound"].astype(int)
    duplicate = primary[primary.compound == 8].drop(columns="table")
    assert len(duplicate) == 2 and len(duplicate.drop_duplicates()) == 1
    primary = primary.drop_duplicates("compound").set_index("compound")
    xref = pd.read_csv(HERE / "numbered_record_crosswalk.csv").set_index("compound")
    bdb = pd.read_csv(HERE / "bindingdb_functional_anchors.csv").set_index("bdb_id")
    screen = DB[DB.doc_doi == DOI1].set_index("key", verify_integrity=True)
    assert len(primary) == len(xref) == len(bdb) == 26 and len(screen) == 25
    campaigns = {
        cohort: set(pd.read_csv(PROJECT / src, usecols=["connectivity"])["connectivity"])
        for cohort, src in [("expansion", "analysis_input.csv"), ("asap", "asap_input.csv")]
    }
    holds = {
        11: ("hold_stereochemistry", "ChEMBL compound name specifies (2S); BindingDB has relative |r|; original prose identifies substituent but does not specify absolute stereochemistry."),
        13: ("hold_endpoint_conflict", "Mouse CLint is 17 in Table 2 and 13 in section 2.2; human CLint is 8 in both."),
        16: ("bound_only", "Table 2 prints <3 for each CLint and >400 for each half-life. Both CLint bounds retained."),
        31: ("hold_positional_identity", "ChEMBL specifies 6-chloro-3-pyridyl; the prose implies substituting chlorine for the 5-methyl group of 30; confirmation of the deposited position from the original drawing is pending."),
    }
    output = []
    for compound, p in primary.iterrows():
        mapping = xref.loc[compound]
        anchor = bdb.loc[mapping.bindingdb_id]
        assert abs(float(p.calcium_ec50_uM) * 1000 - anchor.calcium_ec50_nM) < 1e-8
        if pd.notna(anchor.arrestin_ec50_nM) and p.arrestin_ec50_uM:
            assert abs(float(p.arrestin_ec50_uM) * 1000 - anchor.arrestin_ec50_nM) < 1e-8
        mol = Chem.MolFromSmiles(anchor.public_cxsmiles.split()[0])
        key = Chem.MolToInchiKey(mol)
        key14 = key.split("-")[0]
        src = screen.loc[key] if key in screen.index else None
        exact = all(not p[f"clint_{s}_text"].startswith("<") for s in ["human", "mouse"])
        assert (src is not None) == exact
        if exact:
            assert float(p.clint_human_text) == src.value_h and float(p.clint_mouse_text) == src.value_m
        status, reason = holds.get(compound, ("strict", "Numbered record and original table agree."))
        if compound == 7:
            reason = "The original Table 1 identifies the S compound and section 2.2 identifies L-leucine, supporting the (2S) numbered ChEMBL record despite BindingDB's relative flag."
        if compound in {15, 25}:
            reason += " The source explicitly prints 3 as a point value, whereas it prints <3 for 16."
        if compound == 8:
            reason += " Tables 1 and 2 repeat this entry."
        row = {
            "doi": DOI1, "compound": compound,
            "smiles": src.canonical_smiles_h if src is not None else Chem.MolToSmiles(mol),
            "inchikey": key, "connectivity": key14, "human_clint": float(p.clint_human_text) if exact else None,
            "mouse_clint": float(p.clint_mouse_text) if exact else None, "units": "uL/min/mg protein",
            "human_reported": p.clint_human_text, "mouse_reported": p.clint_mouse_text,
            "half_life_human_min": p.half_life_human_min, "half_life_mouse_min": p.half_life_mouse_min,
            "status": status, "table": "1 and 2" if compound == 8 else p.table, "chembl_id": mapping.chembl_id,
            "chembl_record_id": mapping.chembl_record_id, "bindingdb_id": mapping.bindingdb_id,
            "registered_series_feature": mapping.registered_series_feature, "eligibility_note": reason,
            "chembl_record_source": PUBLIC_DOC, "bindingdb_structure_source": anchor.structure_record_url,
            **{f"overlap_{campaign}": key14 in keys for campaign, keys in campaigns.items()},
        }
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(row["smiles"])) == key
        output.append(row)
    out = pd.DataFrame(output)
    assert len(out) == out.inchikey.nunique() == 26
    out.to_csv(HERE / "cyclopentane_all_26.csv", index=False)
    strict = out[(out.status == "strict") & ~out.overlap_expansion & ~out.overlap_asap]
    assert len(strict) == 22
    strict.to_csv(HERE / "fpr2_strict_pairs.csv", index=False)
    held = DB[DB.doc_doi == DOI2][["doc_doi", "key", "canonical_smiles_h", "values_h", "values_m", "assays_h", "assays_m"]].copy()
    assert len(held) == 19
    held["status"] = "hold_unit_scale"
    held["chembl_standard_unit"] = "mL.min-1.g-1"
    held["reason"] = "Original raw unit curated as ml/min/mg; standardized numeric scale conflicts with literature. Published row-level reconciliation and assay-unit confirmation are needed."
    collapsed = held.values_h.str.contains(r"\|")
    held.loc[collapsed, "reason"] += " Distinct numbered experimental compounds collapse to one deposited structure; preserve their separate record IDs."
    held.to_csv(HERE / "pyrrolidinone_candidate_quarantine.csv", index=False)
    print(f"First series: {len(strict)} eligible from {len(out)} published numbered structures. Second series: {len(held)} candidate structures held.")


if __name__ == "__main__":
    main()
