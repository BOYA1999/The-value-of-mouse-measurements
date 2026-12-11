"""Audit transcribed Table 1 against the two local ChEMBL property snapshots."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
RAW = STUDY / "data" / "external" / "chembl"
DOI = "10.1039/d0md00165a"

def audit():
    paper = pd.read_csv(HERE/"rsc_table1.csv")
    paired = paper.loc[paper.human_relation.eq("eq") & paper.mouse_relation.eq("eq")].copy()
    m = pd.read_parquet(RAW/"ChEMBL_MLM_CL_unscaled_raw.parquet")
    subset = m.loc[m.doc_doi.str.lower().eq(DOI) & m.standard_relation.eq("=")].copy()
    human = pd.read_parquet(RAW/"ChEMBL_HLM_CL_unscaled_aggregated.parquet")
    one = human.loc[human.assay_id_count.eq(1)]
    joined = subset.merge(one,on="OPENADMET_INCHIKEY",validate="many_to_one")
    # Numeric agreement is an audit of an asserted paper identity, not sufficient to establish it.
    # The paired label identifiers (DOI, table, compound number) come directly from the source.
    # No labels from the aggregate replace published measurements.
    verified = paired.merge(joined,left_on=["mouse_uL_min_mg","human_uL_min_mg"],
                            right_on=["standard_value","standard_value_median"],how="left",validate="one_to_one")
    assert len(paper)==23 and len(verified)==16
    assert verified.molregno.notna().all() and verified.OPENADMET_INCHIKEY.is_unique
    verified["doi"]=DOI
    verified["source_table"]="Table 1"
    verified["structure_link_basis"]="unique published HLM/MLM pair; same-DOI MLM record; one-assay HLM aggregate"
    cols=["doi","source_table","paper_compound","human_uL_min_mg","mouse_uL_min_mg","molregno",
          "standard_inchi_key","canonical_smiles","doc_id","assay_id","structure_link_basis"]
    verified[cols].to_csv(HERE/"rsc_table1_exact_crosscheck.csv",index=False)
    print(f"{len(verified)} explicitly normalized exact human/mouse pairs in one primary table")

if __name__=="__main__":
    audit()
