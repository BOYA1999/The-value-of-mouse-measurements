"""Compare the released class tables and the original ChEMBL equal-minute rows."""
from pathlib import Path
import json
import math
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

P = Path(__file__).resolve().parent
frame = pd.read_csv(P / "pubchem_class_source_index.csv")
both = frame[frame.human.ne(-1) & frame.mouse.ne(-1)].copy()
joint = both.groupby(["human_source_file","mouse_source_file"]).size().rename("class_rows").reset_index()
joint.sort_values("class_rows",ascending=False).to_csv(P / "paired_aid_frequency.csv", index=False)
neutral = rdMolStandardize.Uncharger()
def parent_keys(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return "", ""
    p = rdMolStandardize.FragmentParent(m)
    k = Chem.MolToInchiKey(neutral.uncharge(p))
    return k, k.split("-")[0]
both["connectivity"] = [parent_keys(s)[1] for s in both.SMILES]
baseline = pd.read_csv(P.parent / "baseline" / "baseline_structures.csv",dtype=str,keep_default_na=False)
existing = set(baseline.neutral_parent_connectivity.dropna()) - {""}
curated = list(P.parent.glob("冻结模型外部重评分清单.csv"))
if not curated:
    curated = [p for p in P.parent.glob("*清单.csv") if "外部" in p.name]
new_connectivities = set()
if curated:
    freeze = pd.read_csv(curated[0])
    if "doi" in freeze:
        freeze = freeze[~freeze.doi.isin(["10.1021/jm501809x","10.1021/acs.jmedchem.0c00539"])]
    if "smiles" in freeze:
        new_connectivities = {parent_keys(s)[1] for s in freeze.smiles.dropna()}
    elif "connectivity" in freeze:
        new_connectivities = set(freeze.connectivity.dropna())
source={"2015":("10.1021/jm501809x","CHEMBL3423615","CHEMBL3423616","1202792","1202793"),
        "2020":("10.1021/acs.jmedchem.0c00539","CHEMBL4606284","CHEMBL4606285","1649434","1649435")}
# Unique two-species value tuples among the transcribed portion of the printed
# acridone table. These support only a numeric match, not a structure assignment.
table_2020={(12,21):"T31",(13,19):"21",(28,17):"27",(6.8,9.9):"32",(24,16):"37",(37,56):"41",
            (11,11):"42",(46,24):"48",(7.4,6.8):"52"}
table_2015={(26,18):"6a",(25,22):"6g",(47,13):"6k",(29,43):"6m",(29,31):"6n",
            (55,42):"6r",(25,30):"6s",(21,16):"6u",(12,18):"6v",(48,35):"6w"}
d=pd.read_csv(P / "database_equal_minutes.psv",sep="|",dtype={"year":str})
identity={}
for y in source:
    path=P/f"primary_identity_{y}.csv"
    if path.exists():
        matched=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("molecule_chembl_id",verify_integrity=True)
        identity.update(matched.to_dict("index"))
out=[]
for r in d.to_dict("records"):
    y=r["year"]; doi,hass, mass,haid,maid=source[y]
    key,conn=parent_keys(r["smiles"])
    assert key
    h,m=r["human_half_life_min"],r["mouse_half_life_min"]
    cross=(table_2020 if y=="2020" else table_2015).get((h,m),"")
    review=identity.get(r["molecule_chembl_id"],{})
    confirmed=review.get("verified")=="1"
    table_h=review.get("hlm_original",review.get("human_half_life_min",""))
    table_m=review.get("mlm_original",review.get("mouse_half_life_min",""))
    original_pair=table_h!="" and table_m!="" and (float(table_h),float(table_m))==(h,m)
    if original_pair:
        if cross: assert cross==review["compound"]
        cross=review["compound"]
    if confirmed:
        assert original_pair
        reconstruction=review.get("primary_reconstructed_smiles",review.get("independently_reconstructed_smiles",""))
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(reconstruction))==Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
    candidate_status="independently_verified_conversion" if confirmed else "secondary_candidate_pending_full_verification"
    if y=="2020" and cross=="T31": candidate_status="first_generation_reference_comparator"
    on_pair=both.human_source_file.eq("AID_"+haid+".csv") & both.mouse_source_file.eq("AID_"+maid+".csv")
    out.append(dict(**r,doi=doi,human_assay=hass,mouse_assay=mass,human_pubchem_aid=haid,mouse_pubchem_aid=maid,
        source_record_url=f"https://www.ebi.ac.uk/chembl/api/data/compound_record/{r['chembl_record_id']}.json",
        full_inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"])),neutral_parent_inchikey=key,connectivity=conn,
        human_relation="=",mouse_relation="=",human_protein_mg_per_ml=0.5,mouse_protein_mg_per_ml=0.5,
        protein_source="Both species directly described in this study's metabolic-stability methods (author manuscript).",
        human_derived_clint_uL_min_mg=math.log(2)*1000/(0.5*h),mouse_derived_clint_uL_min_mg=math.log(2)*1000/(0.5*m),
        archived_chembl_molecule_structure_link=1,paper_number_matched_by_numeric_tuple=cross,
        paper_both_values_seen=int(bool(cross)),paper_number_to_structure_independently_verified=int(confirmed),
        full_original_row_crosscheck=int(confirmed),ready_for_strict_rescoring=int(confirmed),
        same_connectivity_in_author_class_pair=int(conn in set(both.loc[on_pair,"connectivity"])),
        same_connectivity_in_existing_manuscript=int(conn in existing),
        same_connectivity_in_new_primary_table=(int(conn in new_connectivities) if new_connectivities else ""),
        status=candidate_status))
df=pd.DataFrame(out)
assert len(df)==29 and len(set(df.connectivity))==29
df.to_csv(P/"derived_clint_pairs.csv",encoding="utf-8-sig",index=False)
summary=dict(pubchem_rows=len(frame),human_class_rows=int(frame.human.ne(-1).sum()),mouse_class_rows=int(frame.mouse.ne(-1).sum()),
   human_mouse_class_rows=len(both),distinct_aid_pairs=len(joint),paired_rows_with_identical_aid=int(both.human_source_file.eq(both.mouse_source_file).sum()),
   campaign_or_old_literature_connectivity_matches_among_pubchem_class_pairs=int(both.connectivity.isin(existing).sum()),
   primary_study_database_pairs={"2015":45,"2020":63},dual_exact_database_pairs={"2015":19,"2020":10},
   double_number_crosschecks=int(df.paper_both_values_seen.sum()),independent_paper_number_structure_links=int(df.full_original_row_crosscheck.sum()),
   candidate_overlap_existing_manuscript=int(df.same_connectivity_in_existing_manuscript.sum()),
   candidate_overlap_phase1_new_primary=(int(df.same_connectivity_in_new_primary_table.sum()) if new_connectivities else None),
   strict_scoring_pairs_from_half_life_screen=int(df.ready_for_strict_rescoring.sum()),
   pubchem_release_commit="2e085d8bbc018abac4877a2686f481388ad47d8f",
   pubchem_blob_sha1="4c687e62311bee803d36a23087642d09e364b07f",
   chembl_external_blob_sha1="4037a10681de22cc032e0c9cf416e66fbfaf3cb4")
(P/"half_life_audit.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False))
