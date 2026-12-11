"""Transcribe Xiong et al. 2018 Table 10 and reconstruct intrinsic microsomal clearance."""
import csv
import math
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors

BASE = Path(__file__).resolve().parent
DOI = "10.1128/aac.02375-17"
PARENT = "C1CN(CCC12OCCO2)C3=NC(=S)C4=C(S3)C(=CC(=C4)C(F)(F)F)[N+](=O)[O-]"
KETANSERIN = "C1CN(CCC1C(=O)C2=CC=C(C=C2)F)CCN3C(=O)C4=CC=CC=C4NC3=O"
RECORDS = [
    ("SKLB-TB1001", PARENT, 30.96, 22.14, 56.14, 246.51, "converted_candidate", "PubChem CID 56971539; Fig 1 and synthesis; parent analyte"),
    ("M7", PARENT.replace("[N+](=O)[O-]", "N"), 19.48, 7.93, 89.23, 688.49, "converted_candidate", "Figs 4 and 5; nitro group reduced to amino; matched synthesized standard; parent mass shift -30 Da"),
    ("Ketanserin", KETANSERIN, 44.33, 21.28, 39.21, 256.41, "reference_comparator", "PubChem CID 3822; reference drug in Table 10"),
    ("M6", PARENT.replace("C(=S)", "C(=O)"), 254.06, 36.71, 6.84, 148.67, "quarantine_conflict", "Figs 4 and 5; thione replaced by oxo; prose H/M 61.4/104.7 min conflicts with Table 10; synthesized standard"),
]
protein = 0.75 * 30 / (30 + 15)
assert protein == 0.5
rows = []
for name, smiles, ht, mt, h_scaled, m_scaled, eligibility, evidence in RECORDS:
    mol = Chem.MolFromSmiles(smiles)
    key = Chem.MolToInchiKey(mol)
    if name in {"SKLB-TB1001", "Ketanserin"}:
        assert key == {"SKLB-TB1001":"DTIVHCYCOSCMFQ-UHFFFAOYSA-N","Ketanserin":"FPCCSQOGAWCVBH-UHFFFAOYSA-N"}[name]
    mass_mh = Descriptors.ExactMolWt(mol) + 1.007276
    if name in {"SKLB-TB1001","M6","M7"}:
        assert round(mass_mh) == {"SKLB-TB1001":434,"M6":418,"M7":404}[name]
    rows.append(dict(compound=name, doi=DOI, source_locator="Table 10; In vitro metabolic stability assays in liver microsomes", human_half_life_table_min=ht,
                     mouse_half_life_table_min=mt, human_scaled_printed_ml_min_kg=h_scaled, mouse_scaled_printed_ml_min_kg=m_scaled,
                     final_microsomal_protein_mg_ml=protein, hlm_ul_min_mg=round(1000*math.log(2)/(ht*protein),8), mlm_ul_min_mg=round(1000*math.log(2)/(mt*protein),8),
                     human_half_life_prose_min=61.4 if name=="M6" else "", mouse_half_life_prose_min=104.7 if name=="M6" else "",
                     eligibility=eligibility, canonical_isomeric_smiles=Chem.MolToSmiles(mol), inchikey=key, connectivity_key=key[:14],
                     exact_mass_protonated=round(mass_mh,5), structure_evidence=evidence))
with (BASE/"xiong2018_half_life_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer=csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
