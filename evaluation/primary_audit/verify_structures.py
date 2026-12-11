"""Derive chemical structures from numbered synthetic identities before attaching labels."""
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SI_URL = "https://www.rsc.org/suppdata/d0/md/d0md00165a/d0md00165a2.pdf"
DOI = "10.1039/d0md00165a"
# Aromatic fragments start at the ring atom attached to sulfonyl sulfur.
# Inputs are transcriptions of the authors' SI compound identities. C1 and C5
# substituent positions follow the named sulfonamide or benzamide parent.
FRAGMENTS = {
    9: ("c1c(OC)ccc(OC)c1",False,"2,5-dimethoxybenzenesulfonamide"),
    11: ("c1ccc(OC)cc1",False,"4-methoxybenzenesulfonamide"),
    14: ("c1c(S(=O)(=O)C)cccc1",False,"2-(methylsulfonyl)benzenesulfonamide"),
    15: ("c1c(OC(F)(F)F)cccc1",False,"2-(trifluoromethoxy)benzenesulfonamide"),
    16: ("c1c(O)ccc(C#N)c1",True,"5-cyano-2-hydroxybenzenesulfonamide"),
    19: ("c1c(OC)ccc(Cl)c1",False,"5-chloro-2-methoxybenzenesulfonamide"),
    21: ("c1c(OC)ccc(C(N)=O)c1",False,"3-sulfamoyl-4-methoxybenzamide"),
    22: ("c1c(OC)ccc(C(=O)N2CCOCC2)c1",False,"2-methoxy-5-(morpholine-4-carbonyl)benzenesulfonamide"),
    23: ("c1c(OC)ccc(C(=O)NC2COC2)c1",True,"3-sulfamoyl-4-methoxy-N-(oxetan-3-yl)benzamide"),
    24: ("c1c(OC)ccc(CN2CCOCC2)c1",True,"2-methoxy-5-(morpholinomethyl)benzenesulfonamide"),
    25: ("c1c(OC)ccc(N2CCOCC2)c1",True,"2-methoxy-5-morpholinobenzenesulfonamide"),
    27: ("c1c(OC)ccc(S(=O)(=O)N)c1",False,"6-methoxybenzene-1,3-disulfonamide; N1 substituted"),
    28: ("c1c(OC)ccc(S(=O)C)c1",False,"2-methoxy-5-(methylsulfinyl)benzenesulfonamide"),
    29: ("c1c(OC)cc2c(c1)S(=O)(=O)N(COCCOC)CN2",False,"6-methoxy-2-((2-methoxyethoxy)methyl)-3,4-dihydro-2H-benzo[e][1,2,4]thiadiazine-7-sulfonamide 1,1-dioxide"),
    30: ("c1c(OC)nccc1",False,"2-methoxypyridine-3-sulfonamide"),
    31: ("c1c(=O)n(C)ccc1",True,"1-methyl-2-oxo-1,2-dihydropyridine-3-sulfonamide"),
}

def main():
    # Only structure identifiers from ChEMBL are allowed while establishing the match.
    fields=["doc_doi","molregno","canonical_smiles","standard_inchi_key"]
    raw = pd.read_parquet(STUDY/"data/external/chembl/ChEMBL_MLM_CL_unscaled_raw.parquet",columns=fields)
    raw = raw.loc[raw.doc_doi.str.lower().eq(DOI)].drop_duplicates(fields)
    review=[]
    for compound,(ring,fluoro,description) in FRAGMENTS.items():
        benzyl="Cc1ccc(F)cc1" if fluoro else "Cc1ccccc1"
        sulfo=f"O=S(=O)(N({benzyl}){benzyl}){ring}"
        molecule=Chem.MolFromSmiles(sulfo)
        key=Chem.MolToInchiKey(molecule)
        matched=raw.loc[raw.standard_inchi_key.eq(key)]
        if len(matched)!=1:
            raise AssertionError(f"{compound}: {len(matched)} structure-only matches")
        centers=Chem.FindMolChiralCenters(molecule,includeUnassigned=True,useLegacyImplementation=False)
        number_uncertain=sum(label=="?" for _,label in centers)
        flag={16:"SI characterization contradicts fluorinated heading and Table 1 footnote",
              28:"Sulfoxide stereochemistry unspecified in both sources"}.get(compound,"eligible")
        review.append(dict(paper_compound=compound,si_sulfonamide_N_benzyl="bis(4-fluorobenzyl)" if fluoro else "dibenzyl",
                           si_fragment=description,si_url=SI_URL,structure_key=key,smiles=Chem.MolToSmiles(molecule),
                           molregno=int(matched.molregno.iloc[0]),unassigned_chiral_centers=number_uncertain,
                           decision=flag,scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)))
    proof=pd.DataFrame(review)
    proof.to_csv(HERE/"rsc_structure_decisions.csv",index=False)
    verified=proof.loc[proof.decision.eq("eligible")].copy()
    assert len(verified)==14 and verified.unassigned_chiral_centers.eq(0).all()
    measured=pd.read_csv(HERE/"rsc_table1.csv")
    out=verified.merge(measured,on="paper_compound",how="left",validate="1:1")
    assert out.human_relation.eq("eq").all() and out.mouse_relation.eq("eq").all()
    out["dataset"]="koovits"
    out["split"]="external"
    out["row_id"]="RSC-Table1-"+out.paper_compound.astype(str)
    out["doi"]=DOI
    out["human_log"]=np.log10(out.human_uL_min_mg)
    out["mouse_log"]=np.log10(out.mouse_uL_min_mg)
    out["connectivity"]=out.structure_key.str[:14]
    out["source_table"]="Table 1"
    out["unit"]="uL/min/mg microsomal protein"
    out["protein_mg_per_mL"]=0.25
    out["identity_method"]="numbered SI chemical identity reconstructed, matched on full InChIKey to DOI-filtered ChEMBL records"
    for name in ("analysis_input","asap_input"):
        retained=set(pd.read_csv(STUDY/f"{name}.csv",usecols=["connectivity"]).connectivity)
        assert not retained.intersection(out.connectivity)
    out.to_csv(HERE/"rsc_verified_input.csv",index=False)
    print(f"Verified {len(proof)} named connectivities; {len(out)} unambiguous entries; distinct scaffolds {out.scaffold.nunique()}.")

if __name__=="__main__":
    main()
