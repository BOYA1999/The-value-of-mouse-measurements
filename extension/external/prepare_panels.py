"""Recover numbered structures before attaching the independent published outcomes."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DOIS = {"blaser":"10.1016/j.bmc.2019.02.025","wuitschik":"10.1021/jm9018788"}
PIPERONYL = "Cc4ccc5c(c4)OCO5"
# Table 7, ETH dissertation 17929: (oxetane, gem-dimethyl, carbonyl)
# structure order is ring size (including N), distance by shortest ring path to N.
OXETANE_GRID = [
    (4,2,24,190,205),(6,3,25,191,206),(5,2,26,192,207),(6,2,27,193,208),
    (4,1,28,194,209),(5,1,29,195,210),(6,1,30,196,211),
]
# Blaser Table 2, numbering relative to attachment (position 1), not IUPAC.
# Each string contains the six atoms in positional order.
RINGS = {
    "phenyl":"c1ccccc1","methylenedioxy":"c1c2c(ccc1)OCO2",
    "FOMe":"c1c(F)c(OC)ccc1","diOMe":"c1c(OC)c(OC)ccc1","Me":"c1cc(C)ccc1",
    "F":"c1cc(F)ccc1","pyr23OMe":"c1c(OC)c(OC)ncc1","pyr35OMe":"c1cc(OC)nc(OC)c1",
    "A":"c1nc(C)ccc1","Fclass":"c1nc(OC)ccc1","H":"c1c(C)nccc1","I":"c1cnc(C)cc1",
    "J":"c1cncc(C)c1","K":"c1c(C)nc(C)cc1","M":"c1cnc(C)cc1C","N":"c1c(OC)nccc1",
    "P":"c1c(OC)ncc(OC)c1","Q":"c1cnc(OC)c(OC)c1","R":"c1c(OC)nc(OC)c(OC)c1",
    "U":"c1cc(C)nc(C)c1","V":"c1cc(CC)nc(CC)c1","W":"c1c(OC)cnc(OC)c1",
    "X61":"c1cc(OC)nc(OC(C)C)c1","X62":"c1cc(OCC)nc(OC(C)C)c1",
}
BLASER_TABLE2 = {
    4:("Br","FOMe","A"),15:("Br","methylenedioxy","Fclass"),19:("Br","Me","H"),
    21:("Br","methylenedioxy","H"),22:("Br","FOMe","I"),27:("C#N","F","J"),
    33:("Br","diOMe","K"),38:("Br","diOMe","M"),39:("Br","Me","N"),
    40:("C#N","Me","N"),41:("Br","methylenedioxy","N"),46:("Br","FOMe","P"),
    48:("Br","pyr23OMe","Q"),49:("Br","pyr23OMe","R"),55:("C#N","FOMe","U"),
    57:("C#N","diOMe","U"),58:("Br","FOMe","V"),59:("C#N","FOMe","V"),
    60:("Br","FOMe","W"),61:("Br","pyr23OMe","X61"),62:("Br","pyr35OMe","X62"),
}


def paper_structures():
    for size,distance,oxetane,gem,carbonyl in OXETANE_GRID:
        for number,feature in ((oxetane,"C3(COC3)"),(gem,"C(C)(C)"),(carbonyl,"C(=O)")):
            ring = "N1" + "C"*(distance-1) + feature + "C"*(size-1-distance) + "1"
            yield "wuitschik",number,f"N{size}; carbon position {distance} bonds from N; {feature}",ring.replace("N1",f"N1({PIPERONYL})")
    extras = {31:("6-oxa-3-azabicyclo[3.1.1]heptane","N1CC3CC(C1)O3"),
              197:("piperidine","N1CCCCC1"),198:("pyrrolidine","N1CCCC1"),
              199:("azetidine","N1CCC1"),32:("morpholine","N1CCOCC1")}
    for number,(name,ring) in extras.items():
        yield "wuitschik",number,"N-piperonyl "+name,ring.replace("N1",f"N1({PIPERONYL})")
    yield "blaser",1,"reference bedaquiline","COc1nc2ccc(Br)cc2cc1[C@@H](c1ccccc1)[C@@](O)(CCN(C)C)c1cccc2ccccc12"
    for number,(x,y,z) in BLASER_TABLE2.items():
        yield "blaser",number,f"Table 2 {x}/{y}/{z}",f"COc1nc2ccc({x})cc2cc1C({RINGS[y]})C(O)(CCN(C)C){RINGS[z]}"


def main():
    p = PROJECT/"data/external/chembl/ChEMBL_MLM_CL_unscaled_raw.parquet"
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="48a24abaf058c09c52d1e61b04a191fb90e8297a44b0480574a02eee5e4676c0"
    ident = pd.read_parquet(p,columns=["doc_doi","standard_inchi_key","molregno"]).drop_duplicates()
    review = []
    for dataset,number,source_definition,smiles in paper_structures():
        mol = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(mol)
        matches = ident[ident.doc_doi.eq(DOIS[dataset]) & ident.standard_inchi_key.eq(key)]
        assert len(matches)<=1
        centers=Chem.FindMolChiralCenters(mol,includeUnassigned=True,useLegacyImplementation=False)
        unknown=sum(tag=="?" for _,tag in centers)
        review.append(dict(dataset=dataset,paper_compound=number,doc_doi=DOIS[dataset],source_definition=source_definition,
                           smiles=Chem.MolToSmiles(mol),structure_key=key,connectivity=key[:14],
                           scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                           unassigned_centers=unknown,molregno=int(matches.iloc[0].molregno) if len(matches) else pd.NA))
    # Measurements enter only after establishing identities against same-document structures.
    facts=pd.read_csv(HERE/"source_pairs.csv")
    mixed=pd.DataFrame(review).merge(facts,on=["dataset","paper_compound"],validate="one_to_one")
    reference=pd.read_parquet(p,columns=["doc_doi","molregno","standard_value","standard_relation","standard_units","assay_id"])
    reference=reference[reference.doc_doi.isin(DOIS.values())].rename(columns={"standard_value":"chembl_mouse","standard_relation":"chembl_relation","standard_units":"chembl_units"})
    mixed=mixed.merge(reference,on=["doc_doi","molregno"],how="left",validate="many_to_one")
    mixed["status"]="eligible"
    mixed.loc[mixed.human_uL_min_mg.eq(0),"status"]="human zero cannot enter log analysis"
    mixed.loc[mixed.human_uL_min_mg.isna(),"status"]="not measured"
    mixed.loc[mixed.molregno.isna() & mixed.status.eq("eligible"),"status"]="no independent same-document structure match"
    bridge=mixed.dataset.eq("wuitschik")&mixed.unassigned_centers.gt(0)
    mixed.loc[bridge,"status"]="bridgehead tags absent in catalogue; paper describes achiral compound"
    mixed["representation"]=np.where(mixed.unassigned_centers.eq(0),"fully specified","connectivity only; absolute stereochemistry unresolved")
    mixed.loc[bridge,"representation"]="achiral bridged comparator; catalogue omits bridgehead tags"
    mixed["strict_graph_eligible"]=mixed.status.eq("eligible")&mixed.unassigned_centers.eq(0)
    mixed["mouse_agreement"]=np.isclose(mixed.chembl_mouse,mixed.mouse_uL_min_mg,equal_nan=False)
    mixed["reference_to_primary_mouse_ratio"]=mixed.chembl_mouse/mixed.mouse_uL_min_mg
    mixed["outcome_source"]=mixed.dataset.map({"wuitschik":"DOI 10.1002/anie.200800450, Table 1, p. 4513; ETH 17929 Table 7, pp. 88-89, DOI 10.3929/ethz-a-005697432",
                                              "blaser":"DOI 10.1016/j.bmc.2019.02.025, Table 3"})
    primary_number={**dict(zip(range(24,31),range(2,9))),**dict(zip(range(205,212),range(10,17))),
                    **dict(zip(range(190,197),range(17,24))),31:9,32:1,197:31,198:32,199:33}
    mixed["journal_compound"]=[primary_number[i] if group=="wuitschik" else i for i,group in zip(mixed.paper_compound,mixed.dataset)]
    mixed["row_id"]=mixed.dataset+"-"+mixed.paper_compound.astype(str)
    for file in ["analysis_input.csv","asap_input.csv","evaluation/primary_audit/rsc_verified_input.csv"]:
        original=pd.read_csv(PROJECT/file,usecols=["connectivity"])
        assert not set(original.connectivity)&set(mixed.connectivity)
    mixed.to_csv(HERE/"structure_and_measurement_audit.csv",index=False)
    print(mixed[["dataset","paper_compound","status","mouse_agreement","unassigned_centers"]].to_string(index=False))
    out=mixed[mixed.status.eq("eligible")].copy()
    assert out.connectivity.is_unique
    assert out.chembl_relation.eq("=").all() and out.chembl_units.eq("mL.min-1.g-1").all()
    assert out.loc[out.dataset.eq("blaser"),"mouse_agreement"].all()
    # Record the independent unit discrepancy. Every prediction uses the primary table.
    np.testing.assert_allclose(out.loc[out.dataset.eq("wuitschik"),"reference_to_primary_mouse_ratio"],1000.)
    assert out.groupby("dataset").size().to_dict()=={"blaser":20,"wuitschik":20}
    assert out.loc[out.dataset.eq("wuitschik"),"unassigned_centers"].eq(0).all()
    out["unit"]="uL/min/mg microsomal protein"
    out["split"]="external"
    out["human_relation"]="eq"
    out["mouse_relation"]="eq"
    out["human_log"]=np.log10(out.human_uL_min_mg)
    out["mouse_log"]=np.log10(out.mouse_uL_min_mg)
    out.to_csv(HERE/"verified_input.csv",index=False)
    extra=mixed.loc[bridge].copy()
    assert len(extra)==1 and extra.iloc[0].journal_compound==9
    for column in ("unit","split","human_relation","mouse_relation"):
        extra[column]=out.iloc[0][column]
    extra["human_log"]=np.log10(extra.human_uL_min_mg)
    extra["mouse_log"]=np.log10(extra.mouse_uL_min_mg)
    extra.to_csv(HERE/"bridge_input.csv",index=False)


if __name__=="__main__":
    main()
