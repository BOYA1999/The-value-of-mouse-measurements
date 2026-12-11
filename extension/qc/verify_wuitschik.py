"""Independent crosswalk to Angew. Chem. Int. Ed. 2008, 47, 4513, Table 1."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "extension" / "external"
CATALOG = ROOT / "data" / "external" / "chembl"

# The order here follows the original printed structure drawings. Values are
# human then mouse in uL/min/mg. The dataset row number comes from the thesis.
# Columns per variant: journal number, thesis number, HLM, MLM.
TRIPLETS = [
    (4, 2, [(17,190,0,16),(2,24,3,7),(10,205,None,None)]),
    (6, 3, [(18,191,23,31),(3,25,6,22),(11,206,120,88)]),
    (5, 2, [(19,192,10,39),(4,26,2,27),(12,207,100,580)]),
    (6, 2, [(20,193,31,89),(5,27,16,55),(13,208,120,120)]),
    (4, 1, [(21,194,7,14),(6,28,21,26),(14,209,5,190)]),
    (5, 1, [(22,195,0,13),(7,29,31,74),(15,210,5,16)]),
    (6, 1, [(23,196,0,18),(8,30,19,230),(16,211,8,39)]),
]
COMPARATORS = [
    (9,31,15,41,"bridged","N1CC2OC(C2)C1"), (31,197,8,18,"piperidine","N1CCCCC1"),
    (32,198,6,18,"pyrrolidine","N1CCCC1"), (33,199,0,11,"azetidine","N1CCC1"),
    (1,32,9,8,"morpholine","N1CCOCC1"),
]


def ring_descriptor(smi):
    """Read the cyclic amine size and location of its distinguishing group from molecular topology."""
    m = Chem.MolFromSmiles(smi)
    n, = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7]
    assert m.HasSubstructMatch(Chem.MolFromSmarts("N-C-c1ccc2c(c1)OCO2"))
    nr, = [r for r in m.GetRingInfo().AtomRings() if n in r]
    candidates = []
    for r in nr:
        atom = m.GetAtomWithIdx(r)
        if r == n:
            continue
        if atom.IsInRingSize(4):
            ox = [ring for ring in m.GetRingInfo().AtomRings() if r in ring and len(ring)==4 and
                  any(m.GetAtomWithIdx(i).GetAtomicNum()==8 for i in ring)]
            if ox:
                candidates.append((r,"oxetane"))
        sides = [a for a in atom.GetNeighbors() if a.GetIdx() not in nr]
        if len([a for a in sides if a.GetAtomicNum()==6 and a.GetTotalNumHs()==3])==2:
            candidates.append((r,"dimethyl"))
        if any(a.GetAtomicNum()==8 and m.GetBondBetweenAtoms(r,a.GetIdx()).GetBondTypeAsDouble()==2 for a in sides):
            candidates.append((r,"carbonyl"))
    anchor, variant = candidates[0]
    assert len(candidates)==1
    return len(nr), len(Chem.GetShortestPath(m,n,anchor))-1, variant, Chem.MolToInchiKey(m)


def crosswalk(review):
    for size,distance,triplet in TRIPLETS:
        for (article,thesis,h,mouse),kind in zip(triplet,["dimethyl","oxetane","carbonyl"],strict=True):
            observed_size, separation, group, key = ring_descriptor(review.at[thesis,"smiles"])
            assert (observed_size, separation, group)==(size,distance,kind)
            yield article,thesis,h,mouse,size,distance,kind,key
    for article,thesis,h,mouse,kind,amine in COMPARATORS:
        # Draw the N-benzyl analogues independently as specified by the source drawings.
        m = Chem.MolFromSmiles("c1cc2c(cc1C"+amine.replace("1","6").replace("2","7")+")OCO2")
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(review.at[thesis,"smiles"]))==Chem.MolToInchiKey(m)
        yield article,thesis,h,mouse,None,None,kind,Chem.MolToInchiKey(m)


def verify():
    review = pd.read_csv(EXT / "structure_and_measurement_audit.csv")
    review = review[review.dataset.eq("wuitschik")].set_index("paper_compound")
    verified = pd.read_csv(EXT / "verified_input.csv")
    retained = verified[verified.dataset.eq("wuitschik")].set_index("paper_compound")
    raw_mouse = pd.read_parquet(CATALOG / "ChEMBL_MLM_CL_unscaled_raw.parquet")
    raw_mouse = raw_mouse[raw_mouse.doc_doi.eq("10.1021/jm9018788")].set_index("standard_inchi_key")
    assert len(raw_mouse)==39 and raw_mouse.index.is_unique
    cat_h = pd.read_parquet(CATALOG / "ChEMBL_HLM_CL_unscaled_aggregated.parquet").set_index("OPENADMET_INCHIKEY")
    checks = []
    all_keys = set()
    exact_keys = set()
    for article,thesis,h,mouse,size,distance,kind,key in crosswalk(review):
        item = review.loc[thesis]
        assert int(item.journal_compound)==article and item.structure_key==key
        assert item.connectivity==key.split("-")[0]
        all_keys.add(item.connectivity)
        expected = [float("nan") if v is None else float(v) for v in (h,mouse)]
        np.testing.assert_allclose(expected,[item.human_uL_min_mg,item.mouse_uL_min_mg],equal_nan=True)
        reference_h,reference_m = np.nan,np.nan
        if mouse is not None:
            matched = raw_mouse.loc[key]
            assert Chem.MolToInchiKey(Chem.MolFromSmiles(matched.canonical_smiles))==key
            assert matched.assay_id==633679 and matched.standard_units=="mL.min-1.g-1"
            assert matched.standard_relation=="=" and matched.assay_organism=="Mus musculus"
            assert key in cat_h.index and cat_h.at[key,"assay_id_count"]==1
            reference_h,reference_m = cat_h.at[key,"standard_value_median"], matched.standard_value
            np.testing.assert_allclose([reference_h,reference_m],np.array([h,mouse])*1000)
        else:
            assert key not in raw_mouse.index and key not in cat_h.index
        positive = h is not None and h>0
        if positive:
            exact_keys.add(item.connectivity)
        strict = positive and article!=9
        if strict:
            accepted = retained.loc[thesis]
            np.testing.assert_allclose([accepted.human_log,accepted.mouse_log],np.log10(expected))
            assert accepted.structure_key==key and bool(accepted.strict_graph_eligible)
        else:
            assert thesis not in retained.index
        decision = "included" if strict else "bridgehead tags absent" if article==9 else "zero human" if h==0 else "unmeasured"
        checks.append(dict(article_number=article,thesis_number=thesis,n_ring_size=size,n_to_anchor_bonds=distance,
                           group=kind,structure_key=key,human_printed=h,mouse_printed=mouse,
                           human_catalog_median=reference_h,mouse_catalog_standard=reference_m,decision=decision))
    assert len(all_keys)==len(review)==26 and len(exact_keys)==21 and len(retained)==20
    assert retained.scaffold.nunique()==17
    for file in ["analysis_input.csv","asap_input.csv","evaluation/primary_audit/rsc_verified_input.csv"]:
        other = pd.read_csv(ROOT/file)
        assert all_keys.isdisjoint(other.connectivity)
        print(file,len(other),other.connectivity.nunique(),"disjoint by first 14 InChIKey characters")
    others = verified[verified.dataset.ne("wuitschik")]
    assert all_keys.isdisjoint(others.connectivity)
    print("Other external series",len(others),"disjoint")
    pd.DataFrame(checks).to_csv(HERE/"wuitschik_independent_crosswalk.csv",index=False)
    print("All 26 table rows, 25 measured pairs, 21 positive pairs, 20 strict graph entries verified.")


if __name__=="__main__":
    verify()
