"""Reconcile Koovits BMCL Tables 1-3 to ChEMBL without using assay values to assign structures."""
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize

out = Path(__file__).resolve().parent
audit = out.parent
project = audit.parent
doi = '10.1016/j.bmcl.2019.126779'
src = 'https://dndi.org/wp-content/uploads/2019/10/Koovits_4azaindole2piperidinederivatesagainstChagas_BioorganicMedicinalChemistryLetters_2019.pdf'
base = 'c2cc3ncccc3[nH]2'
phenyl = 'c4ccccc4'
fluorophenyl = 'c4ccc(F)cc4'
def isox(r): return 'c4cc('+r+')no4'
def amide(right, ring, left): return 'O=C('+right+')'+ring.replace('Ar',left)
sat = 'N1CC(Ar)CCC1'
# Substituents and attachment positions transcribed from the drawings in Tables 1-3.
right1 = {5:isox('C(C)C'),23:phenyl,24:fluorophenyl,25:'c4cc(OC)cc(OC)c4',26:'c4ccc(C#N)cc4',27:'c4ccncc4',28:'c4ccc(C(F)(F)F)cn4',29:'c4ccc(C(F)(F)F)nc4',30:'c4cncnc4',31:'c4ccc(C)o4',32:'c4cc(C(F)(F)F)n[nH]4',33:'c4ccnn4C',34:isox('C5CC5'),35:isox('C(C)(C)C'),36:isox('C(F)(F)F'),37:isox('C(C)(C)O'),38:isox('OC')}
smiles={i:amide(r,sat,base) for i,r in right1.items()}
for i,left in {40:'c2cn3ncccc3n2',41:'c2cc3ncccn3n2',43:'c2cc3nc(OC)ccc3[nH]2',44:'c2cc3nc(C(F)(F)F)ccc3[nH]2',45:'c2cc3nc(Cl)ccc3[nH]2',46:'c2cc3nc(N5CCCC5)ccc3[nH]2',47:'c2cc3nc(NCc5ccccc5)ccc3[nH]2',48:'c2cc3ncc(Cl)cc3[nH]2',49:'c2cc3ncc(C#N)cc3[nH]2',50:'c2cc3ncc(Br)cc3[nH]2',51:'c2cc3ncc(-c5ccccc5)cc3[nH]2'}.items():
    right=phenyl if i in (40,41) else fluorophenyl if i in (43,44,45,46,48) else isox('C(F)(F)F')
    smiles[i]=amide(right,sat,left)
for i,ring,right in [(52,'N1C=C(Ar)CCC1',phenyl),(53,'N1CCC(Ar)CC1',phenyl),(54,'N1CC=C(Ar)CC1',phenyl),(55,'N1CC=C(Ar)CC1',isox('C(C)C')),(56,'N1CC(Ar)CC1',isox('C(F)(F)F')),(57,'Nc1cccc(-Ar)c1',phenyl),(58,'N(C)c1cccc(-Ar)c1',phenyl),(59,'Nc1ccc(-Ar)cc1',phenyl),(60,'N(C)CCAr',phenyl),(61,'N1CC(Ar)OCC1',phenyl)]:
    smiles[i]=amide(right,ring,base)
human = pd.read_parquet(audit/'database/ChEMBL_HLM_CL_unscaled_raw.parquet')
mouse = pd.read_parquet(project/'data/external/chembl/ChEMBL_MLM_CL_unscaled_raw.parquet')
catalog = [df[df.doc_doi.str.lower().eq(doi) & df.assay_id.eq(assay) & df.standard_units.eq('mL.min-1.g-1')] for df,assay in [(human,1843237),(mouse,1843238)]]
baseline=pd.read_csv(audit/'baseline/baseline_structures.csv',dtype=str).fillna('')
rows=[]
for l in (out/'original_values.txt').read_text().splitlines():
    cid,h,m=l.split(); i=int(cid); tab=1 if i<=38 else 2 if i<=51 else 3
    mol=Chem.MolFromSmiles(smiles[i]) if i in smiles else None
    if i in smiles: assert mol is not None
    key=Chem.MolToInchiKey(mol) if mol else ''
    stereo=Chem.FindMolChiralCenters(mol,includeUnassigned=True) if mol else []
    parent=rdMolStandardize.ChargeParent(mol) if mol else None
    parentkey=Chem.MolToInchiKey(parent).split('-')[0] if parent else ''
    exact=h!='NA' and m!='NA' and '<' not in h+m
    row=dict(doi=doi,lab_cluster='AbbVie high-throughput ADME / Koovits collaboration',compound=i,table=tab,page={1:3,2:5,3:6}[tab],source_url=src,
             HLM_reported=h,MLM_reported=m,unit='uL/min/mg microsomal protein',positive_pair=exact,
             smiles=Chem.MolToSmiles(mol) if mol else '',full_inchikey=key,neutral_parent_connectivity=parentkey,
             unassigned_centers=sum(t=='?' for _,t in stereo),scaffold=MurckoScaffold.MurckoScaffoldSmilesFromSmiles(smiles[i]) if mol else '',
             baseline_conflicts='|'.join(sorted(set(baseline.loc[baseline.neutral_parent_connectivity.eq(parentkey),'source_id']))) if parentkey else '')
    for df,species,number in zip(catalog,['human','mouse'],[h,m]):
        rec=df[df.standard_inchi_key.eq(key)]
        row[species+'_catalog']= '|'.join(rec.standard_relation.astype(str)+rec.standard_value.astype(str))
        row[species+'_molregno']='|'.join(rec.molregno.astype(str))
        row[species+'_assay']='|'.join(rec.assay_id.astype(str))
        row[species+'_rounded_concordance']=bool(exact and any((x.standard_relation=='=' and abs(float(x.standard_value)-float(number))<=0.5) for _,x in rec.iterrows()))
    row['representation']=('unmapped' if not mol else 'drawing_stereo_unspecified' if row['unassigned_centers'] else 'defined_drawing')
    rows.append(row)
d=pd.DataFrame(rows)
d.to_csv(out/'original_tables_checked.csv',index=False,encoding='utf-8-sig')
assert len(d)==42 and d.compound.is_unique
print('rows/exact/reconstructed/defined exact',len(d),sum(d.positive_pair),sum(d.smiles!=''),len(d.query('positive_pair and representation=="defined_drawing"')))
print(d.loc[d.positive_pair,['compound','human_catalog','mouse_catalog','representation','baseline_conflicts']].to_string(index=False))
