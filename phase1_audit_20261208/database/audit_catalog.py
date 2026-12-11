"""Audit source-specific ChEMBL candidates and reproduce the Alper et al. table crosswalk."""
from pathlib import Path
import hashlib
import json
import re
from urllib.parse import quote

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
PIN = 'c95aff3aa35e0adfb2f684889b495d39948fdf71'
CATALOG = ('https://github.com/OpenADMET/data-catalogs/blob/' + PIN
           + '/catalogs/activities/ChEMBL_Microsomal/ChEMBL35_Microsome/unscaled/')
MOUSE = PROJECT / 'data/external/chembl/ChEMBL_MLM_CL_unscaled_raw.parquet'
HUMAN = OUT / 'ChEMBL_HLM_CL_unscaled_raw.parquet'
NOV = '10.1021/acsmedchemlett.3c00136'
GOY = '10.1016/j.bmc.2020.115879'
KOOV = '10.1016/j.bmcl.2019.126779'
OLD = {'10.1039/d0md00165a','10.1002/anie.200800450','10.1021/jm9018788',
       '10.1016/j.bmc.2019.02.025','10.1021/acsinfecdis.4c00659','10.6019/chembl5442168'}
ALIEN = r'hepatocyt|plasma|blood|unbound|hepat(?:ic)? clearance|s9 fraction|intestinal|kidney|lung|with(?:out)?\s+(?:udp|an inhibitor)|glucuronid'
MASS = 'mL.min-1.g-1'

def screen(d, species):
    organism = {'human':'Homo sapiens','mouse':'Mus musculus'}[species]
    rules = {
        'species':d.assay_organism.eq(organism),
        'CL':d.standard_type.eq('CL'),
        'exact_positive':d.standard_relation.eq('=') & d.standard_value.gt(0),
        'mass_based':d.standard_units.eq(MASS),
        'liver_microsomes':d.assay_description.str.contains(r'(?=.*(?:liver|hepatic))(?=.*microsom)',case=False,regex=True,na=False)
                              & (d.assay_tissue.isna() | d.assay_tissue.str.lower().eq('liver')),
        'exclude_other_endpoints':~d.assay_description.str.contains(ALIEN,case=False,regex=True,na=False),
        'point_value_without_comment':d.activity_comment.isna(),
        'id':d.standard_inchi_key.notna() & d.doc_doi.notna() & d.canonical_smiles.notna(),
        'original_research':~d.doc_doi.str.lower().fillna('').isin(OLD) & ~d.doc_doi.str.contains(r'^10\.6019/',case=False,na=False)
                            & ~d.doc_title.str.contains(r'ASAP|ExpansionRx',case=False,na=False),
    }
    keep=pd.Series(True,index=d.index)
    flow=[{'species':species,'step':'raw','remaining_records':len(d)}]
    for name,condition in rules.items():
        keep &= condition.fillna(False)
        flow.append({'species':species,'step':name,'remaining_records':int(keep.sum())})
    return d[keep].copy(),flow

def aggregate(d):
    cols=['doc_id','doc_doi','standard_inchi_key','canonical_smiles','standard_value','assay_id','assay_description','doc_pubmed_id','doc_title','doc_authors','molregno','compound_name','doc_year']
    d=d[cols].copy()
    out=[]
    for (doc,key),g in d.groupby(['doc_id','standard_inchi_key']):
        a=g.iloc[0]
        out.append(dict(doc_id=doc,doc_doi=a.doc_doi.lower(),key=key,canonical_smiles=a.canonical_smiles,
                        n_records=len(g),n_assays=g.assay_id.nunique(),
                        values='|'.join(str(v) for v in sorted(g.standard_value.unique())),
                        value=g.standard_value.median() if g.assay_id.nunique()==1 else None,
                        assays='|'.join(str(i) for i in sorted(g.assay_id.unique())),
                        descriptions=' | '.join(g.assay_description.unique()),molregno=a.molregno,
                        pubmed_id=a.doc_pubmed_id,title=a.doc_title,authors=a.doc_authors,year=a.doc_year))
    return pd.DataFrame(out)

def table_link(n):
    address='https://cdn.ncbi.nlm.nih.gov/pmc/blobs/c1fc/10424326/'
    return address+('490c71027785/ml3c00136_0010.jpg' if n==2 else '5c39e3223bea/ml3c00136_0012.jpg')

def cl(value):
    if value=='ND': return 'missing',None
    rel=value[0] if value[0] in '<>' else '='
    return rel,float(value.lstrip('<>'))

def produce_novartis(h,m):
    # Core and R groups encoded from the published scaffold/structure drawings, before
    # matching any values. Ring index 5 is reserved for R groups. Compound 34 is
    # independently named with the S configuration in the authors' abstract.
    core='Cc1cc(N2CCc3c(c(C)nn3CC34CCC({R})(CC3)CC4)C2)c2cnn(C)c2n1'
    raw=[
     (2,'N','19','15'),(11,'NC','<15','28'),(12,'N(C)C','34','33'),
     (13,'NC5CCC5','52','77'),(14,'NC5COC5','57','60'),
     (15,'NS(=O)(=O)C','107','ND'),(16,'NC(=O)C','63','ND'),
     (17,'NCCOC','27','<15'),(18,'N5CCC5','96','65'),(19,'N5CCCC5','62','24'),
     (20,'N5CCOCC5','130','246'),(21,'N5C[C@@H](C)O[C@@H](C)C5','130','440'),
     (22,'NCC(F)F','423','ND'),(23,'NC(=O)CNCC','35','96'),
     (24,'NC(=O)CN(C)CC','463','>700'),(25,'NC(=O)CN(C)C','147','104'),
     (26,'NC(=O)CN5CCCC5','329','531'),(27,'NC(=O)[C@@H](C)NC','<15','120'),
     (28,'NC(=O)[C@H](C)NC','<15','42'),(29,'NC(=O)CN5CCC5','90','ND'),
     (30,'NCC(=O)N(C)C','31','<15'),(31,'N5CCN(C)C(=O)C5','39','103'),
     (32,'N5CCN(C)CC5=O','71','251'),(33,'NC(=O)[C@H]5COCCN5','54','382'),
     (34,'NC(=O)[C@@H]5COCCN5','49','52'),(35,'NC(=O)[C@@H]5CNCCO5','135','93')]
    rows=[]
    for number,group,ht,mt in raw:
        mol=Chem.MolFromSmiles(core.format(R=group)); key=Chem.MolToInchiKey(mol)
        table=2 if number<=22 else 3
        row={'doi':NOV,'source':'Alper_Novartis_2023','compound':number,'table':table,
             'table_image':table_link(table),'paper':'https://doi.org/'+NOV,'R_smiles_from_drawing':group,
             'smiles':Chem.MolToSmiles(mol),'inchikey':key,
             'scaffold':MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
             'rdkit_chiral_centers':str(Chem.FindMolChiralCenters(mol,includeUnassigned=True)),
             'source_unit':'uL/min/mg','matrix':'liver microsomes',
             'structure_evidence':'common scaffold plus the individually drawn substituent and stereobonds; standardized full InChIKey compared with each available species record'}
        for prefix,tab,tableval in [('human',h,ht),('mouse',m,mt)]:
            rel,num=cl(tableval)
            same=tab[tab.doc_doi.eq(NOV)&tab.standard_inchi_key.eq(key)]
            row[prefix+'_as_printed']=tableval
            row[prefix+'_relation']=rel
            row[prefix+'_value_or_bound']=num
            row[prefix+'_catalog_value']='|'.join(str(v) for v in sorted(same.standard_value.dropna().unique()))
            row[prefix+'_catalog_assay_id']='|'.join(str(v) for v in sorted(same.assay_id.unique()))
            row[prefix+'_catalog_molregno']='|'.join(str(v) for v in sorted(same.molregno.unique()))
            row[prefix+'_catalog_value_status']=('no_record_in_snapshot' if same.empty else 'agrees' if rel=='=' and num in same.standard_value.tolist() else 'differs')
        row['eligibility']=('exact_both' if row['human_relation']==row['mouse_relation']=='='
                            else 'missing_species' if 'missing' in [row['mouse_relation'],row['human_relation']] else 'censored')
        if row['eligibility']=='exact_both':
            assert row['human_catalog_assay_id'] and row['mouse_catalog_assay_id'],row
            assert row['mouse_catalog_value_status']=='agrees',row
            assert row['human_catalog_value_status']==('differs' if number==34 else 'agrees'),row
        rows.append(row)
    out=pd.DataFrame(rows)
    assert out.inchikey.nunique()==26 and len(rows)==26
    out.to_csv(OUT/'alper_primary_table_all_rows.csv',index=False)
    out[out.eligibility.eq('exact_both')].to_csv(OUT/'alper_exact_structure_pairs.csv',index=False)
    return out

def main():
    h=pd.read_parquet(HUMAN);m=pd.read_parquet(MOUSE)
    a,fa=screen(h,'human');b,fb=screen(m,'mouse')
    j=aggregate(a).merge(aggregate(b),on=['doc_id','doc_doi','key'],suffixes=('_h','_m'),validate='1:1')
    j['pub_url']='https://doi.org/'+j.doc_doi
    j['chembl_structure_lookup']=j.key.map(lambda k:'https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key='+k)
    j['eligibility']='candidate_only_source_denominator_protocol_structure_and_bounds_require_check'
    j.loc[(j.n_assays_h>1)|(j.n_assays_m>1),'eligibility']='several_assays_within_document_no_summary'
    j.to_csv(OUT/'database_candidate_pairs.csv',index=False)
    counts=j.groupby(['doc_doi','title_h','pub_url']).agg(candidate_pairs=('key','size'),single_assay_per_species=('eligibility',lambda s:int(s.str.startswith('candidate_only').sum()))).reset_index().sort_values('candidate_pairs',ascending=False)
    counts.to_csv(OUT/'database_source_queue.csv',index=False)
    pd.DataFrame(fa+fb).to_csv(OUT/'database_selection_flow.csv',index=False)
    alper=produce_novartis(h,m)
    go=j[j.doc_doi.eq(GOY)]
    anchors=[]
    for label,hv,mv in [('4b',177,177),('24e',59.1,86.8)]:
        cand=go[go.value_h.eq(hv)&go.value_m.eq(mv)]
        assert len(cand)==1
        c=cand.iloc[0]
        anchors.append(dict(compound=label,human=hv,mouse=mv,unit='uL/min/mg',paper='https://pubmed.ncbi.nlm.nih.gov/33271453/',eligibility='measurement_verified; independent_number_to_structure_mapping_pending',candidate_key=c.key,candidate_smiles=c.canonical_smiles_h))
    pd.DataFrame(anchors).to_csv(OUT/'goyal_abstract_anchors.csv',index=False)
    source=dict(catalog_commit=PIN,input_human_sha256=hashlib.sha256(HUMAN.read_bytes()).hexdigest(),
                input_mouse_sha256=hashlib.sha256(MOUSE.read_bytes()).hexdigest(),
                raw_human=len(h),raw_mouse=len(m),catalog_candidate_doc_structure_pairs=len(j),catalog_candidate_unique_keys=j.key.nunique(),
                catalog_candidate_documents=j.doc_id.nunique(),catalog_candidate_dois=j.doc_doi.nunique(),
                alper_counts=alper.eligibility.value_counts().to_dict(),goyal_catalog_candidates=len(go))
    (OUT/'database_counts.json').write_text(json.dumps(source,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(source,indent=2))
if __name__=='__main__': main()
