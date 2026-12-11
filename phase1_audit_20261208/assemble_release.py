"""Assemble the phase-one adjudication ledger. No assay value is used to choose an identity."""
from pathlib import Path
import math
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

P=Path(__file__).resolve().parent
def read(path):
    return pd.read_csv(P/path, dtype=str,keep_default_na=False,encoding='utf-8-sig')
base=read('baseline/baseline_structures.csv')
base_map=base.groupby('neutral_parent_connectivity').source_id.agg(lambda v:'|'.join(sorted(set(v)))).to_dict()
rows=[]
def add(source,doi,compound,loc,h,m,unit,status,smiles,category,reason,raw_file,role='test',converted_h='',converted_m='',external_key=''):
    mol=Chem.MolFromSmiles(smiles) if smiles else None
    if smiles: assert mol is not None,(source,compound,smiles)
    key=Chem.MolToInchiKey(mol) if mol else ''
    if external_key and key: assert key==external_key,(source,compound,key,external_key)
    input_smiles=smiles
    if source=='MacLeod2024' and compound in {'Darunavir','Indinavir','Ritonavir','Rifabutin'}:
        # Retain the registered compound identity and use the conventional amide tautomer.
        edited=Chem.RWMol(mol)
        for nitrogen,carbon,oxygen in mol.GetSubstructMatches(Chem.MolFromSmarts('[N;!a]=[C;!a]-[O;H1;+0]')):
            edited.GetBondBetweenAtoms(nitrogen,carbon).SetBondType(Chem.BondType.SINGLE)
            edited.GetBondBetweenAtoms(carbon,oxygen).SetBondType(Chem.BondType.DOUBLE)
        Chem.SanitizeMol(edited)
        assert Chem.MolToInchiKey(edited)==key,(source,compound)
        input_smiles=Chem.MolToSmiles(edited)
    unresolved=sum(tag=='?' for _,tag in Chem.FindMolChiralCenters(mol,includeUnassigned=True)) if mol else None
    if category in ('direct','documented_conversion','shared_lab') and unresolved:
        category='structure_sensitivity'
        reason+='; numbered parent verified but absolute configuration unresolved in the registered structure'
    if mol:
        parent=rdMolStandardize.ChargeParent(Chem.MolFromSmiles(input_smiles))
        parent_key=Chem.MolToInchiKey(parent).split('-')[0]
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=parent)
    else:
        parent_key,scaffold='',''
    baseline_hit=base_map.get(parent_key,'') if parent_key else ''
    if category in ('direct','documented_conversion','shared_lab') and baseline_hit:
        reason+='; same parent connectivity as earlier source';category='baseline_overlap'
    normalized_h=converted_h if converted_h!='' else h if unit=='uL/min/mg microsomal protein' else ''
    normalized_m=converted_m if converted_m!='' else m if unit=='uL/min/mg microsomal protein' else ''
    def numeric(value):
        try: return float(value) if math.isfinite(float(value)) else ''
        except (ValueError,TypeError): return ''
    normalized_h,normalized_m=numeric(normalized_h),numeric(normalized_m)
    rows.append(dict(source_id=source,doi=doi,compound=compound,source_location=loc,role=role,HLM_reported=h,MLM_reported=m,unit_reported=unit,
                     measurement_status=status,HLM_uL_min_mg=normalized_h,MLM_uL_min_mg=normalized_m,smiles=smiles,model_input_smiles=input_smiles,unassigned_tetrahedral_centers=unresolved,inchikey=key,neutral_parent_connectivity=parent_key,
                     murcko_scaffold=scaffold,previous_source_match=baseline_hit,category=category,reason=reason,source_ledger=raw_file))
f='literature_series/literature_pair_ledger.csv'
for v in read(f).to_dict('records'):
    if v['role']!='test': cat='assay_control'
    elif v['measurement_status']=='transcription_hold': cat='catalog_review'
    elif v['measurement_status']!='positive_point': cat='missing_or_bounded'
    elif v['structure_status']=='verified' and v['source_id']=='EGFR_6b_2022': cat='two_timepoint_sensitivity'
    elif v['structure_status']=='verified': cat='direct'
    elif v['structure_status']=='conflicting_source_structure': cat='catalog_review'
    elif v['smiles']: cat='structure_sensitivity'
    else: cat='measurement_only'
    add(v['source_id'],v['doi'],v['compound'],v['source_location'],v['hlm_source_value'],v['mlm_source_value'],v['unit'],v['measurement_status'],v['smiles'],cat,v['structure_status']+'; '+v['audit_note'],f,v['role'],external_key=v['inchikey'])
f='database/alper_primary_table_all_rows.csv'
for v in read(f).to_dict('records'):
    cat='direct' if v['eligibility']=='exact_both' else 'missing_or_bounded'
    reason=v['structure_evidence']
    if v['compound']=='34': reason+='; original HLM 49 used; catalog 19'
    add('Alper_2023',v['doi'],v['compound'],'Table '+v['table'],v['human_as_printed'],v['mouse_as_printed'],'uL/min/mg microsomal protein',v['eligibility'],v['smiles'],cat,reason,f,external_key=v['inchikey'])
f='database/goyal_abstract_anchors.csv'
for v in read(f).to_dict('records'):
    add('Goyal_2021','10.1016/j.bmc.2020.115879',v['compound'],'Abstract',v['human'],v['mouse'],'uL/min/mg microsomal protein','reported_positive_pair','','measurement_only',v['eligibility'],f)
f='koovits_azaindole/original_tables_checked.csv'
for v in read(f).to_dict('records'):
    point=v['positive_pair']=='True'
    concord=v['human_rounded_concordance']=='True' and v['mouse_rounded_concordance']=='True'
    if not point: cat='missing_or_bounded'
    elif not concord: cat='catalog_review'
    elif v['representation']=='defined_drawing': cat='shared_lab'
    else: cat='structure_sensitivity'
    reason=v['representation']+'; AbbVie also performed ADME in the previously used Koovits series'
    if point and not concord: reason+='; no two-value match in the source-specific catalog within 0.5 reported units'
    add('Koovits_azaindole',v['doi'],v['compound'],'Table '+v['table'],v['HLM_reported'],v['MLM_reported'],v['unit'],'exact_both' if point else 'missing_or_bounded',v['smiles'],cat,reason,f,external_key=v['full_inchikey'])
f='independent_series/paired_records.csv'
for v in read(f).to_dict('records'):
    cat='documented_conversion' if v['source_eligibility']=='primary_candidate' else 'assay_or_structure_sensitivity'
    add(v['paper_id'],v['doi'],v['compound'],v['anchor'],v['human_printed'],v['mouse_printed'],v['origin_unit'],v['source_eligibility'],v['canonical_isomeric_smiles'],cat,v['reason'],f,converted_h=v['hlm_ul_min_mg'],converted_m=v['mlm_ul_min_mg'],external_key=v['inchikey'])
f='independent_series/macleod_nce_measurement_only.csv'
for v in read(f).to_dict('records'):
    interior=v['both_interior']=='1'
    add('MacLeod2024',v['doi'],v['compound_code'],v['source_locator'],v['hlm_printed'],v['mlm_WT_printed'],v['unit'],
        'both_interior' if interior else 'figure_boundary','', 'measurement_only' if interior else 'assay_or_structure_sensitivity',
        'Anonymous NCE; no verified published structure crosswalk; '+v['hlm_figure_scale_flag']+' / '+v['mlm_figure_scale_flag'],f,
        converted_h=v['hlm_ul_min_mg_interior'],converted_m=v['mlm_ul_min_mg_interior'])
f='independent_series/xiong2018_half_life_pairs.csv'
for v in read(f).to_dict('records'):
    cat={'converted_candidate':'documented_conversion','reference_comparator':'assay_control','quarantine_conflict':'catalog_review'}[v['eligibility']]
    add('Xiong_2018',v['doi'],v['compound'],v['source_locator'],v['human_half_life_table_min'],v['mouse_half_life_table_min'],'t1/2 min',v['eligibility'],v['canonical_isomeric_smiles'],cat,
        v['structure_evidence']+'; 0.5 mg/mL; see source file for discrepancies',f,'assay_control' if cat=='assay_control' else 'test',v['hlm_ul_min_mg'],v['mlm_ul_min_mg'],v['inchikey'])
f='fpr2/cyclopentane_all_26.csv'
for v in read(f).to_dict('records'):
    cat={'strict':'direct','hold_stereochemistry':'structure_sensitivity','bound_only':'missing_or_bounded','hold_endpoint_conflict':'catalog_review','hold_positional_identity':'catalog_review'}[v['status']]
    add('FPR2_cyclopentane',v['doi'],v['compound'],'Table '+v['table'],v['human_reported'],v['mouse_reported'],'uL/min/mg microsomal protein',v['status'],v['smiles'],cat,v['eligibility_note'],f,external_key=v['inchikey'])
f='half_life_screen/derived_clint_pairs.csv'
crosswalks={}
for year in ('2015','2020'):
    path=P/'half_life_screen'/f'primary_identity_{year}.csv'
    if path.exists():
        crosswalks[year]=read(path).set_index('molecule_chembl_id',verify_integrity=True)
for v in read(f).to_dict('records'):
    year=v['year']
    matches=crosswalks.get(year)
    ident=matches.loc[v['molecule_chembl_id']] if matches is not None and v['molecule_chembl_id'] in matches.index else None
    verified=ident is not None and ident['verified']=='1'
    comparator=v['status']=='first_generation_reference_comparator'
    label=ident['compound'] if ident is not None and ident['compound'] else v['paper_number_matched_by_numeric_tuple'] or v['molecule_chembl_id']
    location=ident['locator'] if ident is not None else 'ChEMBL compound record '+v['chembl_record_id']
    cat='documented_conversion' if verified else 'assay_control' if comparator else 'catalog_review'
    if not verified and ident is not None and ident.get('connectivity_agreement')=='1': cat='structure_sensitivity'
    reason='Directly reported 0.5 mg/mL for both species; '+(
        ident['evidence'] if ident is not None else 'First-generation reference compound T31' if comparator else 'published identity or measurements have not cleared independent cross-check; catalog only')
    add('Korotchenko_2015' if year=='2015' else 'Acridones_2020',v['doi'],label,location,
        v['human_half_life_min'],v['mouse_half_life_min'],'t1/2 min','positive_half_life' if verified else 'catalog_equal_minutes',
        v['smiles'],cat,reason,f,'assay_control' if comparator else 'test',
        converted_h=v['human_derived_clint_uL_min_mg'],converted_m=v['mouse_derived_clint_uL_min_mg'],external_key=v['full_inchikey'])
d=pd.DataFrame(rows)
def at_least_ten(series):
    values=pd.to_numeric(series,errors='coerce')
    return values.ge(10).where(values.notna()).astype('boolean')
d['mouse_in_asap_quantitative_range']=at_least_ten(d.MLM_uL_min_mg)
d['both_in_asap_quantitative_range']=d.mouse_in_asap_quantitative_range & at_least_ten(d.HLM_uL_min_mg)
tiers=['direct','documented_conversion','shared_lab']
training=base[base.split.eq('train') & base.exact_pair.eq('1')]
assert len(training)==3531+203
training_scaffolds={}
for s,g in training.groupby('source_id'):
    training_scaffolds[s]={MurckoScaffold.MurckoScaffoldSmiles(mol=rdMolStandardize.ChargeParent(Chem.MolFromSmiles(x))) for x in g.smiles.unique()}
d['paired_training_scaffold_seen_in']=['|'.join(sorted(s for s,scafs in training_scaffolds.items() if x and x in scafs)) for x in d.murcko_scaffold]
d['also_in_other_audit_rows']=d.groupby('neutral_parent_connectivity')['source_id'].transform(lambda g:'|'.join(sorted(set(g))) if g.nunique()>1 else '')
d.loc[d.neutral_parent_connectivity.eq(''),'also_in_other_audit_rows']=''
eligible=d[d.category.isin(tiers)].copy()
assert eligible.inchikey.ne('').all()
assert eligible.inchikey.is_unique, eligible[eligible.inchikey.duplicated(False)]
assert eligible.groupby('neutral_parent_connectivity').source_id.nunique().max()==1
assert (eligible[['HLM_uL_min_mg','MLM_uL_min_mg']].astype(float)>0).all().all()
assert not d.duplicated(['doi','compound']).any()
d.to_csv(P/'来源核验总表.csv',index=False,encoding='utf-8-sig')
eligible.to_csv(P/'冻结模型外部评估可用清单.csv',index=False,encoding='utf-8-sig')
tab=pd.crosstab(d.source_id,d.category).reindex(columns=tiers,fill_value=0)
print(tab.to_string());print('Named rows',len(d),'eligible identities',len(eligible),'distinct connectivities',eligible.neutral_parent_connectivity.nunique(),'scaffolds',eligible.murcko_scaffold.nunique())

