"""Post-build integrity checks for the local release and its reporting denominators."""
from pathlib import Path
import hashlib
import json
import urllib.parse
from html.parser import HTMLParser
import pandas as pd
from rdkit import Chem

P=Path(__file__).resolve().parent
def read(path): return pd.read_csv(P/path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
class Links(HTMLParser):
    def __init__(self): super().__init__();self.anchors=[]
    def handle_starttag(self, tag, attrs):
        if tag=='a': self.anchors.append(dict(attrs)['href'])
release_name='冻结模型外部评估可用清单.csv'
all_rows=read('来源核验总表.csv'); release=read(release_name)
assert len(all_rows)>=len(release) and release.inchikey.is_unique
assert not all_rows.duplicated(['doi','compound']).any()
allowed={'direct','documented_conversion','shared_lab'}
selection=all_rows[all_rows.category.isin(allowed)].reset_index(drop=True)
pd.testing.assert_frame_equal(selection,release)
assert release.previous_source_match.eq('').all() and release.role.eq('test').all()
assert (release[['HLM_uL_min_mg','MLM_uL_min_mg']].astype(float)>0).all().all()
assert release.unassigned_tetrahedral_centers.astype(float).eq(0).all()
half=read('half_life_screen/derived_clint_pairs.csv')
verified_half=half[half.ready_for_strict_rescoring.eq('1')]
released_half=release[release.source_id.isin(['Korotchenko_2015','Acridones_2020'])]
assert set(released_half.inchikey)==set(verified_half.full_inchikey)
for item in released_half.itertuples():
    assert abs(float(item.HLM_uL_min_mg)*float(item.HLM_reported)*0.5-693.1471805599453)<1e-7
    assert abs(float(item.MLM_uL_min_mg)*float(item.MLM_reported)*0.5-693.1471805599453)<1e-7
for row in release.itertuples():
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(row.model_input_smiles))==row.inchikey
    assert (P/row.source_ledger).is_file()
baseline=read('baseline/baseline_structures.csv')
assert not set(release.neutral_parent_connectivity)&set(baseline.neutral_parent_connectivity)
pre=read('pretraining/evaluation_structure_audit.csv');assert len(pre)==610
new=read('pretraining/new_series_input_audit.csv')
assert set(zip(new.source_id,new.compound,new.inchikey))==set(zip(release.source_id,release.compound,release.inchikey))
assert new.source_csv_sha256.nunique()==1 and new.source_csv_sha256.iloc[0]==hashlib.sha256((P/release_name).read_bytes()).hexdigest()
assert new[['input_seen_in_expansion_supervised_train','input_seen_in_asap_supervised_train']].eq('False').all().all()
assert new.within_checkpoint_token_limit.eq('True').all() and new.unknown_tokens.astype(int).sum()==0
r=(P/'第一阶段数据审计报告.html').read_text(encoding='utf8');links=Links();links.feed(r)
for a in links.anchors:
    if not urllib.parse.urlsplit(a).scheme: assert (P/urllib.parse.unquote(a.split('#')[0])).exists(),a
assert f'{len(release)} 个可评估' in r
files=sorted(set([release_name,'来源核验总表.csv','第一阶段数据审计报告.html','公开检索记录.md']+list(all_rows.source_ledger.unique())+['database/database_source_queue.csv','pretraining/evaluation_structure_audit.csv','baseline/baseline_structures.csv']))
files.extend(['half_life_screen/primary_identity_2015.csv','half_life_screen/primary_identity_2020.csv','half_life_screen/database_equal_minutes.psv'])
files.append('pretraining/new_series_input_audit.csv')
checks={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in files}
record=dict(data_audit_date='2026-12-08',reviewed_rows=len(all_rows),eligible_experimental_identities=len(release),eligible_connectivities=release.neutral_parent_connectivity.nunique(),eligible_scaffolds=release.murcko_scaffold.replace('',pd.NA).nunique(),eligible_origins=release.groupby(['source_id','category']).size().rename('n').reset_index().to_dict('records'),sha256=checks)
(P/'审计清单校验.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('Verified',len(release),'eligible rows;',len(files),'hashes;',len(links.anchors),'report links')

