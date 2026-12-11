"""Describe HLM availability in the native test rosters conditional on exact MLM.

The primary roster uses the study's curated testing identities, including the
original median-on-log-scale rule for within-identity duplicates. The secondary
roster retains every official test record. Within each roster and campaign,
rank exact mouse values with average ranks for ties. Assign (rank-0.5)/N to
left-closed quartile bins [0,.25), [.25,.50), [.50,.75), [.75,1]. Matches
never span bins. Raw bounds, numeric ASAP values below 10, blanks, and
recorded invalid values have different meanings and are tracked separately.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT))
from prepare_data import measurement


def read(path):
    return pd.read_csv(PROJECT/path, dtype=str, keep_default_na=False)


def raw_key(text):
    text=text.strip()
    if not text:
        return '',None
    op=text[0] if text[0] in '<>' else '='
    return op,float(text.lstrip('<>').strip())


def rosters(campaign):
    diffs=[]
    if campaign=='expansion':
        fields={'Molecule Name':'row_id','HLM CLint':'human_raw','MLM CLint':'mouse_raw'}
        raw=read('data/expansion/expansion_data_raw.csv')[list(fields)].rename(columns=fields)
        split=read('data/expansion/expansion_data_test.csv')[list(fields)].rename(columns=fields)
        origin=split.merge(raw,on='row_id',how='left',validate='one_to_one',suffixes=('_split',''))
        assert len(origin)==2282 and origin.notna().all().all()
        for species in ['human','mouse']:
            field=species+'_raw'
            different=origin[field].map(raw_key)!=origin[field+'_split'].map(raw_key)
            for row in origin.loc[different,['row_id',field+'_split',field]].itertuples(index=False,name=None):
                diffs.append(dict(campaign=campaign,row_id=row[0],species=species,challenge_test_cell=row[1],
                                  source_raw_cell=row[2],used_cell=row[2]))
    else:
        raw=read('data/external/ADMET.csv')
        origin=raw[raw.Set.eq('Test')][['Molecule Name','HLM','MLM']].rename(
            columns={'Molecule Name':'row_id','HLM':'human_raw','MLM':'mouse_raw'}).copy()
        assert len(origin)==126 and origin.row_id.is_unique
    for species in ['human','mouse']:
        values=[measurement(t,campaign=='asap') for t in origin[species+'_raw']]
        origin[species+'_relation'],origin[species+'_log']=zip(*values)
    audit=read(campaign+'_audit.csv').query("split=='test'")
    report=origin.merge(audit,on='row_id',suffixes=('','_audit'),validate='one_to_one')
    assert len(report)==len(origin)==len(audit)
    for field in ['human_raw','mouse_raw','human_relation','mouse_relation']:
        assert report[field].equals(report[field+'_audit'])
    curated=read('asap_input.csv' if campaign=='asap' else 'analysis_input.csv').query("split=='test'")
    curated=curated.merge(origin[['row_id','human_raw','mouse_raw']],on='row_id',how='left',validate='one_to_one')
    assert set(curated.row_id)==set(audit.loc[audit.action.eq('included'),'row_id'])
    counts=read(f'evaluation/{campaign}/qualifier_counts.csv').query("split=='test'").set_index('human_relation')
    actual=pd.crosstab(curated.human_relation,curated.mouse_relation)
    expected=counts[actual.columns].astype(int).reindex(actual.index)
    np.testing.assert_array_equal(actual,expected)
    return [('curated_test',curated),('official_test_rows',origin)],diffs


def describe(campaign,scope,data):
    unit='mL/min/kg' if campaign=='expansion' else 'uL/min/mg'
    exact=data[data.mouse_relation.eq('eq')].copy()
    exact['mouse_log']=pd.to_numeric(exact.mouse_log,errors='raise')
    assert np.isfinite(exact.mouse_log).all()
    native=10**exact.mouse_log
    exact['mouse_native']=native
    midpoint=(exact.mouse_log.rank(method='average')-.5)/len(exact)
    exact['quartile']=np.minimum(3,np.floor(midpoint*4).astype(int))+1
    assert exact.groupby('mouse_log').quartile.nunique().max()==1
    below_floor={s:0 for s in ('human','mouse')}
    if campaign=='asap':
        for species in below_floor:
            below_floor[species]=sum(op=='=' and value<10 for op,value in data[species+'_raw'].map(raw_key))
    rows=[]
    for label,group in [('all',exact)]+[(f'Q{k}',g) for k,g in exact.groupby('quartile',sort=True)]:
        values=group.human_relation
        raw=group.human_raw.map(raw_key)
        raw_op=raw.str[0]
        floor=(raw_op.eq('=') & raw.str[1].lt(10) & values.eq('lt') & (campaign=='asap'))
        counts=dict(exact=values.eq('eq').sum(),
                    source_lt=(values.eq('lt') & raw_op.eq('<')).sum(),
                    source_gt=(values.eq('gt') & raw_op.eq('>')).sum(),
                    below_reliable_floor=floor.sum(),
                    missing=values.eq('missing').sum(),
                    invalid=values.isin(['zero','lt_zero']).sum())
        n=len(group)
        assert sum(counts.values())==n
        assert (values.eq('missing')==raw_op.eq('')).all()
        counts['any_record']=n-counts['missing']
        counts['quantitative_or_bounded']=counts['any_record']-counts['invalid']
        rows.append(dict(campaign=campaign,roster=scope,quartile=label,n_test_roster=len(data),
                         n_mouse_exact_in_roster=len(exact),n=n,mouse_unit=unit,
                         mouse_native_min=group.mouse_native.min(),mouse_native_max=group.mouse_native.max(),
                         total_test_human_numeric_below_floor=below_floor['human'],
                         total_test_mouse_numeric_below_floor=below_floor['mouse'],
                         **{'human_'+k+'_n':int(v) for k,v in counts.items()},
                         **{'human_'+k+'_fraction':v/n for k,v in counts.items()}))
    assert sum(x['n'] for x in rows[1:])==rows[0]['n']
    return rows


def main():
    result=[]
    differences=[]
    for campaign in ('expansion','asap'):
        datasets,changed=rosters(campaign)
        differences.extend(changed)
        for scope,data in datasets:
            result.extend(describe(campaign,scope,data))
    pd.DataFrame(result).to_csv(HERE/'observed_availability.csv',index=False)
    pd.DataFrame(differences).to_csv(HERE/'observed_availability_source_differences.csv',index=False)


if __name__=='__main__':
    main()
