"""Independent arithmetic, identity, unit, denominator and bootstrap checks.

This checker never imports the scoring or analysis modules. It joins on the
published source and compound name, and reconstructs outcomes from the archived
paper-table transcriptions in their original units.
"""
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
AUDIT = PROJECT / 'phase1_audit_20261208'
INPUT = AUDIT / '冻结模型外部评估可用清单.csv'
EXPECTED = '38d96bf0856533889da4d57ba3a57dc86cac60d0f5fcc6d23f4463956cbaa782'
TWO = math.log10(2)
GNN, BASE, LINEAR = 'gnn_mouse_direct', 'gnn_structure', 'mouse_linear'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, tolerance=3e-8):
    require(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance),
            f'{message}: {actual} vs {expected}')


@lru_cache(maxsize=None)
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def original_pair(row):
    name = row['source_id']
    if name in ('Korotchenko_2015', 'Acridones_2020'):
        year = '2015' if name == 'Korotchenko_2015' else '2020'
        source = AUDIT / 'half_life_screen' / f'primary_identity_{year}.csv'
        table = [x for x in read(source) if x['compound'] == row['compound'] and x['verified'] == '1']
        cols = ('hlm_original', 'mlm_original') if year == '2015' else ('human_half_life_min', 'mouse_half_life_min')
    else:
        source = AUDIT / row['source_ledger']
        table = [x for x in read(source) if (x['doi'], x['compound']) == (row['doi'], row['compound'])]
        cols = {
            'Aarhus_2023': ('hlm_source_value', 'mlm_source_value'),
            'Modukuri_2023': ('hlm_source_value', 'mlm_source_value'),
            'Pankiewicz_2021': ('hlm_source_value', 'mlm_source_value'),
            'FPR2_cyclopentane': ('human_reported', 'mouse_reported'),
            'Alper_2023': ('human_as_printed', 'mouse_as_printed'),
            'Koovits_azaindole': ('HLM_reported', 'MLM_reported'),
            'MacLeod2024': ('human_printed', 'mouse_printed'),
            'Xiong_2018': ('human_half_life_table_min', 'mouse_half_life_table_min'),
        }[name]
    require(len(table) == 1, f'Ambiguous primary row {name}/{row["compound"]}')
    raw = tuple(float(table[0][key]) for key in cols)
    for v, field in zip(raw, ['HLM_reported', 'MLM_reported']):
        close(v, row[field], f'Printed {field}')
    if row['unit_reported'] == 't1/2 min':
        pair = [1000 * math.log(2) / (0.5 * time) for time in raw]
    elif row['unit_reported'] == 'mL/min/g liver':
        require(name == 'MacLeod2024', 'Unexpected g liver scale outside Dundee')
        pair = [v * 1000 / 52.5 for v in raw]
    else:
        require(row['unit_reported'] == 'uL/min/mg microsomal protein', 'Undocumented unit')
        pair = raw
    for v, field in zip(pair, ['HLM_uL_min_mg', 'MLM_uL_min_mg']):
        close(v, row[field], f'Unit transformation {name}/{row["compound"]}', 1e-6)
    return pair, source


def stratified_interval(primary, values):
    """Independent high-precision simulation to check reported 5,000-draw tails."""
    rng = np.random.default_rng(684399)
    simulated = np.zeros(100000)
    papers = sorted({a[0] for a in primary})
    for paper in papers:
        groups = defaultdict(list)
        for a in primary:
            if a[0] == paper:
                groups[values[a]['scaffold']].append(values[a]['gnn_delta'])
        n = sum(map(len, groups.values()))
        clusters = list(groups.values())
        samples = rng.integers(len(clusters), size=(len(simulated),len(clusters)))
        sums = np.array([sum(x) for x in clusters])
        counts = np.array([len(x) for x in clusters])
        simulated += (n / len(primary)) * sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return np.quantile(simulated, [0.015, 0.025, 0.035, 0.965, 0.975, 0.985]).tolist()


def audit(record):
    checksums = {}
    record['sha256'] = checksums

    def hash_file(p):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        checksums[str(p.relative_to(PROJECT))] = digest
        return digest

    require(hash_file(INPUT) == EXPECTED, 'Prespecified release checksum')
    hash_file(HERE / 'analysis_plan.md')
    release, obs, pred = {}, {}, {}
    raw_sources = set()
    for r in read(INPUT):
        a = (r['source_id'], r['compound'])
        require(a not in release, 'Duplicate source-compound label')
        release[a] = r
        (h, m), original = original_pair(r)
        raw_sources.add(original)
        obs[a] = dict(h=math.log10(h), m=math.log10(m), scaffold=r['murcko_scaffold'])
    for f in sorted(raw_sources):
        hash_file(f)
    require(Counter(r['category'] for r in release.values()) == {'direct':55,'documented_conversion':27,'shared_lab':4}, 'Gate denominators')
    require(len({r['neutral_parent_connectivity'] for r in release.values()}) == 84, 'Connectivity keys')
    require(len({v['scaffold'] for v in obs.values()}) == 56, 'Scaffold denominator')
    require(sum(v['h'] >= 1 and v['m'] >= 1 for v in obs.values()) == 75, 'Native support n')
    require(sum(v['m'] >= 1 for v in obs.values()) == 80, 'Observable mouse support n')
    for filename in ['core_predictions.csv','molformer_predictions.csv']:
        p = HERE / filename
        hash_file(p)
        for r in read(p):
            a = (r['source_id'],r['compound'])
            require((r['doi'], r['category']) == (release[a]['doi'],release[a]['category']), 'Predicate-label identity')
            source = r.get('model_source',r.get('training_source'))
            key = (source,r['model'],a)
            require(key not in pred, 'Duplicate model prediction')
            pred[key] = float(r.get('pred_log10',r.get('prediction')))
            require(math.isfinite(pred[key]), 'Nonfinite prediction')
    require(len(pred) == 2 * 10 * 86, 'Complete model coverage')
    for training in ('asap','expansion'):
        path = PROJECT/'models'/training/'runtime.json'
        hash_file(path)
        runtime = json.loads(path.read_text(encoding='utf-8'))
        for a, v in obs.items():
            close(pred[training,'mouse_identity',a], v['m'], 'Native physical-identity comparator')
            input_shift, output_shift = (math.log10(3.915), math.log10(1.17)) if training == 'expansion' else (0,0)
            center = v['m'] + input_shift
            close(pred[training,LINEAR,a],
                  runtime['mouse_linear_intercept'] + center*runtime['mouse_linear_slope'] - output_shift,
                  'Archived linear calibration and cross-unit shift')
            close(pred[training,'median_offset',a],center+runtime['median_offset']-output_shift,'Median scale convention')
    primary = [a for a, r in release.items() if r['category'] == 'direct']
    def difference(src, model, ref, keys):
        error = [abs(pred[src,model,a] - obs[a]['h']) for a in keys]
        reference = [abs(pred[src,ref,a] - obs[a]['h']) for a in keys]
        return (statistics.mean(x-y for x,y in zip(error,reference)),
                statistics.mean(int(x<=TWO)-int(y<=TWO) for x,y in zip(error,reference)))
    for a, v in obs.items():
        v['gnn_delta'] = difference('asap',GNN,BASE,[a])[0]
    def select(row):
        scope=row['scope']
        if scope=='paper':
            return [a for a in obs if a[0]==row['source_id']]
        if scope in ('direct','shared_lab','documented_conversion'):
            return [a for a in obs if release[a]['category']==scope]
        require(scope in ('all','all_both_ge10','all_mouse_ge10','direct_both_ge10','direct_mouse_ge10'),f'Undeclared scope {scope}')
        group=primary if scope.startswith('direct_') else list(obs)
        if scope.endswith('both_ge10'):
            return [a for a in group if obs[a]['m']>=1 and obs[a]['h']>=1]
        if scope.endswith('mouse_ge10'):
            return [a for a in group if obs[a]['m']>=1]
        return group
    published_file = HERE / 'paired_contrasts.csv'
    hash_file(published_file)
    rows = read(published_file)
    checked = 0
    primary_aggregate = []
    for r in rows:
        group = select(r)
        d,two = difference(r['model_source'],r['model'],r['reference'],group)
        require(len(group) == int(r['n']), 'Published paired denominator')
        require(len({obs[a]['scaffold'] for a in group}) == int(r['n_scaffolds']), 'Published scaffold count')
        close(d,r['delta_mae'],'Published paired MAE')
        close(two,r['delta_within_twofold'],'Published twofold change')
        checked += 1
        if r['scope']=='direct' and (r['model_source'],r['model'],r['reference'])==('asap',GNN,BASE):
            primary_aggregate.append(r)
    require(checked==396 and len(primary_aggregate)==1, 'Missing paired aggregates')
    row = primary_aggregate[0]
    ci = [float(row['delta_mae_lo']), float(row['delta_mae_hi'])]
    bands = stratified_interval(primary, obs)
    require(bands[0]<=ci[0]<=bands[2] and bands[3]<=ci[1]<=bands[5], 'Primary CI outside independent Monte Carlo tail tolerance')
    by_paper = {name: difference('asap',GNN,BASE,[a for a in primary if a[0]==name])[0] for name in sorted({a[0] for a in primary})}
    paths={name:HERE/(name+'.csv') for name in ('by_source_metrics','source_robustness','largest_error_increases','per_compound_errors')}
    for path in paths.values():
        hash_file(path)
    for r in read(paths['by_source_metrics']):
        group=select(r)
        errors=[pred[r['model_source'],r['model'],a]-obs[a]['h'] for a in group]
        close(r['mae'], statistics.mean(abs(x) for x in errors),'Marginal MAE')
        close(r['within_twofold'], statistics.mean(abs(x)<=TWO for x in errors),'Marginal factor two')
        close(r['bias'], statistics.mean(errors),'Mean signed error')
        close(r['rmse'], math.sqrt(statistics.mean(x*x for x in errors)),'RMSE')
    encoder_file=AUDIT/'pretraining'/'new_series_input_audit.csv'
    hash_file(encoder_file)
    encoder={(e['source_id'],e['compound']):e['encoder_input_nonisomeric_smiles'] for e in read(encoder_file)}
    for r in read(paths['source_robustness']):
        group=select(r)
        subsets=defaultdict(list)
        for a in group:
            if r['method']=='omit_paper' and a[0]==r['omitted_source_id']:
                continue
            label={'omit_paper':'retained','equal_paper':a[0],
                   'equal_connectivity':release[a]['neutral_parent_connectivity'],'equal_encoder_input':encoder[a]}[r['method']]
            subsets[label].append(a)
        deltas=[difference(r['model_source'],r['model'],r['reference'],s) for s in subsets.values()]
        close(r['delta_mae'],statistics.mean(x for x,y in deltas),'Omission or alternative weighting')
        close(r['delta_within_twofold'],statistics.mean(y for x,y in deltas),'Omission or alternative weighting - twofold')
        require(int(r['n'])==sum(map(len,subsets.values())),'Sensitivity denominator')
    for r in read(paths['per_compound_errors']):
        a=(r['source_id'],r['compound'])
        require(r['inchikey']==release[a]['inchikey'] and r['doi']==release[a]['doi'] and r['category']==release[a]['category'],'Assessment row aligned to release')
        src,model,reference=r['model_source'],r['model'],r['reference']
        close(r['observed_log10'],obs[a]['h'],'Printed human result to observed log')
        close(r['pred_log10'],pred[src,model,a],'Prediction row alignment')
        close(r['reference_log10'],pred[src,reference,a],'Reference row alignment')
        d,two=difference(src,model,reference,[a])
        close(r['delta_mae'],d,'Per-compound error change')
        close(r['delta_within_twofold'],two,'Per-compound change in factor-two accuracy')
    expected_loss={}
    for paper in {a[0] for a in obs}:
        losing=[a for a in obs if a[0]==paper and obs[a]['gnn_delta']>0]
        for rank,a in enumerate(sorted(losing,key=lambda a:obs[a]['gnn_delta'],reverse=True)[:3],1):
            expected_loss[a]=rank
    published_loss={(r['source_id'],r['compound']):int(r['worsening_rank_in_paper']) for r in read(paths['largest_error_increases'])}
    require(published_loss==expected_loss,'Per-paper rank and membership of largest increases')
    biggest = sorted(primary, key=lambda a:obs[a]['gnn_delta'], reverse=True)[:5]
    record.update(matched_prediction_rows=len(pred), article_compound_mappings=len(release), original_data_sources=len(raw_sources),
                  paired_contrasts_recalculated=checked, descriptive_metrics_checked=len(read(paths['by_source_metrics'])),
                  robustness_results_checked=len(read(paths['source_robustness'])), per_compound_contrasts_checked=len(read(paths['per_compound_errors'])),
                  independently_ranked_paper_failure_cases=len(expected_loss),
                  primary_delta=statistics.mean(obs[a]['gnn_delta'] for a in primary),
                  primary_gnn_assisted_minus_linear=difference('asap',GNN,LINEAR,primary)[0],
                  primary_scaffold_bootstrap_ci=ci, independent_100000_draw_ci=[bands[1],bands[4]],
                  primary_source_deltas=by_paper,
                  primary_paper_equal_mean=statistics.mean(by_paper.values()),
                  primary_rows_where_assistance_reduced_error=sum(obs[a]['gnn_delta']<0 for a in primary),
                  primary_rows_where_assistance_increased_error=sum(obs[a]['gnn_delta']>0 for a in primary),
                  direct_panel_largest_error_increases=[dict(source_id=a[0],compound=a[1],increase=obs[a]['gnn_delta']) for a in biggest])


if __name__ == '__main__':
    report = {'status':'FAIL','method':'Independent source and compound joins, paper-native unit conversion, component-level error arithmetic.'}
    try:
        audit(report)
        report['status']='PASS'
    except Exception as exc:
        report['failure']=f'{type(exc).__name__}: {exc}'
    (HERE/'independent_qa.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='sha256'},ensure_ascii=False))
    sys.exit(0 if report['status']=='PASS' else 1)
