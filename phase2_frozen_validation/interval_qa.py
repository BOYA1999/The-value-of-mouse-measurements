"""Check transferred prediction intervals from original seed predictions and source values."""
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean

from independent_qa import HERE, INPUT, PROJECT, close, original_pair, read, require


CORE = {'gnn_mouse_direct','gnn_mouse_residual','gnn_structure','rf_mouse','rf_structure','mouse_linear'}
ENCODER = {'foundation_structure','foundation_mouse'}
NOMINAL = (80,90,95)


def base_inputs():
    calibration = {}
    for r in read(PROJECT/'asap_input.csv'):
        if r['split']=='test' and r['human_relation']=='eq' and r['mouse_relation']=='eq':
            require(r['row_id'] not in calibration,'Duplicate native calibration compound')
            calibration[r['row_id']] = (float(r['human_log']), r['structure_key'])
    require(len(calibration)==95,'Expected 95 released test pairs')
    by_seed=defaultdict(dict)
    for r in read(PROJECT/'models/asap/predictions.csv'):
        k,mdl = r['row_id'],r['model']
        if k not in calibration or mdl not in CORE:
            continue
        close(r['human_log'],calibration[k][0],'Seed file human value')
        require(r['structure_key']==calibration[k][1], 'Seed file structure')
        require(r['seed'] not in by_seed[mdl,k],'Duplicate seed')
        by_seed[mdl,k][r['seed']] = float(r['prediction'])
    paired_errors=defaultdict(dict)
    for (mdl,k),numbers in by_seed.items():
        seeds={'-1'} if mdl=='mouse_linear' else {'17','41','79'}
        require(set(numbers)==seeds,'Native ensemble incomplete')
        paired_errors[mdl][k] = abs(mean(numbers.values())-calibration[k][0])
    for r in read(PROJECT/'foundation/predictions.csv'):
        if r['dataset']=='asap':
            k=r['row_id']
            require(r['structure_key']==calibration[k][1], 'Encoder file structure')
            close(r['human_log'],calibration[k][0],'Encoder calibrant')
            for mdl in ENCODER:
                require(k not in paired_errors[mdl],'Duplicate encoder prediction')
                paired_errors[mdl][k] = abs(float(r[mdl])-calibration[k][0])
    quant={}
    for mdl in sorted(CORE|ENCODER):
        require(set(paired_errors[mdl])==set(calibration),'Calibration identity alignment')
        sorted_residuals=sorted(paired_errors[mdl].values())
        for pct in NOMINAL:
            ordinal=(96*pct+99)//100
            quant[mdl,pct]=(ordinal,sorted_residuals[ordinal-1])
    require([quant['gnn_mouse_direct',p][0] for p in NOMINAL]==[77,87,92],'Finite-sample ranks')
    labels={}
    for r in read(INPUT):
        (h,m),_ = original_pair(r)
        labels[r['source_id'],r['compound']]=(h,m,r['category'],r['doi'])
    est = {}
    for filename in ['core_predictions.csv','molformer_predictions.csv']:
        for r in read(HERE/filename):
            mdl=r['model']
            if r.get('model_source',r.get('training_source'))!='asap' or mdl not in CORE|ENCODER:
                continue
            k=(r['source_id'],r['compound'])
            require(r['doi']==labels[k][3] and r['category']==labels[k][2], 'External identity')
            require((mdl,k) not in est,'Duplicate external prediction')
            est[mdl,k]=float(r.get('pred_log10',r.get('prediction')))
    require(len(est)==8*86,'External prediction coverage')
    return labels,est,quant,paired_errors


def independent_counts(labels,est,quant):
    hits={}
    bounds={}
    for (mdl,pct),(rank,q) in quant.items():
        mult=10**q
        for k,(h,m,category,doi) in labels.items():
            center=est[mdl,k]
            lower,upper=(10**center)/mult,(10**center)*mult
            covered=lower<=h<=upper
            require(covered==(abs(math.log10(h)-center)<=q),'Log and physical coverage')
            hits[mdl,pct,k]=int(covered)
            bounds[mdl,pct,k]=(lower,upper)
    return hits,bounds


def selected(scope,paper,labels):
    if scope=='paper':
        return [k for k in labels if k[0]==paper]
    if scope=='all':
        return list(labels)
    if scope in {'direct','documented_conversion','shared_lab'}:
        return [k for k,v in labels.items() if v[2]==scope]
    if scope=='direct_both_ge10':
        return [k for k,(h,m,category,doi) in labels.items() if category=='direct' and min(h,m)>=10]
    if scope=='direct_mouse_ge10':
        return [k for k,(h,m,category,doi) in labels.items() if category=='direct' and m>=10]
    raise AssertionError(scope)


def headline(labels,hits,quant):
    counts={}
    for nominal in NOMINAL:
        k,q=quant['gnn_mouse_direct',nominal]
        scopes={}
        for scope in ['direct','direct_both_ge10','direct_mouse_ge10']:
            group=selected(scope,'ALL',labels)
            scopes[scope]=dict(covered=sum(hits['gnn_mouse_direct',nominal,item] for item in group),n=len(group))
        counts[nominal]=dict(rank=k,half_width_log10=q,full_width_log10=2*q,one_side_fold=10**q,coverage=scopes)
    return counts


def main():
    labels,est,quant,errors=base_inputs()
    hits,bounds=independent_counts(labels,est,quant)
    result={'status':'PENDING'}
    try:
        paths,counts=compare_published(labels,est,quant,errors,hits,bounds)
        checked=[INPUT,PROJECT/'asap_input.csv',PROJECT/'models/asap/predictions.csv',PROJECT/'foundation/predictions.csv',
                 HERE/'core_predictions.csv',HERE/'molformer_predictions.csv',HERE/'interval_plan.md',*paths]
        result.update(status='PASS',checked=counts,
                      calibration_sample_size=95,reference='ASAP held-out quantitative pairs',
                      direct_gnn=headline(labels,hits,quant),sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in checked})
    except Exception as exc:
        result.update(status='FAIL',failure=f'{type(exc).__name__}: {exc}')
    (HERE/'interval_qa.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['status']=='PASS' else 1


def compare_published(labels,est,quant,errors,hits,bounds):
    calibration_file=HERE/'interval_calibration.csv'
    coverage_file=HERE/'interval_coverage.csv'
    compound_file=HERE/'intervals_by_compound.csv'
    for r in read(calibration_file):
        k=(r['model'],round(100*float(r['nominal_coverage'])))
        n,q=quant[k]
        require(int(r['n_calibration'])==len(errors[k[0]])==95,'Calibrant count')
        require(int(r['order_statistic'])==n,'Conformal order statistic')
        close(q,r['half_width_log10'],'Calibration residual quantile')
        close(2*q,r['width_log10'],'Physical to log full width')
        close(10**q,r['multiplicative_factor'],'Prediction fold half width')
    coverage_keys=set()
    for r in read(coverage_file):
        mdl,pct=r['model'],round(100*float(r['nominal_coverage']))
        scope='paper' if r['scope']=='source' else r['scope']
        tag=(scope,r['source_id'],mdl,pct)
        require(tag not in coverage_keys, 'Duplicate coverage summary')
        coverage_keys.add(tag)
        group=selected(scope,r['source_id'],labels)
        total=sum(hits[mdl,pct,k] for k in group)
        n,q=quant[mdl,pct]
        require(len(group)==int(r['n']) and total==int(r['hits']), 'Reported successes or denominator')
        close(r['coverage'],total/len(group),'Coverage fraction')
        close(r['width_log10'],2*q,'Coverage table width')
        close(r['multiplicative_factor'],10**q,'Coverage table fold')
    require(len(coverage_keys)==16*8*3, 'All three nominal levels, eight models, six pooled and ten paper scopes')
    checked_rows=set()
    for r in read(compound_file):
        mdl,pct=r['model'],round(100*float(r['nominal_coverage']))
        item=(r['source_id'],r['compound'])
        key=(mdl,pct,item)
        require(key not in checked_rows, 'Duplicate molecule interval')
        checked_rows.add(key)
        h,m,category,doi=labels[item]
        require((category,doi)==(r['category'],r['doi']), 'Interval measurement identifier')
        close(r['HLM_uL_min_mg'],h,'Paper human value',1e-6)
        close(r['MLM_uL_min_mg'],m,'Paper mouse value',1e-6)
        require((r['hit'].lower()=='true')==bool(hits[key]), 'Compound interval hit')
        require(int(r['order_statistic'])==quant[mdl,pct][0], 'Compound interval order')
        center=est[mdl,item]
        q=quant[mdl,pct][1]
        close(r['pred_log10'],center,'Original point estimate')
        close(r['lower_log10'],center-q,'Lower log endpoint')
        close(r['upper_log10'],center+q,'Upper log endpoint')
        close(r['lower_uL_min_mg'],bounds[key][0], 'Lower physical endpoint',1e-6)
        close(r['upper_uL_min_mg'],bounds[key][1], 'Upper physical endpoint',1e-6)
    require(checked_rows==set(hits),'Coverage of all per-compound interval records')
    return [calibration_file,coverage_file,compound_file],dict(calibration_pairs=len(errors)*95,order_statistics=len(quant),
                conditional_coverage_rows=len(coverage_keys),individually_verified_physical_intervals=len(checked_rows))


if __name__=='__main__':
    raise SystemExit(main())
