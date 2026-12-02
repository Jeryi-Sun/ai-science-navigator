"""One frozen representation mechanism test; no fitted model or waveform front end."""
from __future__ import annotations
import csv
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).parent


def save(name,obj):
    with (ROOT/name).open('x') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def table(name,rows):
    with (ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def distance(a,b):
    return np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)


def score_distances(d,q_labels,r_labels,groups):
    assert np.isfinite(d).all() and (d>=0).all()
    tolerance=d.max(axis=1)*1e-12
    nearest=np.abs(d-d.min(axis=1,keepdims=True))<=tolerance[:,None]
    probabilities=np.column_stack([nearest[:,r_labels==g].sum(1) for g in groups]).astype(float)
    probabilities/=nearest.sum(1,keepdims=True)
    group_index={g:i for i,g in enumerate(groups)}
    scores=probabilities[np.arange(len(d)),[group_index[g] for g in q_labels]]
    auc=[]
    for row,g in zip(d,q_labels):
        positive=row[r_labels==g];negative=np.sort(row[r_labels!=g])
        assert len(positive)>0 and len(negative)>0
        left=np.searchsorted(negative,positive,side='left')
        right=np.searchsorted(negative,positive,side='right')
        auc.append(float(np.mean(1-(left+right)/(2*len(negative)))))
    auc=np.asarray(auc)
    positions=[{'region':g,'queries':int((q_labels==g).sum()),
               'retrieval':float(scores[q_labels==g].mean()),'auc':float(auc[q_labels==g].mean())} for g in groups]
    confusion=np.stack([probabilities[q_labels==g].mean(0) for g in groups])
    return {'retrieval_macro':float(np.mean([p['retrieval'] for p in positions])),
            'auc_macro':float(np.mean([p['auc'] for p in positions])),
            'regions':positions,'confusion':confusion.tolist()},scores,auc,probabilities


def paired(a,b,ix):
    assert [r['region'] for r in a['regions']]==[r['region'] for r in b['regions']]
    d=np.asarray([x['retrieval']-y['retrieval'] for x,y in zip(a['regions'],b['regions'])])
    return {'retrieval_difference':float(d.mean()),'conditional_95pct_interval':np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
            'auc_difference':a['auc_macro']-b['auc_macro'],
            'regions_better':int((d>0).sum()),'regions_tied':int((d==0).sum()),'regions_worse':int((d<0).sum())}


def fixture():
    # Two same-direction reference vectors at different radii: only raw keeps identity.
    r=np.array([[1.,-1.,0.,0.],[2.,-2.,0.,0.]])
    q=r[[1]];rl=np.array(['a','b']);ql=np.array(['b'])
    a,score,auc,_=score_distances(distance(q,r),ql,rl,['b'])
    assert score.tolist()==[1.] and auc.tolist()==[1.]
    ru=r/np.linalg.norm(r,axis=1,keepdims=True);qu=q/np.linalg.norm(q,axis=1,keepdims=True)
    # Include both labels in probabilities while having query support for both labels.
    _,score,auc,_=score_distances(distance(ru,ru),rl,rl,['a','b'])
    assert np.allclose(score,.5) and np.allclose(auc,.5)
    assert np.allclose(2*distance(q,r),distance(2*q,2*r))


def main():
    assert json.loads((ROOT/'ADMISSION_COMPLETED.json').read_text())['gate']=='passed'
    save('EVALUATION_STARTED.json',{'utc':datetime.now(timezone.utc).isoformat(),
         'protocol':(ROOT/'PROTOCOL.md').read_text(),
         'acquisition_detail':(ROOT/'ACQUISITION_ADMISSION.md').read_text(),
         'code':Path(__file__).read_text(),'fitted_models':0,'old_confirmation_accessed':False})
    fixture()
    rows=list(csv.DictReader((ROOT/'split.csv').open()))
    labels=np.asarray([r['region'] for r in rows]);groups=sorted(set(labels));assert len(groups)==39
    t=np.asarray([[float(r[f'centered_{j}_seconds']) for j in range(4)] for r in rows])
    norms=np.linalg.norm(t,axis=1,keepdims=True);assert (norms>0).all()
    unit=t/norms
    role=np.asarray([r['role'] for r in rows]);refs=np.flatnonzero(role=='reference');queries=np.flatnonzero(role=='query')
    permuted_norms=norms.copy();rng=np.random.default_rng(2026102304)
    for index in [refs,queries]: permuted_norms[index]=norms[index[rng.permutation(len(index))]]
    representations={'raw':t,'unit':unit,'radius_only':norms,'radius_shuffled':unit*permuted_norms}
    # Numeric common-translation control with event-dependent shifts, before centering.
    shifted=t+(np.arange(len(t))%31*.001)[:,None]
    shifted=shifted-shifted[:,[0]];shifted-=shifted.mean(1,keepdims=True)
    translation_error=float(np.max(np.abs(shifted-t)))
    assert translation_error<5e-15
    rng=np.random.default_rng(2026102303);ix=rng.integers(0,len(groups),(10000,len(groups)))
    results={};event_rows=[]
    for direction,rindex,qindex in [('forward',refs,queries),('reverse',queries,refs)]:
        methods={}
        for method,features in representations.items():
            d=distance(features[qindex],features[rindex])
            stats,scores,aucs,probs=score_distances(d,labels[qindex],labels[rindex],groups)
            methods[method]=stats
            for k,i in enumerate(qindex):
                event_rows.append({'direction':direction,'method':method,'region':labels[i],
                    'row':int(rows[i]['row']),'retrieval':float(scores[k]),'auc':float(aucs[k]),
                    'nearest_region_fractions':json.dumps({g:float(p) for g,p in zip(groups,probs[k]) if p>0},sort_keys=True)})
            if method=='raw':
                control=score_distances(distance(2*features[qindex],2*features[rindex]),labels[qindex],labels[rindex],groups)[0]
                assert control['retrieval_macro']==stats['retrieval_macro'] and control['auc_macro']==stats['auc_macro']
            if method=='unit':
                angular=2*np.arcsin(np.clip(d/2,0,1))
                angle_stats=score_distances(angular,labels[qindex],labels[rindex],groups)[0]
                assert abs(angle_stats['retrieval_macro']-stats['retrieval_macro'])<1e-12
        results[direction]={'methods':methods,'raw_minus_unit':paired(methods['raw'],methods['unit'],ix),
                            'raw_minus_shuffled':paired(methods['raw'],methods['radius_shuffled'],ix)}
    # Block-label randomization, both representations evaluated on exactly the same permutations.
    matrices={m:np.asarray(results['forward']['methods'][m]['confusion']) for m in ['raw','unit']}
    rng=np.random.default_rng(2026102305);nulls=[]
    for b in range(999):
        permutation=rng.permutation(len(groups))
        r=float(matrices['raw'][np.arange(len(groups)),permutation].mean())
        u=float(matrices['unit'][np.arange(len(groups)),permutation].mean())
        nulls.append({'permutation':b,'raw':r,'unit':u,'difference':r-u})
    observed={'raw':results['forward']['methods']['raw']['retrieval_macro'],
              'unit':results['forward']['methods']['unit']['retrieval_macro'],
              'difference':results['forward']['raw_minus_unit']['retrieval_difference']}
    null_report={}
    for k,obs in observed.items():
        values=np.asarray([r[k] for r in nulls])
        null_report[k]={'observed':obs,'null_mean':float(values.mean()),
                         'null_95pct_range':np.quantile(values,[.025,.975]).tolist(),
                         'p_one_sided':float((1+np.sum(values>=obs))/1000)}
    # Predeclared grouping-span sensitivity; original roles are retained without refitting.
    span=np.asarray([float(r['span_seconds']) for r in rows]);short=span<=.002
    sr=refs[short[refs]];sq=queries[short[queries]]
    sensitive={'events_excluded':int((~short).sum()),'original_roles_preserved':True}
    if all(np.any(labels[sr]==g) and np.any(labels[sq]==g) for g in groups):
        mm={m:score_distances(distance(representations[m][sq],representations[m][sr]),labels[sq],labels[sr],groups)[0] for m in ['raw','unit']}
        sensitive.update(applicable=True,methods=mm,raw_minus_unit=paired(mm['raw'],mm['unit'],ix))
    else: sensitive.update(applicable=False,reason='At least one region lacks reference or query after fixed span restriction')
    main_delta=results['forward']['raw_minus_unit'];shuffle_delta=results['forward']['raw_minus_shuffled']
    criteria={'primary_gain_at_least_5pp':main_delta['retrieval_difference']>=.05,
              'primary_interval_above_zero':main_delta['conditional_95pct_interval'][0]>0,
              'primary_auc_positive':main_delta['auc_difference']>0,
              'reverse_direction_positive':results['reverse']['raw_minus_unit']['retrieval_difference']>0,
              'raw_beats_shuffled_interval':shuffle_delta['conditional_95pct_interval'][0]>0,
              'raw_label_association_p_at_most_001':null_report['raw']['p_one_sided']<=.01,
              'implementation_controls_passed':True}
    output={'directions':results,'paired_bootstrap_seed':2026102303,'bootstrap_replicates':10000,
            'regions':groups,'events':len(rows),'references':len(refs),'queries':len(queries),
            'label_null':null_report,'two_ms_sensitivity':sensitive,'criteria':criteria,
            'mechanism_replication_passed':all(criteria.values()),
            'common_translation_max_error_seconds':translation_error}
    save('results.json',output);table('event_results.csv',event_rows);table('label_null.csv',nulls)
    region_rows=[]
    for direction,info in results.items():
        for method,stats in info['methods'].items():
            for record in stats['regions']: region_rows.append({'direction':direction,'method':method,**record})
    table('region_results.csv',region_rows)
    save('EVALUATION_COMPLETED.json',{'utc':datetime.now(timezone.utc).isoformat(),
          'mechanism_replication_passed':all(criteria.values()),'criteria':criteria,
          'fitted_models':0,'old_confirmation_accessed':False,'frontends_modified':False})
    print(json.dumps({'events':len(rows),'references':len(refs),'queries':len(queries),
       'directions':{d:{'methods':{m:{k:s[k] for k in ['retrieval_macro','auc_macro']} for m,s in v['methods'].items()},
                        'raw_minus_unit':v['raw_minus_unit'],'raw_minus_shuffled':v['raw_minus_shuffled']} for d,v in results.items()},
       'criteria':criteria,'pass':all(criteria.values()),'null':null_report,
       'two_ms_sensitivity':{k:v for k,v in sensitive.items() if k!='methods'}},ensure_ascii=False),flush=True)


if __name__=='__main__':
    try: main()
    except Exception:
        save('EVALUATION_FAILED.json',{'utc':datetime.now(timezone.utc).isoformat(),'error':traceback.format_exc()})
        raise
