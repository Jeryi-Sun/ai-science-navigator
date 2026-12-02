"""Frozen-input preparation and output checks; run on Linux with Python 3.10.

This program never generates semantic annotations or calls a language model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FINAL = Path('data/final')
RELEASE = 'navigator-question-library-v1'
BATCH = 10


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def jsonl(path, values):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in values))


def environment():
    release = (FINAL / 'current').resolve()
    assert release.name == RELEASE, f'Current release changed: {release}'
    assert json.loads((release / 'manifest.json').read_text())['status'] == 'complete'
    return release


def selected_records(path, ids, nested=False):
    result = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row['problem']['item_id'] if nested else row['item_id']
            if key in ids:
                assert key not in result, (str(path), key)
                result[key] = (row, number)
    assert set(result) == ids, (str(path), sorted(ids - set(result)))
    return result


def prepare():
    release = environment()
    assert not (OUT / 'inputs').exists() or not any((OUT / 'inputs').iterdir()), 'Refusing to overwrite frozen inputs'
    df = pd.read_csv(ROOT / 'papers/analysis/fig3_followup_20261007/joined_analysis.csv', keep_default_na=False)
    assert len(df) == df.item_id.nunique() == 24349 and set(df.release_id) == {RELEASE}
    df = df[df.readiness_class.isin(['A', 'B']) & df.ai_level.le(3) & df.general_level.le(3)].copy()
    assert len(df) == 3031
    old_pilot = pd.read_csv(ROOT / 'papers/analysis/fig3_target_pilot_20261008/sample_manifest.csv')
    pilot_ids = old_pilot.sort_values('pilot_index').item_id.tolist()
    assert len(pilot_ids) == len(set(pilot_ids)) == 60 and set(pilot_ids) <= set(df.item_id)
    order = pilot_ids + sorted(set(df.item_id) - set(pilot_ids))
    rows = df.set_index('item_id').to_dict('index')
    paths = {'general':'general_solution/general_solution_assessments.jsonl',
             'ai':'solved/solved_assessments.jsonl', 'route':'gap/research_routes.jsonl',
             'agent2':'agent2/canonical_dossiers.jsonl', 'agent3':'agent3/ranked.jsonl'}
    sources = {name: selected_records(release / 'merged' / path, set(order), name == 'route')
               for name, path in paths.items()}
    (OUT / 'inputs').mkdir(exist_ok=True)
    (OUT / 'annotations').mkdir(exist_ok=True)
    packets, reading, index_rows, description_variants = [], [], [], []
    for index, key in enumerate(order, 1):
        row = rows[key]
        g, a, r, d, readiness = [sources[name][key][0] for name in ['general', 'ai', 'route', 'agent2', 'agent3']]
        assert g['canonical_problem'] == a['canonical_problem'] == r['problem']['canonical_problem'] == row['canonical_problem'], ('canonical question mismatch', key)
        assert d['item_id'] == key
        assert g['general_solution_level'] == row['general_level'] >= row['ai_level'] == a['solved_level']
        assert r['readiness']['overall_class'] == row['readiness_class']
        # Ranked release schema has been validated in the source join; check its class if exposed.
        if 'overall_class' in readiness:
            assert readiness['overall_class'] == row['readiness_class']
        flags = []
        if d['problem_description'] != g['canonical_problem']:
            flags.append('dossier_description_not_verbatim_question; inspect retained description')
            description_variants.append({'index':index,'item_id':key,'question':g['canonical_problem'],
                                         'dossier_description':d['problem_description']})
        if a['solved_level'] == 1 and g['general_solution_level'] >= 2 and g.get('dominant_solution_method') == 'AI':
            flags.append('AI_Lv1_but_General_dominant_method_AI; not proof of AI absence')
        if a['solved_level'] != r['solution_status']['level']:
            flags.append('historic_route_AI_level_differs_from_current; use current AI assessment')
        for obj in [g, a]:
            for flag in obj.get('source_reliability_flags', []):
                flags.append(str(flag))
        packet = {'index':index, 'item_id':key, 'phase':'calibration' if index <= 60 else 'bulk',
                  'field':row['field'], 'subfield':row['subfield'], 'topic_id':row['topic_id'],
                  'source_cohort':row['source_cohort'], 'question':g['canonical_problem'],
                  'readiness_class':row['readiness_class'],
                  'general':{k:g.get(k) for k in ['general_solution_level','label','scope_coverage','dominant_solution_method',
                      'solved_components','remaining_named_scope','reasoning','confidence','retrieval_cutoff','key_papers']},
                  'ai':{k:a.get(k) for k in ['solved_level','solved_label','reasoning','confidence','key_paper','key_papers']},
                  'ai_support':{k:d.get(k) for k in ['problem_description','search_space_evidence','objective_function_evidence',
                      'data_or_simulator_evidence','current_bottlenecks','references']},
                  'historical_proposed_ai_role':{k:r['advisory']['model_solution_disposition'].get(k)
                      for k in ['direct_model_role','research_process_ai_role']},
                  'source_flags':list(dict.fromkeys(flags)),
                  'provenance':{'release_id':RELEASE, 'source_locations':{
                      name:{'path':str(release / 'merged' / path),'line_1based':sources[name][key][1]}
                      for name,path in paths.items()}}}
        packets.append(packet)
        projection = {k:v for k,v in packet.items() if k != 'provenance'}
        projection['general'] = {k:v for k,v in packet['general'].items() if k not in ['key_papers','confidence','retrieval_cutoff','label']}
        projection['ai'] = {k:v for k,v in packet['ai'].items() if k not in ['key_papers','key_paper','confidence','solved_label']}
        projection['ai_support'] = {k:v for k,v in packet['ai_support'].items() if k != 'references'}
        reading.append(projection)
        index_rows.append({'index':index,'item_id':key,'phase':packet['phase'],'field':row['field'],
                           'source_cohort':row['source_cohort'],'readiness_class':row['readiness_class'],
                           'ai_level':a['solved_level'],'general_level':g['general_solution_level']})
    jsonl(OUT / 'inputs/all_packets.jsonl', packets)
    jsonl(OUT / 'input_question_variants.jsonl', description_variants)
    for start in range(0, len(packets), BATCH):
        end = min(start+BATCH, len(packets))
        suffix = f'{start+1:04d}_{end:04d}.jsonl'
        jsonl(OUT / 'inputs' / ('batch_' + suffix), packets[start:end])
        jsonl(OUT / 'inputs' / ('review_' + suffix), reading[start:end])
    pd.DataFrame(index_rows).to_csv(OUT / 'input_index.csv', index=False)
    manifest = {'analysis_id':OUT.name,'status':'calibration_ready','created_at':datetime.now(timezone.utc).isoformat(),
                'release_id':RELEASE,'population_n':3031,'calibration_n':60,'bulk_n':2971,
                'filter':'readiness in A/B and AI Lv1–3 and General Lv1–3',
                'model_config':{'model':'R03','reasoning_effort':'medium','source':'independent record review','token_usage':None},
                'annotation_unit':'prospective AI output relative to retained scientific residual',
                'prior_pilot_reannotated':True,'input_retrieval_cutoff':'2026-09-04',
                'category_literature_search_date':'2026-10-08','new_per_question_search':False,
                'formal_release_modified':False,'worker_assignments':[],
                'dossier_description_nonverbatim_n':len(description_variants),
                'input_counts':{k:dict(Counter(str(x[k]) for x in index_rows)) for k in ['phase','field','source_cohort','ai_level','general_level']},
                'reading_projection':'No decision text truncation; reference bodies and provenance omitted from review files only.'}
    dump(OUT / 'run_manifest.json', manifest)
    assert environment() == release
    print(json.dumps({'status':manifest['status'],'records':3031,'batches':(len(packets)+BATCH-1)//BATCH,
                      'review_bytes':sum((OUT/'inputs'/p.name).stat().st_size for p in (OUT/'inputs').glob('review_*.jsonl'))}))


def resolve(obj, path):
    for part in path.split('.'):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def check_row(row, packet, book):
    fields = {'index','item_id','baseline_zh','remaining_target_zh','target_basis','target_issue',
              'primary_category','ai_alignment','ai_output_zh','incremental_value_zh','judgment_zh','anchors','flags'}
    assert set(row) == fields, ('fields', row['item_id'], set(row)^fields)
    assert type(row['index']) is int and row['index'] == packet['index']
    assert row['target_basis'] in book['target_basis'] and row['target_issue'] in book['target_issues']
    assert row['ai_alignment'] in book['alignment']
    for key in ['baseline_zh','judgment_zh']:
        assert isinstance(row[key],str) and len(row[key].strip()) >= 10, (row['item_id'], key)
    assert isinstance(row['flags'],list) and all(isinstance(x,str) and x for x in row['flags'])
    assert set(packet['source_flags']) <= set(row['flags']), ('lost source flag',row['item_id'])
    if row['target_basis'] == 'unresolved':
        assert row['remaining_target_zh'] is None and row['target_issue'] != 'none'
        assert row['ai_alignment'] == 'unsupported'
    else:
        assert isinstance(row['remaining_target_zh'],str) and len(row['remaining_target_zh'].strip()) >= 10
    if row['ai_alignment'] == 'unsupported':
        assert all(row[k] is None for k in ['primary_category','ai_output_zh','incremental_value_zh'])
    else:
        assert row['primary_category'] in {x['id'] for x in book['categories']}
        assert row['target_basis'] != 'unresolved'
        assert all(isinstance(row[k],str) and len(row[k].strip()) >= 10 for k in ['ai_output_zh','incremental_value_zh'])
    assert isinstance(row['anchors'],list) and len(row['anchors']) >= 2
    for anchor in row['anchors']:
        assert set(anchor) == {'role','path','quote'} and anchor['role'] in {'target','baseline','ai'}
        text = resolve(packet,anchor['path'])
        assert isinstance(text,str) and isinstance(anchor['quote'],str)
        short_question = (anchor['path'] == 'question' and anchor['role'] == 'target'
                          and 0 < len(text.strip()) < 8 and anchor['quote'] == text)
        assert (short_question or len(anchor['quote'].strip()) >= 8) and anchor['quote'] in text, ('quote mismatch',row['item_id'],anchor)
    assert any(a['path']=='question' and a['role']=='target' for a in row['anchors'])
    assert any(a['path'].startswith('general.') and a['role']=='baseline' for a in row['anchors'])
    if row['ai_alignment'] != 'unsupported':
        assert any(a['path'].startswith('ai_support.') and not a['path'].startswith('ai_support.references') and a['role']=='ai' for a in row['anchors'])
    if row['ai_alignment'] == 'direct':
        assert any(a['path']=='ai_support.data_or_simulator_evidence' and a['role']=='ai' for a in row['anchors'])


def validate(mode, start=None, end=None):
    scoped=start is not None or end is not None
    if scoped:
        assert mode=='validate' and (start,end) in {(481,1330),(1331,2180),(2181,3031)}, 'Invalid worker validation scope'
    environment()
    packets = {x['item_id']:x for x in read_rows(OUT / 'inputs/all_packets.jsonl')}
    assert len(packets)==3031
    book=json.loads((OUT/'codebook_v1.json').read_text())
    frozen=OUT/'codebook_frozen.json'
    if frozen.exists():
        assert json.loads(frozen.read_text())==book, 'Frozen codebook changed'
    deferred_paths=[OUT/'deferred_records.jsonl']
    deferred_paths += [OUT/f'deferred_records_{start:04d}_{end:04d}.jsonl'] if scoped else sorted(OUT.glob('deferred_records_[0-9]*.jsonl'))
    deferred=[]
    for path in deferred_paths:
        if not path.exists():
            continue
        entries=read_rows(path)
        if path.name!='deferred_records.jsonl':
            lower,upper=map(int,path.stem.removeprefix('deferred_records_').split('_'))
            assert (lower,upper) in {(481,1330),(1331,2180),(2181,3031)}
            assert all(lower<=entry['index']<=upper for entry in entries), ('Deferred record outside worker range',path.name)
        deferred.extend(entries)
    deferred_ids={x['item_id'] for x in deferred}
    assert len(deferred)==len(deferred_ids), 'Duplicate deferred record'
    for entry in deferred:
        assert entry['item_id'] in packets and entry['index']==packets[entry['item_id']]['index']
        assert entry['status'] in {'held_after_safety_interruption','safety_scope_deferred','scope_deferred_pending_review'}
        assert isinstance(entry['reason'],str) and len(entry['reason'].strip())>=10
    if scoped:
        packets={key:packet for key,packet in packets.items() if start<=packet['index']<=end}
        deferred=[row for row in deferred if row['item_id'] in packets]
        deferred_ids={row['item_id'] for row in deferred}
    population_n=len(packets)
    outputs=[]
    for path in sorted((OUT/'annotations').glob('batch_*.jsonl')):
        if scoped:
            first,last=map(int,path.stem.removeprefix('batch_').split('_'))
            if last<start or first>end:
                continue
            assert start<=first<=last<=end, ('Batch crosses worker boundary',path.name)
        batch=read_rows(path)
        expected={x['item_id'] for x in read_rows(OUT/'inputs'/path.name)}-deferred_ids
        assert {x['item_id'] for x in batch}==expected, ('batch coverage',path.name)
        outputs.extend(batch)
    assert len(outputs)==len({x['item_id'] for x in outputs}), 'Duplicate annotation'
    assert not ({x['item_id'] for x in outputs} & deferred_ids), 'Annotated/deferred overlap'
    errors=[]
    for row in outputs:
        try:
            assert row['item_id'] in packets
            check_row(row,packets[row['item_id']],book)
        except (AssertionError,KeyError,TypeError,ValueError,IndexError) as exc:
            errors.append({'item_id':row.get('item_id'),'index':row.get('index'),'error':str(exc)})
    report={'status':'fail' if errors else 'pass','population_n':population_n,
            'scope_indices':[start,end] if scoped else [1,3031],
            'completed_n':len(outputs),'missing_n':population_n-len(outputs),
            'deferred_n':len(deferred),'pending_n':population_n-len(outputs)-len(deferred),
            'error_n':len(errors),'errors':errors,'alignment_counts':dict(Counter(x.get('ai_alignment') for x in outputs)),
            'basis_counts':dict(Counter(x.get('target_basis') for x in outputs)),
            'category_counts':dict(Counter(x.get('primary_category') or 'unsupported' for x in outputs)),
            'exact_anchor_n':sum(len(x.get('anchors',[])) for x in outputs),
            'meaning':'Structural/source checks, not expert scientific accuracy.'}
    report_path=OUT/f'validation_{start:04d}_{end:04d}.json' if scoped else OUT/'validation.json'
    dump(report_path,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    assert not errors, 'Fix rejected annotations; no silent fallback'
    if scoped:
        return outputs,packets,book
    manifest=json.loads((OUT/'run_manifest.json').read_text())
    manifest['validated_n']=len(outputs)
    manifest['missing_n']=3031-len(outputs)
    manifest['deferred_n']=len(deferred)
    manifest['pending_n']=3031-len(outputs)-len(deferred)
    manifest['last_validated_at']=datetime.now(timezone.utc).isoformat()
    if mode=='freeze':
        assert not frozen.exists() and {x['index'] for x in outputs}==set(range(1,61))
        dump(frozen,book)
        manifest['status']='bulk_ready'
        manifest['codebook_frozen_at']=datetime.now(timezone.utc).isoformat()
        dump(OUT/'run_manifest.json',manifest)
    if mode=='finalize':
        assert frozen.exists() and len(outputs)==3031 and not deferred, 'Cannot finalize an incomplete or deferred population'
        outputs.sort(key=lambda x:x['index'])
        jsonl(OUT/'annotations_all_3031.jsonl',outputs)
        flat=[]
        for x in outputs:
            p=packets[x['item_id']]
            flat.append({**{k:v for k,v in x.items() if k not in ['anchors','flags']},
                         'field':p['field'],'source_cohort':p['source_cohort'],
                         'ai_level':p['ai']['solved_level'],'general_level':p['general']['general_solution_level'],
                         'readiness_class':p['readiness_class'],'flags':'; '.join(x['flags']),
                         'release_id':RELEASE,'model':'R03','reasoning_effort':'medium'})
        table=pd.DataFrame(flat)
        table.to_csv(OUT/'annotations_all_3031.csv',index=False)
        table.fillna({'primary_category':'unsupported'}).groupby(['field','target_basis','ai_alignment','primary_category'],dropna=False).size().rename('n').reset_index().to_csv(OUT/'field_category_source_data.csv',index=False)
        table.fillna({'primary_category':'unsupported'}).groupby(['source_cohort','target_basis','ai_alignment','primary_category'],dropna=False).size().rename('n').reset_index().to_csv(OUT/'cohort_category_source_data.csv',index=False)
        manifest['status']='complete'
        manifest['completed_at']=datetime.now(timezone.utc).isoformat()
        manifest['result_counts']={k:dict(Counter(str(x[k]) for x in outputs)) for k in ['target_basis','target_issue','primary_category','ai_alignment']}
        for assignment in manifest['worker_assignments']:
            assignment['status']='complete'
        dump(OUT/'run_manifest.json',manifest)
    if mode=='validate':
        dump(OUT/'run_manifest.json',manifest)
    return outputs,packets,book


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','validate','freeze','finalize'])
    parser.add_argument('--start',type=int)
    parser.add_argument('--end',type=int)
    args=parser.parse_args()
    if args.mode=='prepare':
        assert args.start is None and args.end is None
        prepare()
    else:
        validate(args.mode,args.start,args.end)
