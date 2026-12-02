"""Execute the real workflow with a deliberately small, explicit item budget."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from release_common import ROOT, configuration, preflight, safe_main, sanitize_diagnostic

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-file',default='.env');p.add_argument('--output-dir',type=Path,required=True)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--topic',help='OpenAlex topic ID: perform fresh discovery first')
    inputs.add_argument('--input-clusters',type=Path,help='Already screened real questions; discovery is not rerun')
    p.add_argument('--max-items',type=int,default=1)
    p.add_argument('--stage-timeout',type=int,default=1800)
    p.add_argument('--resume',action='store_true',help='Continue an interrupted example using its original inputs and successful stages')
    a=p.parse_args()
    if not 1 <= a.max_items <= 10:raise ValueError('--max-items must be between 1 and 10 for this example runner')
    if a.input_clusters and not a.input_clusters.is_file():raise FileNotFoundError('Input clusters file does not exist')
    settings=configuration(a.env_file);envfile=str(Path(a.env_file).resolve())
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=a.resume)
    os.environ['AIPROBLEM_HEARTBEAT_DIR']=str(out/'heartbeats')
    os.environ['AIPROBLEM_AGENT1_OUTPUT_ROOT']=str(out/'discovery_artifacts')
    os.environ['AIPROBLEM_AGENT2_FULLTEXT_CACHE_DIR']=str(out/'fulltext_cache')
    manifest={'status':'running','sample_only':True,'stages':{},'max_items':a.max_items,'discovery':'fresh' if a.topic else 'frozen_input'}
    if a.resume:
        prior=json.loads((out/'run.json').read_text())
        if prior['max_items']!=a.max_items or prior['discovery']!=manifest['discovery']:
            raise ValueError('Resume must keep the original item limit and input mode')
        manifest=prior;manifest['status']='running'
        if a.input_clusters:
            original=json.loads((out/'input.filtered.json').read_text())
            supplied=json.loads(a.input_clusters.read_text())
            supplied=supplied.get('clusters',[]) if isinstance(supplied,dict) else supplied
            def identities(rows):
                return [(r.get('canonical',r).get('domain'),r.get('canonical',r).get('canonical_problem')) for r in rows]
            if identities(original)!=identities(supplied[:a.max_items]):
                raise ValueError('Resume input questions differ from the original run')
        elif prior.get('topic',a.topic)!=a.topic:
            raise ValueError('Resume topic differs from the original run')
    if a.topic:manifest['topic']=a.topic
    def save(): (out/'run.json').write_text(json.dumps(manifest,indent=2))
    def step(name,args):
        if a.resume and manifest['stages'].get(name,{}).get('exit_code')==0:
            if name!='ai_solution_review' or (out/'solved/solved_assessments.jsonl').is_file():
                print(f'Reusing completed {name}',flush=True);return
        print(f'Running {name}',flush=True)
        call=subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=os.environ.copy(),capture_output=True,text=True,timeout=a.stage_timeout)
        # Raw provider responses and child tracebacks are never persisted.
        secrets=[v for k,v in os.environ.items() if any(t in k.upper() for t in ['KEY','TOKEN','SECRET','PASSWORD'])]
        diagnostic='\n'.join(sanitize_diagnostic(line,secrets=secrets,max_chars=1500) for line in call.stderr.splitlines())
        (out/f'{name}.diagnostic.txt').write_text(diagnostic)
        manifest['stages'][name]={'exit_code':call.returncode};save()
        if call.returncode:
            raise RuntimeError(f'{name} failed (exit {call.returncode}); inspect {name}.diagnostic.txt: '+sanitize_diagnostic((call.stderr or call.stdout)[-1500:],secrets=secrets,max_chars=600))
    def agent(name,*args):return ['-m','aiproblem_founder',name,*args,'--env-file',envfile]
    try:
        checked=preflight(settings)
        if a.resume and manifest.get('preflight',{}).get('models')!=checked['models']:
            raise ValueError('Resume model differs from the recorded model')
        manifest['preflight']=checked;save()
        filtered=out/'input.filtered.json'
        if a.resume and filtered.is_file():
            pass
        elif a.topic:
            discovery=out/'discovery.json'
            step('discovery',agent('agent1','run','--topic',a.topic,'--provider','openalex','--limit-per-category','1',
                '--yearly-limit-per-year','1','--max-sources','4','--no-demo-fallback','--no-signal-keyword-filter',
                '--no-llm-merge-clusters','--output',discovery,'--format','json'))
            record=json.loads(discovery.read_text());ranked=Path(record['ranked_clusters_path'])
            if not ranked.is_absolute():ranked=ROOT/ranked
            step('eligibility',['scripts/filter_ranked_clusters.py',ranked,'--output',filtered,'--top-n',a.max_items])
        else:
            items=json.loads(a.input_clusters.read_text());items=items.get('clusters',[]) if isinstance(items,dict) else items
            filtered.write_text(json.dumps(items[:a.max_items],ensure_ascii=False,indent=2))
        items=json.loads(filtered.read_text());items=items.get('clusters',[]) if isinstance(items,dict) else items
        if not items:raise ValueError('No questions passed eligibility; choose another topic. Thresholds were not relaxed.')
        from aiproblem_founder.general_solution_agent.inputs import stable_item_id
        for item in items:
            canonical=item.get('canonical',item)
            if not item.get('item_id'):
                item['item_id']=stable_item_id(canonical['domain'],canonical['canonical_problem'])
        filtered.write_text(json.dumps(items,ensure_ascii=False,indent=2))
        step('evidence',agent('agent2','--input-clusters',filtered,'--output-dir',out/'evidence','--cluster-limit',a.max_items,
            '--max-rounds','2','--top-n-papers','2','--target-per-criterion','1','--parallel-clusters','1'))
        dossiers=out/'evidence/dossiers.jsonl'
        rows=[json.loads(x) for x in dossiers.read_text().splitlines() if x.strip()]
        progress=json.loads((out/'evidence/progress.json').read_text())
        valid_count=progress.get('extraction_ok',0)+progress.get('extraction_partial',0)
        if len(rows)!=len(items) or valid_count!=len(items) or progress.get('extraction_failed',0):
            raise ValueError('Evidence is incomplete; inspect the evidence run before continuing')
        for row in rows:
            if not row.get('item_id'):
                row['item_id']=stable_item_id(row['domain'],row['problem_name'])
        dossiers.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        manifest['evidence_counts']={key:progress.get(key,0) for key in ['extraction_ok','extraction_partial','extraction_failed']};save()
        step('readiness',agent('agent3','--input-jsonl',dossiers,'--output-jsonl',out/'ranked.jsonl','--output-csv',out/'ranked.csv','--cards-dir',out/'cards'))
        step('ai_solution_review',agent('solved','run','--input-clusters',filtered,'--output-dir',out/'solved',
            '--cluster-limit',a.max_items,'--top-k','2','--candidate-pool','5','--no-web-search'))
        solved_rows=[json.loads(x) for x in (out/'solved/solved_assessments.jsonl').read_text().splitlines() if x.strip()]
        if len(solved_rows)!=len(items):raise ValueError('AI solution review did not produce one assessment per input')
        planning=out/'planning';planning_flags=[]
        if a.resume and (planning/'run_manifest.json').is_file():
            previous_plan=json.loads((planning/'run_manifest.json').read_text())
            if previous_plan['status']=='input_invalid':
                # Preserve the failed preflight before starting with corrected upstream artifacts.
                planning.rename(out/f'planning.input-invalid-{time.time_ns()}')
            elif previous_plan['status']!='complete':planning_flags=['--resume']
        step('research_planning',agent('gap','--agent3',out/'ranked.jsonl','--solved',out/'solved/solved_assessments.jsonl',
            '--run-id','example','--run-dir',planning,'--concurrency','1',*planning_flags))
        routes=[json.loads(x) for x in (planning/'research_routes.jsonl').read_text().splitlines() if x.strip()]
        if len(routes)!=len(items):raise ValueError('Planning did not produce one route per input')
        general_flags=['--resume'] if a.resume and (out/'general/example/run_manifest.json').is_file() else []
        step('general_progress',agent('general-solution','run','--input',filtered,'--run-id','example',
            '--output-root',out/'general','--expected-count',len(items),'--concurrency','1',*general_flags))
        general_rows=[json.loads(x) for x in (out/'general/example/general_solution_assessments.jsonl').read_text().splitlines() if x.strip()]
        if len(general_rows)!=len(items):raise ValueError('General review did not produce one assessment per input')
        manifest['status']='completed';save();print(f'Completed: {out}')
    except BaseException:
        manifest['status']='failed';save();raise

if __name__=='__main__':safe_main(main)
