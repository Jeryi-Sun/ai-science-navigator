"""Compute RQ1/RQ2 descriptive counts from explicitly supplied frozen records."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from release_common import safe_main

def rows(path):
    data=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    result={}
    for row in data:
        key=row.get('item_id')
        if not key or key in result:raise ValueError('Missing or duplicate item_id in supplied data')
        result[key]=row
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['agent3','solved','general']:p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    readiness,ai,general=rows(a.agent3),rows(a.solved),rows(a.general)
    if not readiness or set(readiness)!=set(ai) or set(ai)!=set(general):raise ValueError('All three files must contain exactly the same nonempty item-ID set')
    matrix=Counter();classes=Counter();ai_only=joint=0
    for key,r in readiness.items():
        cls=r['overall_class'];al=ai[key]['solved_level'];gl=general[key]['general_solution_level']
        if cls not in 'ABCD' or al not in range(1,6) or gl not in range(1,6):raise ValueError('Invalid readiness or progress category')
        classes[cls]+=1;matrix[f'{al},{gl}']+=1
        ready=cls in {'A','B'} and al<=3
        ai_only+=ready;joint+=ready and gl<=3
    result={'n':len(readiness),'readiness':dict(classes),'ai_by_general':dict(matrix),'ai_only_candidates':ai_only,'joint_candidates':joint,
            'interpretation':'Descriptive counts for this supplied cohort; no cross-model global ranking or new scientific validation.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':safe_main(main)
