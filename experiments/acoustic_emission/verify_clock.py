"""Verify A0 HDF timestamps against the raw Vallen time field and channel IDs."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).parent
with sqlite3.connect(f'file:{ROOT/"A0.pridb"}?mode=ro',uri=True) as c:
    field=c.execute('select * from ae_fieldinfo where field = ?',('Time',)).fetchall()
    assert len(field)==1 and field[0][1]=='[s]'
    factor=float(field[0][-1])
    raw=c.execute('select Time,Chan,TRAI from ae_data where TRAI>0').fetchall()
with h5py.File(ROOT.parent/'ae_public_evidence_20261022'/'A0.h5','r') as h:
    mapping=h['TRAI_TIME_MAP'][:]
by_tick={}
for tick,chan,trai in raw: by_tick.setdefault(tick,[]).append((chan,trai))
channels=[set() for _ in range(4)]
offsets=set();max_residual=0.;unmatched=[]
for i,row in enumerate(mapping[1]):
    for j,t in enumerate(row):
        tick=int(np.rint(t/factor));hits=by_tick.get(tick,[])
        if len(hits)!=1:
            unmatched.append([i,j,len(hits)]);continue
        chan,trai=hits[0];channels[j].add(chan)
        offsets.add(int(trai-mapping[0,i,j]))
        max_residual=max(max_residual,abs(t-tick*factor))
result={'completed_utc':datetime.now(timezone.utc).isoformat(),
        'field_metadata':field,'raw_hit_rows':len(raw),'mapped_channel_ids':[sorted(s) for s in channels],
        'raw_TRAI_minus_pool_index':sorted(offsets),'unmatched_or_ambiguous':unmatched,
        'maximum_match_residual_seconds':max_residual,'mapped_values_checked':int(mapping[1].size),
        'time_unit_verified':'seconds' if not unmatched and max_residual<1e-9 else None,
        'new_region_values_accessed':False,'waveform_arrays_read':False,'performance_evaluated':False}
with (ROOT/'clock_verification.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
print(json.dumps(result),flush=True)
assert not unmatched and all(len(s)==1 for s in channels) and max_residual<1e-9
