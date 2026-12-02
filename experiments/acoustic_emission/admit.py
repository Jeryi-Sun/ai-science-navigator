"""Identity, clock, and exact-copy admission before any COPV performance scoring."""
from __future__ import annotations
import csv
import json
import sqlite3
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import h5py
import numpy as np

ROOT=Path(__file__).parent
ARCHIVE=ROOT.parent/'ae_public_evidence_20261022'/'COPV_v1.zip'
REGIONS=[f'{a}{b}' for a in 'ABCD' for b in range(10) if f'{a}{b}'!='A0']


def save(name,obj):
    with (ROOT/name).open('x') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def table(name,rows,fields):
    with (ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def main():
    save('ADMISSION_STARTED.json',{'utc':datetime.now(timezone.utc).isoformat(),
         'protocol':(ROOT/'PROTOCOL.md').read_text(),
         'acquisition_detail':(ROOT/'ACQUISITION_ADMISSION.md').read_text(),
         'code':Path(__file__).read_text(),'performance_evaluated':False})
    (ROOT/'data').mkdir(exist_ok=True);(ROOT/'raw_metadata').mkdir(exist_ok=True)
    archive_report={'bytes':ARCHIVE.stat().st_size,
                    'url':'https://data.mendeley.com/public-api/zip/ndwr9vb53p/download/1'}
    summaries=[];events=[];excluded=[];copies=[];fullcopies=[]
    exact_waveforms={};full_events={};next_wave_id=0
    with zipfile.ZipFile(ARCHIVE) as z:
        names=z.namelist()
        for region in REGIONS:
            hname=next(n for n in names if PurePosixPath(n).name==region+'.h5')
            pname=next(n for n in names if PurePosixPath(n).name==region+'.pridb')
            hpath=ROOT/'data'/(region+'.h5');ppath=ROOT/'raw_metadata'/(region+'.pridb')
            for member,path in [(hname,hpath),(pname,ppath)]:
                with path.open('xb') as f: f.write(z.read(member))
            with sqlite3.connect(f'file:{ppath}?mode=ro',uri=True) as c:
                field=c.execute('select * from ae_fieldinfo where field=?',('Time',)).fetchall()
                assert len(field)==1 and field[0][1]=='[s]' and float(field[0][-1])==1e-7
                factor=float(field[0][-1])
                raw=c.execute('select Time,Chan,TRAI from ae_data where TRAI>0').fetchall()
            by_id={}
            for tick,chan,trai in raw:
                assert trai not in by_id
                by_id[trai]=(tick,chan)
            with h5py.File(hpath,'r') as h:
                mapping=h['TRAI_TIME_MAP'][:];pool=h['TRAI_WAVEFORMS']
                assert mapping.ndim==3 and mapping.shape[0]==2 and mapping.shape[2]==4
                assert np.isfinite(mapping).all()
                assert np.equal(mapping[0],np.floor(mapping[0])).all()
                ids=mapping[0].astype(int);times=mapping[1]
                assert ids.min()>=0 and ids.max()<pool.shape[1]
                assert all(len(set(r))==4 for r in ids)
                max_residual=0.
                for i,row in enumerate(ids):
                    for j,index in enumerate(row):
                        tick,chan=by_id[int(index)+1]
                        assert chan==[2,4,5,6][j]
                        residual=abs(times[i,j]-tick*factor)
                        max_residual=max(max_residual,residual)
                        assert residual<1e-9
                # Connected components for shared acquisition records / identical time rows.
                parent=list(range(len(ids)))
                def find(i):
                    while parent[i]!=i:
                        parent[i]=parent[parent[i]];i=parent[i]
                    return i
                def union(a,b):
                    x,y=find(a),find(b)
                    parent[max(x,y)]=min(x,y)
                previous_index={};previous_times={}
                for i,row in enumerate(ids):
                    for k in row:
                        if int(k) in previous_index: union(i,previous_index[int(k)])
                        previous_index[int(k)]=i
                    key=tuple(times[i])
                    if key in previous_times: union(i,previous_times[key])
                    previous_times[key]=i
                groups={}
                for i in range(len(ids)): groups.setdefault(find(i),[]).append(i)
                keep=sorted(min(v) for v in groups.values())
                for members in groups.values():
                    for i in sorted(members)[1:]:
                        excluded.append({'region':region,'row':i,'canonical_row':min(members),
                                         'reason':'shared_index_or_identical_time_component'})
                assert len(keep)>=40
                ordered=sorted(keep,key=lambda i:(float(np.median(times[i])),i))
                reference=set(ordered[:len(ordered)//2])
                region_events=[]
                for i in keep:
                    role='reference' if i in reference else 'query'
                    centered=times[i]-times[i,0];centered-=centered.mean()
                    norm=float(np.linalg.norm(centered));assert norm>0
                    event={'region':region,'row':i,'role':role,'norm_seconds':norm,
                           'span_seconds':float(np.ptp(times[i]))}
                    for j in range(4):
                        event[f'pool_{j}']=int(ids[i,j]);event[f'time_{j}_seconds']=float(times[i,j])
                        event[f'centered_{j}_seconds']=float(centered[j])
                    waveids=[]
                    for j,index in enumerate(ids[i]):
                        wave=np.asarray(pool[:,int(index)]).copy()
                        assert np.isfinite(wave).all()
                        wave[wave==0]=0  # canonical signed zero for exact sample equality
                        value=wave.tobytes();identity=(region,i,j,role)
                        if value in exact_waveforms:
                            wave_id,first=exact_waveforms[value]
                            copies.append({'first':list(first),'copy':list(identity),
                                           'same_role':first[3]==role,'same_event':first[:2]==identity[:2]})
                        else:
                            wave_id=next_wave_id;next_wave_id+=1
                            exact_waveforms[value]=(wave_id,identity)
                        waveids.append(wave_id)
                    key=tuple(waveids)
                    if key in full_events:
                        fullcopies.append({'first':list(full_events[key]),'copy':[region,i,role]})
                    else: full_events[key]=(region,i,role)
                    events.append(event);region_events.append(event)
                summaries.append({'region':region,'hdf_member':hname,'raw_member':pname,
                    'mapping_events':len(ids),'unique_events':len(keep),'raw_hits':len(raw),
                    'references':len(reference),'queries':len(keep)-len(reference),
                    'pool_shape':list(pool.shape),'clock_max_residual_seconds':max_residual,
                    'time_unit':'seconds','channel_ids':[2,4,5,6],
                    'events_over_2ms':sum(e['span_seconds']>.002 for e in region_events)})
            print(f'ADMISSION {region}: {len(keep)} events; clock verified',flush=True)
    report={'utc':datetime.now(timezone.utc).isoformat(),'archive':archive_report,'regions':summaries,
            'single_channel_exact_copies':copies,'four_channel_exact_copies':fullcopies,
            'events':len(events),'excluded_component_rows':len(excluded),
            'performance_evaluated':False,'waveforms_used_only_for_exact_identity':True}
    save('admission.json',report)
    table('identity_exclusions.csv',excluded,['region','row','canonical_row','reason'])
    assert not fullcopies,'Complete event duplication requires review before scoring'
    assert not any(not c['same_event'] for c in copies),'Shared exact waveform requires event identity review'
    table('split.csv',events,list(events[0]))
    save('ADMISSION_COMPLETED.json',{'utc':datetime.now(timezone.utc).isoformat(),'regions':39,
          'events':len(events),'reference_events':sum(e['role']=='reference' for e in events),
          'query_events':sum(e['role']=='query' for e in events),'gate':'passed',
          'unit':'seconds','no_training':True,'old_confirmation_accessed':False})
    print('ADMISSION PASSED',flush=True)


if __name__=='__main__':
    try: main()
    except Exception:
        save('ADMISSION_FAILED.json',{'utc':datetime.now(timezone.utc).isoformat(),'error':traceback.format_exc(),
              'performance_evaluated':False})
        raise
