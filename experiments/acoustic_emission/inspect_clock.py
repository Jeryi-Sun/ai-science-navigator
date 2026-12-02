"""Inspect publisher A0 acquisition schema, without new-region signal access."""
from __future__ import annotations
import json
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).parent
ARCHIVE=ROOT.parent/'ae_public_evidence_20261022'/'COPV_v1.zip'
with zipfile.ZipFile(ARCHIVE) as z:
    name=next(n for n in z.namelist() if PurePosixPath(n).name=='A0.pridb')
    dest=ROOT/'A0.pridb'
    with dest.open('xb') as f: f.write(z.read(name))
with sqlite3.connect(f'file:{dest}?mode=ro',uri=True) as c:
    rows=c.execute("select name,sql from sqlite_master where type='table'").fetchall()
result={'utc':datetime.now(timezone.utc).isoformat(),'archive':str(ARCHIVE),'member':name,
        'tables':rows,'new_region_values_accessed':False,'performance_evaluated':False}
with (ROOT/'clock_schema.json').open('x') as f: json.dump(result,f,indent=2)
print(json.dumps(result,indent=2),flush=True)
