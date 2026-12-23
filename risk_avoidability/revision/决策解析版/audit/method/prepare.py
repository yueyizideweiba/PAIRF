"""Rebuild the compact CPU replay inputs from archived derived scores (no trajectory coordinates)."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd, io, sys, json, hashlib, gzip
src=Path(sys.argv[1])
dest=Path(sys.argv[2]).resolve()
dest.mkdir(exist_ok=True,parents=True)
with ZipFile(src) as z, (dest/'source.sha256').open('w') as index:
 def get(f):
    b=z.read(f)
    print(hashlib.sha256(b).hexdigest(),f,file=index)
    return b
 def csv(f,cols):
    return pd.read_csv(io.BytesIO(get(f)),compression='gzip',usecols=cols.split())
 def write(df,name):
    (dest/(name+'.csv.gz')).write_bytes(gzip.compress(df.to_csv(index=False).encode(),compresslevel=6,mtime=0))
 base='field20/study/'
 cols='ds r e f site action hit new w wp h hp g gp road stable peak glr'
 x=csv(base+'actions3.csv.gz',cols)
 extra=pd.concat([csv(f,cols) for f in sorted(z.namelist())if f.startswith(base+'v3/') and f.endswith('.rep.gz')])
 assert len(extra)==20*1759
 def keep(df):
    df=df.copy()
    df['group']=df.ds+'_'+df.r.astype(str)
    df['recording']=df.group
    return df.drop(columns=['ds','r','e','f','group'])
 write(keep(x),'main')
 write(keep(extra),'extra')
 pred=csv(base+'accuracy3.csv.gz','model ds r f id site off0 off1 ade0 ade1 fde1')
 uid=pred.groupby(['model','ds','r','f','id']).ngroup()
 pred['uid']=uid
 write(pred.drop(columns=['ds','r','f','id']),'pred')
 (dest/'wide.csv').write_bytes(get('field25/unique25.csv'))
 records=[]
 for f in sorted(z.namelist()):
    if f.startswith(base+'x17/paired/') and f.endswith('.json'):
       p=json.loads(get(f))
       assert p['best']==min(p['history'],key=lambda x:x['minADE']+.5*x['topADE'])
       records.extend(dict(variant=p['variant'],seed=p['seed'],selected=r==p['best'],**r) for r in p['history'])
 assert len(records)==1440
 write(pd.DataFrame(records),'loss')
