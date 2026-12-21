from pathlib import Path
import json,gzip,csv,numpy as np,sys
root=Path(sys.argv[1])
rows=[]
for p in sorted(root.glob("*/*.json.gz")):
    z=json.load(gzip.open(p))
    l=z['log']; assert len(l)==141
    frame0=l[0]['frame']
    assert all(e['frame']==frame0+i and e['step']==i for i,e in enumerate(l))
    X=np.array([r['x'] for r in l])
    g=X[:,[1,0,2]]-X[:,[0,2,3]]-4.79178
    e=z['collisions']
    ego=any('E' in ev[1:3] for ev in e)
    tail=any(set(ev[1:3])==set('RT') for ev in e)
    decision=[r['info'] for r in l if r['info']]
    for d in decision:
        assert d['F'][d['k']]<=d['F'][d['r']]
    rows.append(dict(id=p.parent.name,mode=z['mode'],v=l[0]['v'][0],front=g[0,0],rear=g[0,1],tail=g[0,2],d1=z['spec'][3]*.05,d2=z['spec'][4]*.05,contact=int(bool(e)),ego=int(ego),RT=int(tail),tcontact=(e[0][0]-frame0)*.05 if e else '',minEF=g[:,0].min(),minER=g[:,1].min(),minRT=g[:,2].min(),end_speed=max(l[-1]['v']),reselected=sum(d['k']!=d['r'] for d in decision),travel=X[-1,0]-X[0,0],commands=''.join(chr(65+int(2*r['cmd'][0]))for r in l[::6]),**{'v'+str(i):v for i,v in enumerate(l[0]['v'])}))
with open(sys.argv[2],'w') as f:
    writer=csv.DictWriter(f,list(rows[0]))
    writer.writeheader();writer.writerows(rows)
import pandas as pd
x=pd.DataFrame(rows)
print(x.groupby('mode')[['contact','ego','RT']].sum())
print(x.groupby('mode')[['minEF','minER','minRT','end_speed','travel','reselected']].mean())
print(x.groupby('mode')['end_speed'].max())
print('initial displacements',x.groupby('id')[['front','rear','tail','v0','v1','v2','v3']].agg(lambda t:t.max()-t.min()).max())
for name in ['ego','noP']:
    a=x[x['mode']==name].set_index('id');b=x[x['mode']=='full'].set_index('id')
    idx=a.index.intersection(b.index)
    if not len(idx):continue
    a,b=a.loc[idx],b.loc[idx]
    print(name,len(idx),'changed commands',sum(a.commands!=b.commands),'removed',int(((a.RT==1)&(b.RT==0)).sum()),'induced',int(((a.RT==0)&(b.RT==1)).sum()))
print(x.groupby(['d1','mode'])['RT'].sum())
