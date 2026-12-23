from detection import Watch, gap
import numpy as np, pandas as pd, json, os
from pathlib import Path
def screen():
 outputs=[]; events=[]
 for src in ('','confirm/'):
    labels=json.load(open(src+'tracks/labels.json'))
    for m in labels:
        uid=m['uid']; split='ordinary' if uid.endswith('_n') else ('test' if src else 'val')
        d=pd.read_csv(src+'tracks/'+uid+'.csv.gz')
        for role in ('ego','other'):
            if m[role]!='straight':continue
            eid=m['ids'][role];w=Watch(eid)
            info=dict(split=split,uid=uid,eid=eid,role=role,town=m['town'])
            if len(d[d.id==eid])!=m['last']:
                outputs.append(dict(**info,reason='missing'));continue
            fired={};last=set(); hit=None;timeline=[]
            for t,frame in d.groupby('f'):
                q,contact,v=w.observe(t,frame[['id','x','y','z','yaw','L','W']].to_numpy())
                if contact:
                    hit=t;break
                active=set(k[0] for k in q)
                fired={k:z for k,z in fired.items() if k in active}
                for i,ttc,g in q:
                    if i in last and i not in fired:fired[i]=t
                    if i in fired:
                        a=dict(**info,t=int(t),threat=i,ttc=ttc,gap=g,speed=v,alarm=int(fired[i]),wait=t-fired[i])
                        events.append(a);timeline.append(a)
                last=active
            outputs.append(dict(**info,reason='included',last=m['last'],first_contact=hit,alarm=min([z['alarm'] for z in timeline],default=None)))
 pd.DataFrame(outputs).to_csv('roles.csv',index=False)
 pd.DataFrame(events).to_csv('warnings.csv',index=False)
if __name__=='__main__':screen()
