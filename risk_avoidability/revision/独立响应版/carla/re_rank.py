"""Recalculate the choice on identical forecast arrays saved in the secondary CARLA experiment."""
from pathlib import Path
import json,gzip
import numpy as np
from check import save
def compare(q):
    summary=[]
    for path in sorted(Path(q).glob('*/111full.json.gz')):
        a=json.load(gzip.open(path));raw=a['log']
        stop=min([x[0]-raw[0]['frame'] for x in a['collisions']]+[len(raw)-1])
        for z in raw[:stop+1]:
            h=z['info']
            if 'look' not in h:continue
            q=np.array(h['look']);b=np.r_[0.,np.tile(np.arange(1.,4.1,.5),3)]
            tau=np.r_[0.,np.repeat(np.arange(3)*.30,7)]
            t=2.85-tau
            v=z['v'][0]
            d=np.clip(t,0.,v/np.maximum(b,.001))
            loss=.5*b*d**2+v*np.maximum(t-d,0)
            J=np.array(h['risk'])[q]+.008*loss[q]+.0001*b[q]**2
            ok=np.array(h['look_ok']); C,P,G=(np.array(h['look'+i]) for i in ('C','P','D'))
            def selector(p):
                return int(q[np.argmin(np.where(ok,J+p,np.inf))]) if h['look_active'] else h['r']
            full=selector(C+P)
            assert full==h['k']
            direct=selector(G);common=selector(C)
            row=dict(scene=path.parent.name,t=z['step']/20,active=h['look_active'],max_valid_excess=round(max((C+P-G)[ok]),6),nominal=h['r'],full=full,noP=common,direct=direct)
            for label,id in [('direct',direct),('noP',common)]:
                row[label+'_rank_diff']=int(full!=id)
                actual=lambda j:b[j]*(tau[j]==0.)
                row[label+'_cmd_diff']=int(actual(full)!=actual(id))
            summary.append(row)
    return summary
if __name__=='__main__':
    rows=compare('joint')
    save('rerank.csv',rows)
    print('rechecked',len(rows),'active',len([x for x in rows if x['active']]),'distinct valid peaks',len([x for x in rows if x['max_valid_excess']>1e-6]))
    for i in ['direct','noP']:
        for k in ['rank','cmd']:print(i,k,sum(x[i+'_'+k+'_diff'] for x in rows))
