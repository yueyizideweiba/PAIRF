"""Read all CARLA state logs; tables use the first physical event and the full run."""
from check import *
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import argparse
MODES=['brake','one','noP','direct','full']
LABELS='EXYABC'
def read(p):
    with gzip.open(p) as f:return json.load(f)
def row(file):
    d=evaluate(file)
    z=read(file)
    key=file.parent.name
    scene=key.rstrip('0123456789')
    d['family']=scene
    d['law']=z['spec']['law']
    target=z['spec']['poses'][0][1]+46.
    first=d['first'] if d['first'] is not None else 6.75
    logs=z['log']
    x0=logs[0]['pos'][0]
    d['distance']=round(logs[-1]['pos'][0]-x0,3)
    d['passage']=next((s['step']/20 for s in logs if s['pos'][0]>=x0+45. and s['step']/20<=first),None)
    d['done']=int(d['passage'] is not None and not d['contact'])
    d['start']=z['spec']['stimulus']['start']/20
    d['initial_vX']=round(logs[0]['v'][1],4)
    t=next((s for s in logs if s['info']),None)
    d['threat_time']=None if t is None else t['step']/20
    d['Y_response']=next((s['step']/20 for s in logs if s['cause'][2] in ['conflict0','follow0','urgent0'] and s['cmd'][2]<-.5 and s['step']/20<first),None)
    return d
def check_trials(base,out):
    files=sorted(Path(base).glob('*/*.json.gz'))
    df=pd.DataFrame(row(f) for f in files)
    assert len(df)==(32*5 if base=='tests' else 4*5)
    assert not df.duplicated(['scene','mode']).any()
    df.to_csv(out+'.csv',index=False)
    raw={k:{m:read(Path(base,k,m+'.json.gz')) for m in MODES} for k in sorted(set(df.scene))}
    paired=[]
    for k,records in raw.items():
        q=records['full']
        for m,r in records.items():
            assert r['spec']==q['spec']
            a,b=r['log'],q['log']
            assert a[0]['xyz']==b[0]['xyz'] and a[0]['v']==b[0]['v']
            sep=next((i for i,(u,v) in enumerate(zip(a,b)) if abs(u['cmd'][0]-v['cmd'][0])>1e-6 or abs(u['steer'][0]-v['steer'][0])>1e-6),None)
            alter=next((i for i,(u,v) in enumerate(zip(a,b)) if u['xyz'][1:]!=v['xyz'][1:] or u['v'][1:]!=v['v'][1:]),None)
            # Physics solver roundoff after the first impulse can
            # perturb coincident rollouts even with identical commands.
            crash=min([j[0]-v['log'][0]['frame'] for v in [q,r] for j in v['collisions']]+[len(a)])
            assert alter==None or (sep!=None and alter>sep) or alter>=crash
            paired.append(dict(scene=k,mode=m,first_command=None if sep==None else sep/20,first_other=None if alter==None else alter/20,matched=1,roundoff_after_contact=int(alter is not None and alter>=crash and sep is None)))
    pd.DataFrame(paired).to_csv(('same_initial' if base=='demonstrations' else 'paired_commands')+'.csv',index=False)
    summary=[]
    for name,s in list(df.groupby('family'))+[('all',df)]:
        b=s.query("mode=='full'").set_index('scene')
        for mode in MODES:
            a=s[s['mode']==mode].set_index('scene')
            q={'family':name,'mode':mode,'n':len(a)}
            for field in ['contact','ego','neighbor','done','strong_brake','ex','ey']:
                q[field]=int(a[field].sum())
                if field in ['contact','ego','neighbor']:
                    x=q['removed_'+field]=int(((a[field]==1)&(b[field]==0)).sum())
                    y=q['introduced_'+field]=int(((a[field]==0)&(b[field]==1)).sum())
                    q[field+'_p']=round(binomtest(x,x+y).pvalue,5) if x+y else 1.
            q['changed']=sum((r['mode']==mode and r['scene'] in set(a.index) and r['first_command']!=None) for r in paired)
            q['min_gap_med']=round(float(a.ego_gap.median()),3)
            q['off_ego']=int((a.offE_area>1e-6).sum())
            q['off_any']=int((a.offAny_area>1e-6).sum())
            q['lateral']=int((a.lateral.abs()>.6).sum())
            q['distance_med']=round(float(a.distance.median()),3)
            summary.append(q)
    summary=pd.DataFrame(summary)
    summary.to_csv(out+'_table.csv',index=False)
    print(summary[['family','mode','n','contact','ego','neighbor','done','strong_brake','changed','off_ego','off_any','ex','ey']].to_string(index=False))
    return df
def verify_demo():
    answers=[]
    for f in sorted(Path('camera').glob('*/*.json.gz')):
        a,b=read(f),read(Path('demonstrations',f.parent.name,f.name))
        row=dict(scene=f.parent.name,mode=a['mode'])
        for field in ['xyz','steer','cmd','v']:
            l,r=[np.array([s[field] for s in x['log']]) for x in [a,b]]
            row[field]=float(abs(l-r).max())
        for x in (a,b):
            for e in x['collisions']: e[0]-=x['log'][0]['frame']
        row['same']=a['collisions']==b['collisions']
        answers.append(row)
    df=pd.DataFrame(answers)
    assert len(df)==12
    print(df)
    df.to_csv('video_verification.csv',index=False)
if __name__=='__main__':
    check_trials('tests','trial')
    check_trials('demonstrations','demo')
    verify_demo()
