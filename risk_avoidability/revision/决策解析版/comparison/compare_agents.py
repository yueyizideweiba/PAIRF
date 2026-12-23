"""Recompute all matched-agent comparisons from the original CARLA logs."""
import os,sys,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from analysis import row,read

native=['basic','behavior','basiceq','behavioreq']
order=native+['brake','one','noP','direct','full']
ref=Path(os.getenv('REFERENCE','../carla'))
runs=Path(os.getenv('RESULTS','.'))
out=Path(os.getenv('REPORT','.'))
out.mkdir(exist_ok=True,parents=True)

def control(z):
    a=z.get('external')
    if a:return [a['throttle'],a['brake'],a['steer']]
    b=z['cmd'][0]
    return [max(0.,.18*b),min(1.,max(0.,-.19*b)),z['steer'][0]]
def controls(a):return np.array([control(z) for z in a['log']],dtype='float32')
def events(a):return [(x[0]-a['log'][0]['frame'],*x[1:3]) for x in a['collisions']]
def compare(a,b):
    assert a['spec']==b['spec']
    assert len(a['log'])==len(b['log'])==136
    assert list(a['actors'].values())==list(b['actors'].values())==list('EXYABC')
    assert a['boxes']==b['boxes']
    for h in [a,b]:
        assert [z['frame']-h['log'][0]['frame'] for z in h['log']]==list(range(136))
    assert a['log'][0]['xyz']==b['log'][0]['xyz'] and a['log'][0]['v']==b['log'][0]['v']
    def diff(field):
        return np.abs(np.array([z[field] for z in a['log']])-np.array([z[field] for z in b['log']]))
    con=abs(controls(a)-controls(b))
    xyz=diff('xyz');v=diff('v')
    first=next((i for i,d in enumerate(con) if np.any(d)),None)
    neigh=next((i for i,d in enumerate(xyz[:,1:]) if np.any(d)),None)
    crash=min([e[0] for r in [a,b] for e in events(r)]+[136])
    assert neigh is None or neigh>=crash or (first is not None and neigh>first)
    return dict(start_equal=1,first_control=None if first is None else first/20,
                first_other=None if neigh is None else neigh/20,
                xyz_max=float(xyz.max()),speed_max=float(v.max()),
                ctrl_max=float(con.max()),ctrl_pre_max=float(con[:crash].max()),
                xyz_pre_max=float(xyz[:crash].max()),events_equal=int(events(a)==events(b)))
def events_set(s): return set(filter(None,s.split('|')))
def paired_ci(b,a):
    # Conditional on the four families and their allocation of eight cases each.
    rng=np.random.default_rng(76153)
    d=np.asarray(b-a).reshape(4,8)
    draws=np.zeros(20000)
    for x in d:draws+=rng.choice(x,(len(draws),8)).sum(1)
    return np.percentile(draws/32*100,[2.5,97.5]).round(3)
def compute(case,old):
    measurements=[];pairs=[];repeat=[]
    cases=json.loads(Path('show.json' if case=='demo' else 'frozen.json').read_text())
    for scene,spec in cases.items():
        if '--wait' in sys.argv:
            import time
            for retry in range(600):
                if (runs/case/scene/'full.json.gz').is_file():
                    time.sleep(.1)
                    break
                time.sleep(1.)
            print('Read',scene,flush=True)
        oldpath=ref/old/scene
        newpath=runs/case/scene
        baseline=read(oldpath/'full.json.gz')
        b=read(newpath/'full.json.gz')
        assert b['spec']==spec
        repeat.append(dict(scene=scene,**compare(b,baseline)))
        for mode in order:
            path=(newpath if mode in native+['full'] else oldpath)/(mode+'.json.gz')
            a=read(path);d=row(path)
            assert a['mode']==mode and d['scene']==scene
            if mode in native:
                w=np.array(a['waypoints'])
                assert (np.diff(w[:,0])==2.).all() or np.allclose(np.diff(w[:,0]),2.)
                assert w[-1,0]>max(z['pos'][0] for z in a['log'])
                d.update(n_waypoints=len(w),posted=a['log'][0]['external']['posted_kmh'],
                         maxbrake=a['log'][0]['external']['max_brake'])
            d.update(cruise=spec['cruise'][0],v_initial=a['log'][0]['v'][0],
                     event=(a['spec']['stimulus']['start']*.05),
                     brake_s=next((i*.05 for i,v in enumerate(controls(a)[:,1]) if v>0.001),None),
                     max_pedal=float(controls(a)[:,1].max()),
                     offroad=int(d['offE_area']>1e-6),bbox_touch=int(d['min_gap']<=0))
            d['other_ego']=int(any(len(k)==2 and 'E' in k and k!='EX' for k in events_set(d['pairs'])))
            measurements.append(d)
            pairs.append(dict(scene=scene,mode=mode,**compare(a,b)))
    df=pd.DataFrame(measurements);pairs=pd.DataFrame(pairs)
    summary=[];transitions=[]
    for family,s in list(df.groupby('family'))+[('all',df)]:
        b=s[s['mode']=='full'].set_index('scene').sort_index()
        for mode in order:
            a=s[s['mode']==mode].set_index('scene').sort_index()
            assert list(a.index)==list(b.index)
            q=dict(family=family,mode=mode,n=len(a),median_distance=round(float(a.distance.median()),3),median_min_gap=round(float(a.ego_gap.median()),3))
            for field in ['contact','ego','neighbor','ex','ey','other_ego','done','strong_brake','offroad','bbox_touch']:
                q[field]=int(a[field].sum())
                x=q[field+'_removed']=int(((a[field]==1)&(b[field]==0)).sum())
                y=q[field+'_added']=int(((a[field]==0)&(b[field]==1)).sum())
                q[field+'_p']=float(binomtest(x,x+y).pvalue) if x+y else 1.
                if len(a)==32:
                    q[field+'_delta_lo'],q[field+'_delta_hi']=paired_ci(b[field],a[field])
            summary.append(q)
            if family=='all':
                for k in a.index:
                    ea,eb=events_set(a.loc[k,'pairs']),events_set(b.loc[k,'pairs'])
                    transitions.append(dict(scene=k,mode=mode,before=a.loc[k,'initial'],after=b.loc[k,'initial'],
                                            before_t=a.loc[k,'first'],after_t=b.loc[k,'first'],
                                            lost_pairs='|'.join(sorted(ea-eb)),new_pairs='|'.join(sorted(eb-ea)),
                                            switched=int(bool(ea) and bool(eb) and ea.isdisjoint(eb))))
    summary=pd.DataFrame(summary)
    for name,d in [('records',df),('summary',summary),('paired',pairs),('transitions',pd.DataFrame(transitions)),('repeat',pd.DataFrame(repeat))]:
        d.to_csv(out/(case+'_'+name+'.csv'),index=False)
    print(case,summary[summary.family=='all'][['mode','n','contact','ego','neighbor','ex','ey','other_ego','done','strong_brake','offroad','bbox_touch','median_distance','contact_removed','contact_added','contact_p']].to_string(index=False))
def films():
    verified=[]
    for m in ['full','one','basiceq','behavioreq']:
        f=runs/'camera'/'middle'
        a=read(f/(m+'.json.gz'))
        refpath=ref/'demonstrations' if m in ['one','full'] else runs/'demo'
        b=read(refpath/'middle'/(m+'.json.gz'))
        assert np.array(a['front']['world_to_camera']).shape==(136,4,4)
        for view in ['bev','front']:
            vid=f/(m+'_'+view+'.mp4')
            attrs=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(vid)]))['streams'][0]
            assert attrs['nb_read_frames']=='136' and attrs['r_frame_rate']=='20/1'
            verified.append(dict(mode=m,view=view,**attrs,**compare(a,b)))
    pd.DataFrame(verified).to_csv(out/'camera_check.csv',index=False)
if __name__=='__main__':
    compute('demo','demonstrations')
    if 'demo' not in sys.argv:
        compute('test','tests')
        films()
