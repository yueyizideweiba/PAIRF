"""Check closed-loop controller replay from the stored Town05 logs. No simulator required."""
from pathlib import Path
import sys,os,gzip,json,math,csv,itertools,argparse,collections
from multiprocessing import get_context
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
def configure(source):
    global planner,reserve,traffic,axis,coord,roads,carla_path
    carla_path=source/'carla'
    sys.path.insert(0,str(carla_path))
    import planner,reserve,traffic
    from layout import axis,coord
    roads=dict(np.load(carla_path/'Town05.npz'))
def audit(file):
    p=Path(file)
    d=json.load(gzip.open(carla_path/p));spec=d['spec']; mode=d['mode']; seq=d['log']
    refs=[roads[w] for w,_,_ in spec['poses']]
    ext='aux' in seq[0]
    controller=(reserve if ext else planner).Selector(refs,mode,spec['targets'],spec['cruise'][0])
    history=[];errors=collections.Counter(); counts=collections.Counter()
    def check(name,match):
        counts[name]+=1
        if not match:errors[name]+=1
    def checknum(name,x,y):
        check(name,np.shape(x)==np.shape(y) and np.allclose(x,y,rtol=1e-8,atol=1e-8))
    actions=[];active=[]
    for step,s in enumerate(seq):
        check('clock',step==s['step']==s['frame']-seq[0]['frame'])
        raw=np.asarray(s['xyz']);xy=raw[:,[0,1,3]];xy[:,2]*=np.pi/180
        pos=np.asarray(s['pos']);v=np.asarray(s['v'])
        checknum('speed',np.sqrt((raw[:,4:6]**2).sum(1)),v)
        checknum('geometry',[coord(r,*x[:2]) for r,x in zip(refs,xy)],np.column_stack((pos,s['err'])))
        history.append((pos,v,xy,None))
        if step%5==0:
            info=s['info']
            # Only observations t >= 0 were retained. Before 0.50 s restore
            # lookback speeds from the logged acceleration when available.
            if step<10:
                prev=v-.5*np.asarray(info.get('observed_a',0.))
                h=[(pos,prev,xy,None)]*(10-step)+history
            else:h=history
            r=controller.decide(h)
            check('activation',bool(r)==bool(info))
            if info and r:
                active.append(step)
                for k in info:
                    checknum('init_scores' if step<10 else 'scores',r[k],info[k])
                if abs(info['actions'][info['k']][1]-info['brake'])>1e-8:
                    counts['after_choice']+=1
                if info['k']!=info['nominal']:counts['vs_nominal']+=1
                if info['brake']>=5.5:counts['saturation']+=1
            if ext:
                aux=getattr(controller,'aux',{})
                check('aux_keys',aux.keys()==s['aux'].keys())
                for k in s['aux']:checknum('aux',aux.get(k,np.nan),s['aux'][k])
        cmd,lat,cause=controller.command(history[-1])
        checknum('controls',[cmd,lat],[s['cmd'][0],s['lat']])
        check('cause',cause==s['cause'][0])
        actions.append([cmd,lat,s['steer'][0]])
        x,y,yaw=xy[0]; dist=max(3.7,v[0]*.41)
        tx,ty,q=axis(refs[0],pos[0]+dist)
        dx,dy=tx-x-math.sin(q)*lat,ty-y+math.cos(q)*lat
        k=2*(dy*math.cos(yaw)-dx*math.sin(yaw))/max(.5,dx*dx+dy*dy)
        steer=np.clip(math.atan2(2.85*k,1.)/(1.15-.023*min(v[0],14)),-.65,.65)
        checknum('steer',steer,s['steer'][0])
        for i in range(1,len(refs)):
            delay=spec['delay'][i]
            if step<delay:continue
            if i in spec['park']:request,reason=-5.,'park'
            else:
                request,reason=traffic.driving(i,refs,history[-1-delay],history[-1],spec['cruise'][i],spec.get('law','acc'),None)
            stim=spec['stimulus']
            if i==stim['at']:
                typ=stim.get('type','emergency')
                if step<stim['start'] and typ=='start':
                    request,reason=-5.,'wait'
                if stim['start']<=step<stim['start']+stim['length']:
                    if typ in ('start','burst'):
                        if reason=='free' and (typ=='burst' or request>-.15):request,reason=5.,typ
                    else:request,reason=-6.,'emergency'
            check('neighbors',reason==s['cause'][i] and abs(request-s['cmd'][i])<1e-8)
    return dict(folder=p.parts[0],scene=p.parts[1],mode=mode,extended=int(ext),steps=counts['clock'],active=len(active),
                active_warm=sum(1 for t in active if t<10),mismatch=sum(errors.values()),errors=str(dict(errors)),
                scalar_arrays=counts['scores'],neighbor_calls=counts['neighbors'],extra_overrides=counts['after_choice'],
                saturated_steps=counts['saturation'],vs_nominal=counts['vs_nominal'])
def save(dest,rows):
    with dest.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def sequence(carla_path,root):
    entries={}
    for p in sorted((carla_path/root).glob('*/*.json.gz')):
        data=json.load(gzip.open(p));entries.setdefault(p.parent.name,{})[data['mode']]=data
    out=[]
    for name,by in entries.items():
        for a,b in itertools.combinations(sorted(by),2):
            left,right=by[a],by[b]
            assert left['spec']==right['spec']
            def fields(d):
                return np.array([[s['cmd'][0],s['lat'],s['steer'][0]] for s in d['log']]),np.array([s['xyz'] for s in d['log']])[:,:,:2],np.array([[s['v'][0]] for s in d['log']])
            u,x,v=fields(left);w,y,z=fields(right)
            e=np.linalg.norm(x-y,axis=2)
            def onset(delta):
                ids=np.where(np.abs(delta)>1e-7)[0]
                return round(ids[0]*.05,3) if len(ids) else ''
            def event(d):
                if not d['collisions']:return ''
                t,i,j,*_=d['collisions'][0]
                return ''.join(sorted((i,j)))+'@%.2f'%((t-d['log'][0]['frame'])*.05)
            out.append(dict(subset=root,scene=name,first=a,second=b,cmd_diff_s=onset(u-w),steer_diff_s=onset(u[:,2]-w[:,2]),ego_motion_diff_s=onset(e[:,0]),other_motion_diff_s=onset(e[:,1:]),max_ego_distance_m=round(e[:,0].max(),5),max_speed_diff_mps=round(abs(v-z).max(),5),collision_first=event(left),collision_second=event(right)))
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    carla=args.source/'carla'
    groups=('demonstrations','camera','tests','before','ordinary','after','cautious','explor')
    choices=[p.relative_to(carla) for group in groups for p in sorted((carla/group).glob('*/*.json.gz'))]
    pairs=[row for group in groups for row in sequence(carla,group)]
    save(args.out/'control_pairs.csv',pairs)
    with get_context('fork').Pool(args.jobs,initializer=configure,initargs=(args.source,)) as workers:
        rows=[]
        for k,r in enumerate(workers.imap(audit,choices)):
            rows.append(r)
            if r['mismatch'] or k%20==0:print(k,r,flush=True)
    save(args.out/'commands.csv',rows)
    print(len(rows),{k:sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k],int)})
    assert not any(r['mismatch'] for r in rows)
if __name__=='__main__':main()
