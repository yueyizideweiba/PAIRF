"""Four-car reactive challenge with open-loop plans reselected at 5 Hz.

Simulator-only data (onset, crossing, driver yield flag and lag) never enter
the controller. Observations are world (x,z,vx,vz,yaw) histories sampled at 25 Hz.
Each row runs separately, including commands delivered after an actuator delay.
"""
from paired_control import J,ROOT,idm,np,pd,out,length,step
from experiments.solver.pairf import margins
from experiments.solver.exposure import rollout,select,query
from experiments.solver.path_contact import inputs
from types import SimpleNamespace as S
import sys,time,hashlib
from pathlib import Path
W,L=1.85,length
policies=['gap','cvhard','cvfield','hard','soft','unpaired','full']
horizon=5.
def conditions(kind,n,seed):
    rng=np.random.default_rng(seed)
    rand=lambda a,b:rng.uniform(a,b,n)
    speed=rand(13,23) if kind=='merge' else rand(8,16)
    # Arrival times would be close under constant speed. No filtering by outcomes.
    t=rand(1.7,3.6)
    m=rand(5,12)
    return pd.DataFrame(dict(case=np.arange(n),speed=speed,fg=rand(32,52) if kind=='merge' else speed*t+rand(6,20),
            bg=rand(10,32),dv=rand(-1,2),db=rand(-1,2),onset=rand(.5,2),dur=rand(.6,2.1),brake=rand(0,4),
            lag=rng.choice([.2,.8],n),merge_x=rand(8,23),merge_v=speed-rand(2,8),start=rand(-.55,.35),
            span=rand(2.1,3.5),cx=speed*t,cz=-m*(t+rand(-1.15,1.15)),cross_v=m,
            willing=rng.integers(0,2,n)))

def lateral(t,p):
    u=np.clip((t-p.start)/p.span,0.,1.)
    return 3.65*(1-u**3*(10-15*u+6*u*u)),-3.65*30*u*u*(1-u)**2/p.span

def contacts(state):
    # Six pairs, using both vehicles' longitudinal and transverse axes.
    i,j=np.triu_indices(4,1)
    x,z,_,_,a=np.moveaxis(state,2,0)
    dx=x[:,i]-x[:,j];dz=z[:,i]-z[:,j]
    f=a[:,i];g=a[:,j]
    c=abs(np.cos(f-g));s=abs(np.sin(f-g))
    ell=(L*(1+c)+W*s)*.5
    wid=(W*(1+c)+L*s)*.5
    def sep(yaw):
        return np.maximum(abs(dx*np.sin(yaw)+dz*np.cos(yaw))-ell,abs(dx*np.cos(yaw)-dz*np.sin(yaw))-wid)
    return np.maximum(sep(f),sep(g))

def state_dict(row,f,uid):
    return S(position=tuple(row[:2]),velocity=tuple(row[2:4]),yaw=row[4],
             dimensions=(W,1.5,L),cls='car',track_id=uid,acceleration=(0.,0.),frame=f,lane_id='1',valid=True)

def predict(net,cal,obs,domain):
    tracks={};cur={};requests=[];es=[];os=[]
    for j,states in enumerate(obs):
        f=20+j
        for i in range(4):
            u=j*4+i
            tracks[u]={f+k-19:state_dict(row,f+k-19,u) for k,row in enumerate(states[:,i])}
        cur[f]={u:tracks[u][f] for u in range(j*4,j*4+4)}
        for i in range(1,4):
            requests.append((f,j*4+i))
            es.append(cur[f][j*4]);os.append(cur[f][j*4+i])
    preds=J.predict(net,domain,tracks,cur,requests,cal)
    return es,os,[preds[x] for x in requests]

def fields(net,cal,obs,accel,queue,kind):
    # Compute once per distinct information set, never share between unequal histories.
    batch=len(obs)
    x=rollout(obs[:,-1,0,2],accel,queue)
    dx=(np.arange(1,76)*.04*obs[:,-1,0,2,None])[:,None]-x
    es,os,q=predict(net,cal,obs,'exiD' if kind=='merge' else 'inD')
    p=np.zeros(9);p[0]=1.
    cv=[(np.broadcast_to(o.position+np.asarray(o.velocity)*(.2*np.arange(1,16)[:,None]),(8,15,2)),
         np.zeros((8,15,3)),p) for o in os]
    results=[]
    for forecasts in (q,cv):
        raw=[]
        for m in range(0,len(es),192):
            sl=slice(m,m+192)
            s,_=inputs(es[sl],os[sl],forecasts[sl])
            u=np.broadcast_to(s[:,:1],(len(s),4,9,75,16)).copy()
            if forecasts is cv:
                u=u[:,:,:1].copy()
                u[...,[2,3,6,15]]=0.
            u[...,0]+=dx[m//3:m//3+len(s)//3].repeat(3,axis=0)[:,:,None,:]
            raw.append(query(u)[...,0])
        results.append(np.concatenate(raw,1).reshape(2,batch,3,4).transpose(0,1,3,2))
    return results

def choose_actions(net,cal,obs,accel,queue,kind,policy):
    st=obs[:,-1]
    velo=st[:,:3,2].copy()
    gaps=np.stack([st[:,1,0]-st[:,0,0]-L,st[:,0,0]-st[:,2,0]-L],1)
    rear=(st[:,2,2]-obs[:,-2,2,2])/.04
    # Include intruders once their lateral projection reaches the current lane.
    dx=st[:,3,0]-st[:,0,0];theta=st[:,3,4]
    on=abs(st[:,3,1])<=.5*(W*(1+abs(np.sin(theta)))+L*abs(np.cos(theta)))
    extent=.5*(L*(1+abs(np.sin(theta)))+W*abs(np.cos(theta)))
    for j in range(2):
        gap=dx*(1-2*j)-extent
        use=on&(gap>=0)&(gap<gaps[:,j])
        gaps[use,j]=gap[use]
        velo[use,j+1]=st[use,3,2]
        if j:rear[use]=(st[use,3,2]-obs[use,-2,3,2])/.04
    front,back=margins(velo,gaps,accel,rear,queue)
    ref=select(front,back,None,None,'gap')
    action=ref.copy()
    # If no alternative is admissible all strategies give the identical gap action.
    active=np.flatnonzero(((np.minimum(front,back)>=1.).sum(1)>1)&(policy!='gap'))
    audit=np.full((len(st),4),np.nan)
    if len(active):
        key=np.column_stack([obs[active].reshape(len(active),-1),queue[active],accel[active]])
        _,idx,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
        sub=active[idx]
        learned,constant=fields(net,cal,obs[sub],accel[sub],queue[sub],kind)
        for name in np.unique(policy[active]):
            mask=policy[active]==name
            ids=active[mask]
            h,e=(constant if name.startswith('cv') else learned)[:,inv[mask]]
            b=select(front[ids],back[ids],h,e,dict(cvhard='hard',cvfield='full').get(name,name))
            action[ids]=b
            hh=1-(1-h).prod(-1);ee=e.max(-1)
            z=np.arange(len(ids))
            audit[ids]=np.c_[hh[z,ref[ids]],hh[z,b],ee[z,ref[ids]],ee[z,b]]
    return action,ref,audit

def simulate(net,cal,kind,base,delay,modes=policies):
    d=pd.concat([base.assign(policy=m) for m in modes],ignore_index=True)
    p=S(**{k:q.to_numpy() for k,q in d.items()})
    n=len(d);cross=kind=='cross'
    def initial(t):
        s=np.zeros((n,4,5))
        s[:,:,4]=np.pi/2
        s[:,1,0]=p.fg+L;s[:,2,0]=-p.bg-L
        s[:,:3,2]=np.stack([p.speed,p.speed-p.dv,p.speed+p.db],1)
        if cross:
            s[:,3,0]=p.cx;s[:,3,1]=p.cz;s[:,3,3]=p.cross_v;s[:,3,4]=0.
        else:
            s[:,3,0]=p.merge_x;s[:,3,2]=p.merge_v
            s[:,3,1],s[:,3,3]=lateral(t,p)
            s[:,3,4]=np.arctan2(s[:,3,2],s[:,3,3])
        s[:,:,:2]+=s[:,:,2:4]*t if cross else np.stack([s[:,:,2]*t,np.zeros((n,4))],2)
        return s
    past=[initial(-j*.04) for j in range(19,-1,-1)]
    st=past[-1].copy()
    assert np.all(contacts(st)>0)
    idx=np.arange(n)
    total=round(horizon/step);wait=round(delay/step);lag=np.rint(p.lag/step).astype(int)
    queue=np.zeros((total+wait+10,n));react=np.zeros((total,n,2));cmd=np.zeros(n);a=np.zeros(n)
    stop=np.full(n,total);which=np.zeros((n,6),bool)
    active=np.ones(n,bool);ever=np.zeros(n,bool);effort=np.zeros(n);changed=np.zeros(n,int)
    calls=changed.copy();first=np.full(n,np.nan);records=[]
    for j in range(total):
        use=np.flatnonzero(active)
        if not len(use):break
        t=j*step
        x,y,v,w,yaw=np.moveaxis(st,-1,0)
        if j%10==0:
            act,ref,audit=choose_actions(net,cal,np.stack(past[-20:],1)[use],a[use],queue[j:j+wait,use].T,kind,p.policy[use])
            cmd[use]=-2.*act
            queue[j+wait:j+wait+10]=cmd
            changed[use]+=act!=ref;calls[use]+=1
            records.append(np.c_[use,np.full(len(use),t),st[use].reshape(len(use),-1),a[use],act,ref,audit])
        # Reactive follower. Include a merging vehicle as soon as it enters the lane.
        vv=v[:,0].copy();delta=x[:,0]-x[:,2]
        if not cross:
            near=(y[:,3]<W)&(x[:,3]>x[:,2])&(x[:,3]<x[:,0])
            vv[near]=v[near,3];delta[near]=x[near,3]-x[near,2]
        react[j,:,0]=idm(v[:,2],vv,np.maximum(delta,1.),p.speed+p.db)
        if cross:
            # A cooperative crossing driver may yield if the ego is projected to arrive first.
            de=p.cx-x[:,0];dc=-y[:,3]
            need=(de>-4)&(dc>3.4)&(de/np.maximum(.25,v[:,0])<dc/np.maximum(.25,w[:,3])+.25)&(p.willing>0)
            react[j,:,1]=np.where(need,-np.minimum(6.,w[:,3]**2/np.maximum(2*(dc-3.4),.1)),
                                   np.clip(p.cross_v-w[:,3],0.,2.))
        else:
            lead=np.where((x[:,0]>x[:,3])&(y[:,3]<2.65),0,1)
            follow=idm(v[:,3],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,3]),p.merge_v)
            react[j,:,1]=np.where(y[:,3]<2.65,follow,0.)
        acc=np.where((j>=lag)[:,None],react[np.maximum(0,j-lag),idx],0.)
        a+=np.clip(queue[j]-a,-20*step,20*step)
        brake=-p.brake*((t>=p.onset)&(t<p.onset+p.dur))
        ac=np.c_[a,brake,acc[:,0],np.zeros(n) if cross else acc[:,1]]
        vn=np.maximum(0.,v+step*ac)
        x[active]+=step*.5*(v[active]+vn[active]);v[active]=vn[active]
        if cross:
            wn=np.maximum(0.,w[:,3]+step*acc[:,1])
            y[active,3]+=step*.5*(w[active,3]+wn[active]);w[active,3]=wn[active]
        else:
            yy,ww=lateral(t+step,p)
            y[active,3]=yy[active];w[active,3]=ww[active]
            yaw[active,3]=np.arctan2(v[active,3],w[active,3])
        effort+=step*active*a*a
        ever|=active&(a<0)
        first[active&(a<0)&np.isnan(first)]=t+step
        event=(contacts(st)<=0)&active[:,None]
        stop[event.any(1)]=j+1;which|=event;active&=~event.any(1)
        if j%2:past.append(st.copy())
    trace=np.vstack(records+[np.c_[idx,stop*step,st.reshape(n,-1),a,np.full((n,6),np.nan)]])
    df=pd.DataFrame(trace,columns=['run','t']+[f'{s}{i}' for i in range(4) for s in ['x','z','vx','vz','yaw']]+
                    ['a','act','ref','h_ref','h','e_ref','e'])
    df['case']=p.case[df.run.astype(int)];df['policy']=p.policy[df.run.astype(int)]
    d['delay']=delay;d['kind']=kind
    d['ego']=which[:,:3].any(1);d['background']=which[:,3:].any(1);d['contact']=which.any(1)
    d[['front','rear','other']]=which[:,:3]
    d['stop']=stop*step;d['distance']=st[:,0,0];d['effort']=effort;d['braked']=ever
    d['first']=first;d['changed']=changed;d['calls']=calls
    return d,df

def main(split):
    n,seed,delay={'pilot':(24,391,.7),'test':(192,93401,.7),'lag':(96,33257,1.1)}[split]
    net=J.PredictorQTP(str(ROOT/'full_37.pt'));net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for i,kind in enumerate(['merge','cross']):
        t=time.time();rows=[];traces=[]
        p=conditions(kind,n,seed+i)
        for k in range(0,n,48):
            a,b=simulate(net,cal,kind,p.iloc[k:k+48],delay)
            rows.append(a);traces.append(b)
            print(split,kind,k,len(a),round(time.time()-t,1),flush=True)
        d=pd.concat(rows)
        print(d.groupby('policy')[['ego','front','rear','other','background','contact','braked','changed']].sum().to_string(),flush=True)
        d.to_csv(out/f'interaction_{split}_{kind}.csv.gz',index=False)
        pd.concat(traces).drop(columns=['run']).to_csv(out/f'interaction_{split}_{kind}_trace.csv.gz',index=False)
if __name__=='__main__':
    for split in sys.argv[1:] or ['pilot','test','lag']:main(split)
