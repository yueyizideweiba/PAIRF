"""Independent three-car tests. No planner sees the future pulse, rear lag, or other driver settings."""
from feedback import grid,validation_conditions,actions,pd,np,product,out,ROOT,J,length,step
from experiments.solver.pairf import margins,filter_brake

def idm(v,lead,gap,want):
    # Vectorized HighwayEnv 1.12.2 on a straight road. Pass center spacing.
    d=10.+1.5*v+v*(v-lead)/(2*np.sqrt(15.))
    return np.clip(3*(1-(v/want)**4-(d/gap)**2),-6,3)

def simulate(net,cal,poses,delay,lag,policies,*,onset=.4,duration=2.,span=5.,history=False):
    k=len(poses);count=k*len(policies)
    speed,gf,gb,df,db,brake=np.tile(poses,(len(policies),1)).T
    kind=np.repeat(policies,k)
    x=np.stack([np.zeros(count),gf+length,-gb-length],-1)
    v=np.stack([speed,speed-df,speed+db],-1)
    past=[np.hstack([x-v*j*.04,v]) for j in range(19,-1,-1)]
    total=int(round(span/step))
    wait=int(round(delay/step));rear_wait=int(round(lag/step))
    queue=np.zeros((total+wait+10,count))
    reaction=np.zeros((total,count))
    accel=np.zeros(count);front=np.zeros(count,bool);back=front.copy()
    stop=np.full(count,np.nan);ever=front.copy()
    records=[];first=stop.copy()
    commands=np.zeros(count);changes=np.zeros(count);proposal=np.zeros(count)
    mf=gf.copy();mb=gb.copy();effort=np.zeros(count)
    onset=np.broadcast_to(onset,(k,));duration=np.broadcast_to(duration,(k,))
    start=np.tile(np.rint(onset/step),len(policies))
    end=start+np.tile(np.rint(duration/step),len(policies))
    for i in range(total):
        active=~(front|back)
        if i%10==0:
            cmd=np.zeros(count)
            prop=np.minimum(0.,idm(v[:,0],v[:,1],x[:,1]-x[:,0],speed))
            cmd[kind=='idm']=prop[kind=='idm']
            cmd[kind=='full']=-6
            cmd[kind=='discrete']=2*np.rint(prop[kind=='discrete']/2.)
            live=np.flatnonzero(active & np.isin(kind,['selected','hybrid','pairf','unguarded']))
            if len(live):
                cmd[live]=actions(net,cal,past,live,np.where(kind=='pairf','selected',kind),prop)
            ids=np.flatnonzero(active & np.isin(kind,['physical','pairf','no_queue','no_rear']))
            if len(ids):
                u=x[ids]
                z=np.stack([u[:,1]-u[:,0]-length,u[:,0]-u[:,2]-length],1)
                pending=queue[i:i+wait,ids].T.copy()
                pending[kind[ids]=='no_queue']=0
                f,b=margins(v[ids],z,accel[ids],(v[ids,2]-past[-2][ids,5])/.04,pending)
                b[kind[ids]=='no_rear']=np.inf
                proposal[ids]=cmd[ids]
                cmd[ids]=-filter_brake(-cmd[ids],f,b)
                changes[ids]+=cmd[ids]!=proposal[ids]
                commands[ids]+=1
            queue[i+wait:i+wait+10]=cmd
        reaction[i]=idm(v[:,2],v[:,0],x[:,0]-x[:,2],speed+db)
        accel+=np.clip(queue[i]-accel,-20*step,20*step)
        ac=np.stack([accel,-brake*((i>=start)&(i<end)),reaction[i-rear_wait] if i>=rear_wait else np.zeros(count)],-1)
        vn=np.maximum(v+step*ac,0)
        x[active]+=step*(v[active]+vn[active])/2
        v[active]=vn[active]
        effort+=active*step*accel**2
        first[active & ~ever &(accel<0)]=(i+1)*step
        ever|=active&(accel<0)
        g1=x[:,1]-x[:,0]-length;g2=x[:,0]-x[:,2]-length
        mf=np.minimum(mf,g1);mb=np.minimum(mb,g2)
        front|=active&(g1<=0)
        back|=active&(g2<=0)
        stop[active&(front|back)]=(i+1)*step
        if i%2==1:past.append(np.hstack([x.copy(),v.copy()]))
        if history and (i%10==9 or np.any((front|back)&active)):
            for n in np.flatnonzero(active & ((i%10==9)|front|back)):
                records.append((n%k,kind[n],delay,lag,(i+1)*step,g1[n],g2[n],v[n,0],v[n,2],accel[n],ac[n,2],x[n,0],v[n,1],cmd[n],proposal[n]))
    a=pd.DataFrame(dict(case=np.tile(np.arange(k),len(policies)),policy=kind,delay=delay,lag=lag,
                  speed=speed,front_gap=gf,rear_gap=gb,closing=df,rear_closing=db,pulse=brake,
                  onset=start*step,duration=(end-start)*step,front=front,rear=back,any_hit=front|back,
                  braked=ever,first=stop,first_brake=first,changes=changes,commands=commands,min_f=mf,min_b=mb,
                  progress=x[:,0],effort=effort))
    return a,pd.DataFrame(records,columns='case policy delay lag t gap_front gap_rear speed rear_speed a rear_a x front_speed cmd nominal'.split())

def series(split):
    if split=='grid':return grid(),{}
    if split=='continuous':return validation_conditions(),{}
    rng=np.random.default_rng(73127)
    if split=='shift':
        n=256
        return rng.uniform([15.,10.,6.,0.,0.,2.],[30.,36.,30.,4.,4.,6.],(n,6)),dict(onset=rng.uniform(.2,1.,n),duration=rng.uniform(1.,2.6,n))
    if split=='coast':
        return np.array(list(product([18.,28.],[30.,45.,60.],[12.,25.],[0.],[0.],[0.]))),{}
    raise ValueError(split)

def run(split):
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    results=[];profiles=[]
    p,options=series(split)
    for delay,lag in product((.7,1.1),(0.,.8)):
        modes=['pairf','physical','idm','discrete','no_rear','no_queue','full','keep']
        if split=='shift':modes+=['selected','hybrid']
        a,b=simulate(net,cal,p,delay,lag,modes,history=True,**options)
        results.append(a);profiles.append(b)
        print(split,delay,lag,a.groupby('policy')[['front','rear']].sum().T,flush=True)
    d=pd.concat(results)
    print(d.groupby('policy')[['front','rear','any_hit','braked','changes']].sum(),flush=True)
    d.to_csv(out/f'control_{split}.csv.gz',index=False)
    pd.concat(profiles).to_csv(out/f'control_{split}_traces.csv.gz',index=False)
if __name__=='__main__':
    import sys
    for key in (sys.argv[1:] or ('grid','continuous','shift','coast')):run(key)
