"""Recompute illustrations from measured states. Does not use future samples for prediction."""
from replay import *
from experiments.solver.path_contact import inputs,draws
from experiments.solver.exposure import weights,query
from PIL import Image
art=here.parent/'docs/code/art' if (here.parent/'docs').is_dir() else here.parent/'code/art'

def read(ds,r,frames,ids):
    """Read records in frame-major order. All positions in the metric recording frame."""
    df,cl,scale=raw(ds,r)
    a=df.to_numpy();id,f=[df.index.get_level_values(j).values for j in (0,1)]
    ii=df.index.get_indexer(pd.MultiIndex.from_arrays([np.tile(ids,len(frames)),np.repeat(frames,len(ids))]))
    assert (ii>=0).all()
    return df,a,id,f,ii,scale

def get(ds,r,frames,e,ids):
    df,a,id,f,i,sc=read(ds,r,frames,ids)
    ec=df.index.get_indexer(pd.MultiIndex.from_arrays([np.repeat(e,len(frames)),frames]))
    assert min(ec)>=0
    x,b,R,pos,v,so,dr=encode(ds,r,a,id,f,i)
    data=dict(x=x,m=b,R=R,pos=pos,v=v.astype('f'),social=so.astype('f'),direction=dr)
    area=geometry(ds,r)[0];sh.prepare(area)
    loc,xy,d,l,u,ok,p=predict(data,area,'axis',37)
    assert np.all(v>.5) and sh.intersects_xy(area,*pos.T).all()
    cv=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
    pr=list(zip(xy,cv[..., [0,0,1],[0,1,1]],p))
    t=np.concatenate([a[ec,None],a[i].reshape(len(ec),len(ids),7)],axis=1)
    return t,sc,pr,dict(mask=b[0].reshape(8,15)[::-1],means=xy[0],local=loc[0],width=d[0],rotation=R[0])

def layer(ds,r,x,y,dx,dy):
    pre=Path('highD_inD_exiD_rounD')/(ds+'-dataset')/'data'
    s=pd.read_csv(pre/f'{r:02d}_recordingMeta.csv').iloc[0].orthoPxToMeter*dict(rounD=10,inD=12,exiD=6)[ds]
    u,h=int((x-dx)/s)-2,int(-(y+dy)/s)-2
    U,H=int((x+dx)/s)+2,int(-(y-dy)/s)+2
    chip=Image.open(pre/f'{r:02d}_background.png').crop((u,h,U,H)).convert('RGB')
    return dict(chip=np.asarray(chip),extent=np.array([u,U,-H,-h])*s)

def roads():
    for ds,r,id,frame in [('inD',15,95,6776),('rounD',17,614,22661)]:
        df,a,tid,f,i,sc=read(ds,r,[frame],[id])
        x,b,R,pos,v,so,dr=encode(ds,r,a,tid,f,i)
        inp=dict(x=x,m=b,R=R,pos=pos,v=v.astype('f'),social=so.astype('f'),direction=dr)
        area,axes=geometry(ds,r)
        gt=a[i[0]+np.arange(1,76),:2];assert tid[i[0]+75]==id
        curves=[]; best=[];err=[]
        for mode in ['map','axis']:
            _,xy,_,l,u,ok,p=predict(inp,area,mode,37)
            k=l[0].argmax()
            curves.append(xy[0]);best.append(k)
            err.append(np.linalg.norm(xy[0,k]-gt[4::5],axis=-1).mean())
            print('road',ds,frame,id,mode,k,err[-1],ok.sum(),ok[0,k])
        pts=np.vstack([pos,gt,*[c[k] for c,k in zip(curves,best)]])
        mid=(pts.min(0)+pts.max(0))/2
        w=max(11,(np.ptp(pts,axis=0)*[.58,.8]).max()+3.0)
        u,v=mid; mask=sh.intersection(area,sh.box(u-w-1,v-w-1,u+w+1,v+w+1))
        paths={f'road{n}':np.stack(a.xy,1) for n,a in enumerate([g for q in sh.get_parts(mask) for g in [q.exterior,*q.interiors]])}
        np.savez_compressed(art/f'new_{ds}.npz',obs=a[i[0]],pred=curves,k=best,err=err,gt=gt,c=mid,w=w,**layer(ds,r,*mid,w,w),**paths)

def rolling():
    frames=np.arange(21145,21329)
    t,sc,pr,_=get('rounD',21,frames,556,[555,557])
    es=state(np.repeat(t[:,0],2,axis=0));os1=state(t[:,1:].reshape(-1,7))
    s,R=inputs(es,os1,pr)
    y=query(s[:,:1],n=256).reshape(2,-1,2)
    z=pd.DataFrame(dict(frame=frames,E_555=y[1,:,0],E_557=y[1,:,1],W_555=y[0,:,0],W_557=y[0,:,1]))
    z.to_csv(art/'round.csv',index=False)
    k=z.W_557>z.W_555
    print('higher',k.sum(),(z.E_555>z.E_557).sum(),z[k].frame.tolist())
    print(z.loc[z.frame.isin([21186,21232,21272])])
    c=[99,-40];xx,yy=np.meshgrid(np.arange(-96,97)*.30,np.arange(-72,73)*.30)
    pts=np.c_[xx.ravel(),yy.ravel()]+c
    frames_to_draw=[21186,21232,int(z.iloc[(z.W_557-z.W_555).argmax()].frame),21187]
    print('draw',frames_to_draw)
    for frame in frames_to_draw:
        i=frame-21145
        q=query(s[2*i:2*i+2,:1],(pts-t[i,0,:2])@R[2*i],256)[1].max(0).reshape(xx.shape)
        row=dict(field=q,states=t[i],h=y[0,i],E=y[1,i],frame=frame)
        if frame==21187:
            _,_,_,more=get('rounD',21,[21187],556,[555,557])
            path=art/'round21.npz';z0=dict(np.load(path));z0.update(more,map=q,state=t[i]);np.savez_compressed(path,**z0)
        else:
            np.savez_compressed(art/f'roll{frame}.npz',**row,**layer('rounD',21,*c,29,22))
def action(ds,r,f,e,i,act,c,w):
    t,sc,pr,_=get(ds,r,[f],e,[i])
    es=state(t[:,0]);obs=state(t[:,1]);pose=m.poses(es)
    d=m.transformed([(es[0],obs[0],pr[0],None,0)],pose,np.array([0]))[0][:,[0,act]]
    h=pose[1][0,0,[0,act]]
    dx=np.linspace(-w,w,101);xx,yy=np.meshgrid(dx,dx)
    pts=np.c_[xx.ravel(),yy.ravel()]+c
    A=np.stack([np.sin(h),np.cos(h)],-1)
    parts=[]
    for j in range(0,len(pts),100):
        off=pts[j:j+100]-t[0,0,:2]
        z=np.broadcast_to(d,(len(off),*d.shape[1:])).copy()
        z[...,0]-=(off@A.transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        z[...,1]-=(off@(A[...,::-1]*[1,-1]).transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        parts.append(query(z,n=256)[1,:,:,0])
    ex=np.concatenate(parts).T.reshape(2,*xx.shape)
    a,b=draws(256).T
    x=d[...,0,None]+d[...,2,None]*a+d[...,3,None]*b
    y=d[...,1,None]+d[...,15,None]*a+d[...,6,None]*b
    sn,cs=d[...,4,None],d[...,5,None]
    dis=np.maximum.reduce([np.abs(x)/d[...,7,None],np.abs(y)/d[...,8,None],np.abs(x*cs+y*sn)/d[...,9,None],np.abs(x*sn-y*cs)/d[...,10,None]])
    I=(np.exp2(-dis*dis).mean(-1)*d[...,11]).sum(2)[0]
    E=I@weights(75)
    np.testing.assert_allclose(E,query(d,n=256)[1,0,:,0],atol=1e-6)
    print('pair',e,i,E,E[1]-E[0],I[:,-1],I.max(),flush=True)
    np.savez_compressed(art/f'act{e}.npz',state=t[0],xy=pose[0][0,0,[0,act]],ang=h,E=E,I=I,field=ex[1]-ex[0],pred=pr[0][0][pr[0][2][:8].argmax()],c=c,w=w,**layer(ds,r,*c,w,w))

def transfer():
    d,a,id,f,ij,sc=read('rounD',21,np.arange(21205,21281),[556,555,557,559])
    t=a[ij].reshape(-1,4,7)
    pose=m.poses(state(t[0,:1])); actions=[0,13,19]
    info=pd.read_csv(here/'replay_axis37.csv.gz').query("ds=='rounD' and r==21 and f==21205 and e==556").set_index('action')
    scores=info.loc[actions]
    assert list(scores.hit)==[True,True,False] and list(scores.new)==[False,True,False]
    np.savez_compressed(art/'change.npz',t=t,xy=pose[0][0,0,actions],angle=pose[1][0,0,actions],score=(scores.w+scores.wp).values/2,H=(scores.h+scores.hp).values/2,**layer('rounD',21,96,-38,32,25))
if __name__=='__main__':
    roads();transfer();rolling()
    action('inD',15,6736,97,95,9,[64,-28],16)
    action('rounD',21,21269,556,557,17,[93,-34],16)
