"""Inspect first replay mismatch, not first low forecast score."""
from diagrams import *
def diagnose(key,k):
    ds,r,e,t=key
    c=from_case(ds,r,e,t,Path('/tmp/pair_field_locations'))
    pose=m.poses([c.obj]);c.xy,c.yaw=[v[0] for v in pose[:2]]
    rec=[]
    for i in c.ids:
        gt=np.array([[*u.position,u.yaw] for u in list(c.tr[i].values())[1:]])
        h=gt[:,2];w,_,l=c.obj.dimensions;ow,_,ol=c.cur[i].dimensions
        for delta in (0,1):
            ang=c.yaw[delta,k]
            dx,dz=(gt[:,:2]-c.xy[delta,k]).T
            C,D=abs(np.cos(h-ang)),abs(np.sin(h-ang))
            def sep(a,l,w,ol,ow):
                return np.maximum(abs(dx*np.sin(a)+dz*np.cos(a))-(l+ol*C+ow*D)/2,
                              abs(dx*np.cos(a)-dz*np.sin(a))-(w+ow*C+ol*D)/2)
            s=np.maximum(sep(h,ol,ow,l,w),sep(ang,l,w,ol,ow))
            if s.min()>0:continue
            z=s.argmin()
            paths,cv,p=c.pred[i]
            interp=lambda x:np.array([np.interp((z+1)/25,np.arange(16)/5,y) for y in np.vstack([c.cur[i].position,x]).T])
            q=np.stack([interp(x) for x in paths]);pred=q[p[:-1].argmax()]
            err=q-gt[z,:2];a=ang[z]
            lat=err@np.array([np.cos(a),-np.sin(a)])
            rec.append([s[z],i,delta,z,pred,gt[z],np.linalg.norm(err,axis=1).min(),np.linalg.norm(pred-gt[z,:2]),np.min(abs(lat)),np.linalg.norm(c.obj.velocity)])
    return c,min(rec,key=lambda z:z[0])
def annotate(v):
    fields=['recordingId','trackId','class','length','width']
    metadata=pd.concat([pd.read_csv(f'highD_inD_exiD_rounD/exiD-dataset/data/{k}_tracksMeta.csv')[fields] for k in v.r.unique()])
    return v.merge(metadata,left_on=['r','i'],right_on=fields[:2],validate='m:1').drop(columns=fields[:2])
def run():
    d=pd.read_csv(m.out/'decisions.csv.gz').query("site and policy=='full' and domain=='road' and phase in (1,2) and selected_hit")
    out=[];f,ax=layout(2,3,3.36,.045,.24,space=.04)
    for _,r in d.iterrows():
        c,(margin,i,delta,z,pred,gt,mn,err,lat,v)=diagnose((r.ds,r.r,r.e,r.f),r.a)
        assert abs(margin-r.selected_margin)<1e-4
        out.append([r.r,r.e,r.f,i,delta,(z+1)/25,r.a,r.selected_w,margin,mn,err,lat,v])
        if r.e not in (100,318):continue
        u=int(r.e==100)
        origin=(gt[:2]+pred+c.xy[delta,r.a,z])/3
        c.p=i
        for j,a in enumerate(ax[u]):
            scene(a,c,origin,10)
            if not u:header(a,['(a) 保持与实测邻车','(b) 偏转与首选预测','(c) 偏转与实测邻车'][j])
            k=0 if not j else r.a
            x,y=c.xy[delta,k,z],c.yaw[delta,k,z]
            if j==1:
                paths,cv,p=c.pred[i]
                t=np.vstack([c.cur[i].position,paths[p[:-1].argmax()]])
                v1=t[z//5+1]-t[z//5];h=np.arctan2(*v1)
                p1=pred;hist=np.vstack([t[:z//5+1],p1])
            else:
                p1=gt[:2];h=gt[2];hist=np.array([s.position for s in list(c.tr[i].values())[:z+2]])
            track(a,hist,mint,'--',1.3,False)
            track(a,c.xy[delta,k,:z+1],ego,'-',1.3,False)
            for obj,p2,ang,col in [(c.obj,x,y,ego),(c.cur[i],p1,h,target)]:
                mark(a,obj,p2,ang,col);outline(a,obj,p2,ang,col)
            tag(a,.027,.945,f'{r.e} / {i}    {(z+1)/25:.2f} s')
            bar(a,10,3)
    v=pd.DataFrame(out,columns='r e f i delay_index time action score margin min_error top_error min_lateral speed'.split())
    print(v.round(3).to_string(index=False));print(v.median())
    annotate(v).to_csv(m.out/'failures.csv',index=False);save(f,'foreign')
if __name__=='__main__':run()
