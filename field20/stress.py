"""Exploratory intervention after observing the exiD errors. Do not use as a fresh test."""
from frontier import *
def aux(ds,r,test):
    path=(Path('/tmp/pair_field_locations') if test else tmp)/f'{ds}_{r}'
    _,_,rows=pickle.loads(path.read_bytes())
    ans=[]
    for start in range(0,len(rows),24):
        sub=rows[start:start+24];p=[x for e,f,t in sub for x in t]
        idx=np.repeat(range(len(sub)),[len(t) for e,f,t in sub])
        states=poses([t[0][0] for e,f,t in sub])
        def cv(e,o,q,x,k):
            d=np.array(o.velocity)
            h=np.arctan2(*d) if np.linalg.norm(d)>.5 else o.yaw
            return e,o,q,np.column_stack([o.position+ts[:,None]*d,np.full(75,h)]),k
        gt=np.stack([cv(*item)[3] for item in p])[:,None,None]
        xy,alpha=[z[idx] for z in states[:2]]
        dx,dz=np.moveaxis(gt[...,:2]-xy,-1,0)
        beta=gt[...,2];c=abs(np.cos(beta-alpha));s=abs(np.sin(beta-alpha))
        dim=lambda j:np.array([item[j].dimensions for item in p]).T[:,:,None,None,None]/2
        w,_,l=dim(0);v,_,k=dim(1)
        def sep(a,l,w,k,v):
            return np.maximum(abs(dx*np.sin(a)+dz*np.cos(a))-l-c*k-s*v,abs(dx*np.cos(a)-dz*np.sin(a))-w-s*k-c*v)
        margins=np.maximum(sep(alpha,l,w,k,v),sep(beta,k,v,l,w)).min(-1)
        for i,(e,f,t) in enumerate(sub):
            g=margins[idx==i]
            hit=g<=0
            new=(hit&~hit[:,:,:1]).any((0,1))
            ans.extend([[ds,r,e,f['frame'],k,float(mg),bool(nw)] for k,(mg,nw) in enumerate(zip(g.min((0,1)),new))])
    return pd.DataFrame(ans,columns=keys+['action','cv_margin','cv_new'])
def runstress(test):
    z,q,_=collect(test);use=q['road'][:,0];j=np.arange(use.sum())
    extra=pd.concat([aux(ds,r,test) for ds,r in z.groupby(['ds','r']).groups])
    assert np.array_equal(z[keys].values,extra.iloc[::20][keys].values)
    extra.to_csv(out/f'cv_{int(test)}.csv.gz',index=False)
    v=extra.cv_margin.values.reshape(-1,20)[use]
    hcv=extra.cv_new.values.reshape(-1,20)[use]
    w,h,mask=[q[k][use] for k in ('w','h','road')]
    rows=[]
    for name,sc,t in [('base',w,h),('stress',np.maximum(w,v<=0),np.maximum(h,hcv))]:
        wc,we,phase,a=classify(sc,mask)
        co=mask&((wc[:,None]>.05)|comfort)
        for method,k in [('unrestricted',a),('protect',protect(sc,t,co,.02))]:
            frame=z.loc[use,keys].copy()
            frame['site']=test;frame['source']=name;frame['method']=method;frame['a']=k
            frame['phase']=phase
            for col in ['hit','new','w','h']:
                frame[col]=q[col][use][j,k]
            frame['cv']=v[j,k]
            rows.append(frame)
    return pd.concat(rows)
if __name__=='__main__':
    d=pd.concat([runstress(t) for t in (False,True)])
    d.to_csv(out/'stress.csv.gz',index=False)
    print(d.groupby(['site','source','method'])[['hit','new']].sum())
    print(d.query('phase in [1,2]').groupby(['site','source','method']).hit.agg(['sum','size']))
