from recheck import *
from decision import select
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from scipy.stats import binomtest
def join():
    d=[];t=[];a=[]
    for path in sorted(work.glob('*.audit')):
        name=path.stem
        ds,r=name.split('_')
        z=pd.read_csv(work/(name+'.csv.gz'))
        u=z.iloc[::20][['e','f']].copy()
        for method in ['tum','fine','stable']:
            file=work/(name+'.'+method)
            if file.exists():
                v=pd.read_csv(file);assert np.array_equal(v[['e','f']].values,u[['e','f']].values)
                u[method]=v[method].values
        d.append(z.assign(**{k:u[k].to_numpy().repeat(20) for k in u if k not in ['e','f']}))
        t.append(pd.read_csv(work/(name+'.pred.gz')).assign(ds=ds,r=int(r),site=z.site.iloc[0]))
        a.append(pd.read_csv(path))
    return [pd.concat(x,ignore_index=True) for x in [d,t,a]]
def summary(d,site):
    mask=lambda s:d[s].to_numpy().reshape(-1,20)
    valid=mask('road')
    x=d.iloc[::20].reset_index(drop=True)
    for k in ['w0','w','peak','glr','tum','fine','stable']:
        if k in x and x[k].notna().all():print(k,len(x),x.hit.sum(),round(ap(x.hit,x[k]),5),round(auc(x.hit,x[k]),5))
    print('geometry relabelled',x.hold_old.sum(),(x.hold_old!=x.hit).sum())
    use=valid[:,0]
    ix=np.where(use)[0]
    res=[]
    z=x.loc[use,['ds','r','e','f','site']].copy()
    for v in ['w0','w']:
        w=mask(v);h=mask('h'+v[1:]);g=mask('g'+v[1:])
        p,ref,_=select(w,h,valid)
        z['phase'+v]=p[ix];z['base'+v]=ref[ix]
        def add(name,s,a):
            j=a[ix]
            hit=mask('hit')[ix,j];new=mask('new')[ix,j]
            refhit=mask('hit')[ix,ref[ix]]
            refnew=mask('new')[ix,ref[ix]]
            nh=h[ix,j]
            res.append([site,v,name,len(ix),*np.bincount(s[ix],minlength=4),hit.sum(),new.sum(),sum(L[j]!=0),sum((L[j]!=0)&(B[j]!=0)),(nh>.02).sum(),(ref[ix]!=j).sum(),sum(hit&~refhit),sum(refhit&~hit),sum(new&~refnew),sum(refnew&~new),sum((s[ix]<3)&(j!=0)),sum((s[ix]<3)&(j!=0)&hit)])
            if v=='w':
                for col,q in [('a',j),('hit',hit),('new',new),('H',nh),('W',w[ix,j])]:z[name+col]=q
        add('hold',p,np.zeros(len(p),int))
        for name,cond in [('brake',brake),('steer',B==0),('single',(B==0)|brake),('full',True),('net',g<=.02),('hard',h<=.02)]:
            wc,we,phase,k=classify(w,valid&cond)
            add(name,phase,k)
        for eta in [0,.005,.02,.05,.1]:
            _,_,q=select(w,h,valid,eta=eta)
            add('e'+str(eta),p,q)
    return pd.DataFrame(res,columns='site v name n safe warn em fail hit new turn comb exceed edit loss gain newloss newgain admitted errors'.split()),z
def six():
    from warning import data
    q=data()
    p=out/'six'
    z=pd.concat(pd.read_csv(f) for f in sorted(p.glob('*.csv')))
    g=pd.concat(pd.read_csv(f) for f in sorted(p.glob('*.pred')))
    a=q.merge(z,on=['ds','r','e','f'],validate='1:1')
    print('six',len(a),a.truth.sum(),len(g),g[['off0','off1','delta']].sum().to_list(),(g.valid==0).sum())
    for k in ['old','raw','gated']:print(k,ap(a.truth,a[k]),auc(a.truth,a[k]),(a[k]>.05).sum())
    print('disagreements',((a.raw>.05)!=(a.gated>.05)).sum())
if __name__=='__main__':
    d,t,a=join()
    print(len(a),a.sum(numeric_only=True).iloc[:6].to_dict(),a[['x','y','fx','fy']].max().to_dict())
    res=[];ed=[]
    for site1,u in t.groupby('site'):
        print(site1,len(u),u[['off0','off1','gtoff']].sum().to_list(),(u.valid==0).sum(),(u.b!=u.c).sum())
        print(u[['mass0','mass1','ade0','ade1','fde0','fde1','min0','min1']].mean().round(5).to_dict())
        print(u.groupby('ds').agg(n=('e','size'),off0=('off0','sum'),off1=('off1','sum'),ad0=('ade0','mean'),ad1=('ade1','mean')).round(3))
        r,z=summary(d[d.site==site1],site1)
        print(r[(r.v=='w')|r.name.isin(['full','e0.02'])].iloc[:,1:].to_string(index=False))
        print(pd.crosstab(z.phasew,z.fullhit),pd.crosstab(z.phasew,z['e0.02hit']))
        print('action and phase changes',(z.basew!=z.basew0).sum(),(z.phasew!=z.phasew0).sum())
        res.append(r);ed.append(z)
    pd.concat(res).to_csv(out/'newstats.csv',index=False)
    pd.concat(ed).to_csv(out/'actions.csv.gz',index=False)
    a.to_csv(out/'readcheck.csv',index=False)
    t.to_csv(out/'forecast.csv.gz',index=False)
    if len(list((out/'six').glob('*.csv')))==46:six()
