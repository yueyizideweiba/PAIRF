from results import *
from temporal import derive
from scipy.optimize import linear_sum_assignment
def extra(d):
    summary=[];archive=[]
    for test,z in d.groupby('site'):
        q={k:z[k].to_numpy().reshape(-1,20) for k in 'w h g road hit new'.split()}
        z=z.iloc[::20].reset_index(drop=True); use=q['road'][:,0]
        z=z.loc[use].reset_index(drop=True);q={k:v[use] for k,v in q.items()}
        j=np.arange(len(z))
        w=q['w'];valid=q['road']
        wc,we,ph,base=classify(w,valid)
        z['phase']=ph;z['we']=we
        trans=derive(z)
        print(test,'phase times',len(trans),trans.tai.median(),(trans.tai<1).sum())
        print('hits by phase holding',np.bincount(ph[q['hit'][:,0]]))
        z['base']=base
        a=select(w,q['h'],valid)[2]
        print('edited phases',np.bincount(ph[a!=base],minlength=4))
        for name,metric in [('hit',q['hit']),('new',q['new'])]:
            v=metric[j,a].astype(int)-metric[j,base].astype(int)
            by=z.assign(diff=v).groupby(['ds','r'])['diff'].sum()
            print(name,by[by!=0].to_dict())
        for code,domain in [('brake',brake),('multi',np.ones(20,bool))]:
            OK=valid&domain
            def rule(mask):
                w1=np.where(mask,w,np.inf)[:,order]
                return order[np.where((w1<=.05).any(1),(w1<=.05).argmax(1),w1.argmin(1))]
            start=rule(OK)
            picks={'base':start,'net':rule(OK&(q['g']<=.02))}
            for gamma in [0,.01,.02,.05,.1]:
                picks['cap'+str(gamma)]=rule(OK&(q['h']<=gamma))
            fixed=picks['cap0.02'].copy()
            for _,g in z.groupby(['ds','r']):
                kk=g.index.to_numpy()
                slots=fixed[kk]
                cost=np.where(OK[kk],w[kk],1.e6)[:,slots]
                rows,cols=linear_sum_assignment(cost)
                assert (cost[rows,cols]<2).all()
                fixed[kk[rows]]=slots[cols]
            picks['quota']=fixed
            for name,k in picks.items():
                hit=q['hit'][j,k];n=q['new'][j,k]
                summary.append([test,code,name,len(z),sum(k!=0),sum(k!=start),sum(q['h'][j,k]>.02),sum(q['g'][j,k]>.02),sum(w[j,k]>.05),hit.sum(),n.sum(),sum(hit&~q['hit'][j,start]),sum(~hit&q['hit'][j,start]),sum(n&~q['new'][j,start]),sum(~n&q['new'][j,start])])
                z[code+name]=k
        archive.append(z)
    pd.DataFrame(summary,columns='site bank rule n intervention edit H G budget hit new loss gain plus minus'.split()).to_csv(out/'standalone.csv',index=False)
    pd.concat(archive).to_csv(out/'choice.csv.gz',index=False)
def paired_ci(d):
    for test,x in d.iloc[::20].groupby('site'):
        x=x.reset_index(drop=True)
        gr=x.groupby(['ds','r']).ngroup().to_numpy();size=max(gr)+1
        wt=np.random.default_rng(37).multinomial(size,np.full(size,1/size),size=2000)
        vals=[]
        for col in ['w','stable','glr','w0']:
            v=x[col].to_numpy()
            y=x.hit.to_numpy().astype(int)
            idx=np.argsort(-v);end=np.r_[np.diff(v[idx])!=0,True]
            def calc(b):
                cases=b[:,gr[idx]]
                tp=(cases*y[idx]).cumsum(1)[:,end]
                total=cases.cumsum(1)[:,end]
                return (np.diff(tp,prepend=0,axis=1)*(tp/np.maximum(total,1))).sum(1)/np.maximum(tp[:,-1],1)
            assert np.isclose(calc(np.ones((1,size)))[0],ap(y,v))
            a=np.concatenate([calc(chunk) for chunk in np.array_split(wt,50)])
            vals.append(a)
            print(test,col,np.round(np.quantile(vals[0]-a,[.025,.975]),5))
if __name__=='__main__':
    d,_,_=join()
    extra(d);paired_ci(d)
