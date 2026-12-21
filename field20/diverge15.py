from trial15c import *
from report15 import C,D
import model15c
def trace(kind,seed,n,items):
    d=sample(kind,n,seed).iloc[items.case]
    old=model15c.choose15
    diffs=[]
    def monitor(F,valid,mid,cost,base,N,P,mode):
        a,r=old(F,valid,mid,cost,base,N,P,C)
        b,_=old(F,valid,mid,cost,base,N,P,C+'zero')
        ix=np.arange(len(a))
        s=(a!=b,order[b],order[a],F[ix,b],F[ix,a],N[ix,b],N[ix,a],P[ix,b],P[ix,a])
        diffs.append(np.stack(s,-1))
        return b,r
    model15c.choose15=monitor
    xy,log=simulate(kind,d,C+'zero',save=True)
    q=np.concatenate(diffs)
    model15c.choose15=old
    for i,row in enumerate(items.itertuples()):
        ix=np.flatnonzero((log[:,0]==i)&(q[:,0]==1))
        if len(ix):
            j=ix[0]
            yield [kind,seed,row.case,row.holdhit,row.fullhit,round(log[j,1]*.04,2),*q[j,1:]]
if __name__=='__main__':
    a=pd.read_csv(D/'changes.csv').query('group in ["base","stress","test"]')
    r=[]
    for (k,sd),d in a.groupby(['kind','seed']):
        r+=list(trace(k,sd,1024 if k=='resume' else 768,d))
    df=pd.DataFrame(r,columns='kind seed case hold loss t a0 a1 f0 f1 n0 n1 p0 p1'.split())
    df.to_csv(D/'divergence.csv',index=False)
    print(df.round(3).to_string(index=False))
