"""Use only complete pairs. Verify new scoring on the previous validation histories."""
from read21 import *
ref='bufferreserve'; others=['hold','solo','bufferreserveplain','bufferreserveraw',ref]
groups=dict(main=9984,extra=7680,hidden=9216,fresh=11520,outside=4608)
def check(tag,full=True):
 a=fetch(tag);s=groups[tag];final=[]
 lookup={}
 for m,t in a.groupby('method'):
    if m not in others+['origsolo','buffer','origbuffer','bufferplain']:continue
    if len(t)!=s:
        if full:raise AssertionError((tag,m,len(t)))
        continue
    assert not (t.bg&t.ego).any()
    t=t.set_index(['seed','kind','case']).sort_index()
    assert t.index.is_unique
    lookup[m]=t
 assert set(others)<=set(lookup)
 new=lookup[ref];base=lookup['solo']
 for name,t in lookup.items():
    assert new.index.equals(t.index)
    for k in ['all',*sorted(new.index.unique('kind'))]:
        u=new if k=='all' else new.xs(k,level='kind')
        q=t if k=='all' else t.xs(k,level='kind')
        final.append([tag,k,name,len(q),q.clear.sum(),*q[mets].sum(),(q.changed>0).sum(),(q.ego&~base.loc[t.index,'ego'].to_numpy()).sum() if k=='all' else (q.ego&~base.xs(k,level='kind').ego).sum(),q.effort.mean(),q.progress.mean()])
 result=pd.DataFrame(final,columns='tag kind policy n clear hit ego bg new success changed added_ego effort progress'.split())
 result.to_csv(d/f'final_{tag}.csv',index=False)
 paired=[]
 for name,t in lookup.items():
    for k in ['all',*sorted(new.index.unique('kind'))]:
        u=new if k=='all' else new.xs(k,level='kind')
        q=t if k=='all' else t.xs(k,level='kind')
        for metric in mets:paired.append([tag,k,name,metric,*dif(q[metric],u[metric])])
 out=pd.DataFrame(paired,columns='tag kind reference metric removed introduced delta_pp lo hi p'.split())
 out.to_csv(d/f'paired_{tag}.csv',index=False)
 print(result[result.kind=='all'].round(3).to_string(index=False))
 print(out[(out.kind=='all')&out.reference.isin(others[1:4])&out.metric.isin(['hit','new','ego'])].round(5).to_string(index=False))
 if tag=='main':
    for s in d.glob('main*origsolo.csv'):
        for suffix,f in [('renew17solo','origsolo'),('hold','hold')]:
            x=pd.read_csv(s.parent/s.name.replace('origsolo',f));y=pd.read_csv(d.parent/'x17'/s.name.replace('main','test17').replace('origsolo',suffix))
            for col in ['case','hit','ego','bg','stop','success','FR','FC','RC']:assert np.array_equal(x[col],y[col]),(s,col)
 return result,out
if __name__=='__main__':
 import sys
 for k in sys.argv[1:] or groups:check(k)
