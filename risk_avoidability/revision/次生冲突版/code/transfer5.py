"""How many neighbor contacts are absent if the ego holds course for the entire run?
Use exactly the locked environment. The hold policy has no command log.
"""
from analysis5 import sets, get, dif, root
import traffic6 as sim, inspect
import pandas as pd
import numpy as np

def hold_trace():
    source=inspect.getsource(sim.simulate)
    guard='log=np.concatenate(logdata)'
    assert source.count(guard)==1
    env=vars(sim).copy()
    exec(source.replace(guard,guard+' if logdata else np.empty((0,11))'),env)
    return env['simulate']

def classify(frame):
    return np.where(frame.ego,'ego',np.where(frame.bg,'other','free'))

def test():
    model=hold_trace()
    keys=dict(merge=966271,cross=966272,abort=966273,cutbrake=966274,resume=978013,
              hesitate=998501,yieldlate=998502,timid=1021731,signal=1021732)
    rows=[]; comparisons=[]
    for test in ('all5','first','second'):
        tag,kinds=sets[test]
        for k in kinds:
            base=sim.sample(k,1024,keys[k])
            tr,_=model(k,base,'hold',save=True)
            np.testing.assert_allclose(tr[:,:,0,1],0,atol=1e-10)
            np.testing.assert_allclose(tr[:,:,0,0],base.speed.to_numpy()[:,None]*.04*np.arange(126)[None],atol=1e-8)
            hold=model(k,base,'hold')
            h=sim.contacts(tr.reshape(-1,4,5)).reshape(len(tr),126,6)
            np.testing.assert_array_equal((h<=0).any((1,2)),hold.hit)
            frame=pd.DataFrame(dict(test=test,kind=k,case=hold.case,hold=classify(hold),stop=hold.stop))
            for p in ['node','guard','pair','guardplain','sum']:
                x=get(tag,k,p)
                assert x.case.equals(hold.case) and x.kind.equals(hold.kind)
                frame[p]=classify(x)
                frame[p+'_stop']=x.stop
            rows.append(frame)
    db=pd.concat(rows,ignore_index=True)
    db.to_csv(root/'transfer5.csv.gz',index=False)
    for test,d in db.groupby('test'):
        for cond,q in d.groupby('hold'):
            a=q.node.eq('other');b=q.guard.eq('other')
            comparisons.append([test,cond,len(q),a.sum(),b.sum(),*dif(a,b),q.node.eq('ego').sum(),q.guard.eq('ego').sum(),
                                (a & (q.node_stop<=q.stop)).sum(),(b & (q.guard_stop<=q.stop)).sum()])
    result=pd.DataFrame(comparisons,columns='test hold n node_others guard_others cleared added pp lo hi p node_ego guard_ego node_by_hold_stop guard_by_hold_stop'.split())
    result.to_csv(root/'transfer5.csv',index=False)
    print(result.round(4).to_string(index=False))
if __name__=='__main__':test()
