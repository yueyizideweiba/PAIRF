"""Check batched predictions, single-window solver and raw field using identical observation keys."""
from maps import *
from experiments.solver.paired_braking import solve_online
def compare():
    model=J.PredictorQTP(str(ROOT/'full_37.pt'))
    cal=J.CF.load(str(ROOT/'region.json'))
    rows=[]
    for k in dims:
        c=data(k)
        f=c.f
        tr,cur=J.read(c.ds,c.rid,[f])
        obs=lambda i:J.context(c.ds,c.rid,i,f,tr,cur)
        batches={i:model.predict(obs(i)) for i in c.ids}
        for b in batches.values():J.CF.apply_to_batch(b,cal,group=c.ds)
        result=solve_online(obs(c.e),batches)
        p=np.array(c.row['pair'])[...,np.argsort(c.ids)]
        err=np.max(abs(result['pair']-p))
        grid=np.max(abs(c.field['raw']-np.array([result[j] for j in ('O','R0','Ac','Ae','Ag','delta')])))
        rows.append([k,err,grid,c.row['selected']*2,result['selected']*2,result['budget_met']])
    df=pd.DataFrame(rows,columns=['case','pair_error','raw_error','replay','online','budget_met'])
    print(df.to_string())
    df.to_csv(here/'study/api.csv',index=False)
    assert (df.online==df.replay).all() and df.raw_error.max()<.005
if __name__=='__main__':compare()
