"""Evaluate logged top-1 after the same drivable-centre test, with recording bootstrap."""
from train import *
from prepare import study,geometry,sh,pd
from scipy.special import expit,softmax
from functools import lru_cache

@lru_cache(None)
def model(mode,seed):
    net=MapQTP() if mode=='map' else Interaction(mode)
    net.load_state_dict(torch.load(out/f'{mode}{seed}.pt',map_location='cpu',weights_only=True))
    return net.eval()

@torch.inference_mode()
def predict(a,area,mode,seed):
    x=a['x']
    if mode!='map':
        x=np.column_stack([x,a['social'].reshape(len(x),-1),a['direction']])
    net=model(mode,seed)
    loc,d,l,u=[z.numpy().astype(float) for z in net(*map(torch.as_tensor,(x,a['m'],a['v'])))]
    R,pos=a['R'],a['pos']
    mean=loc@R[:,None].swapaxes(-1,-2)+pos[:,None,None]
    path=np.concatenate([np.broadcast_to(pos[:,None,None],mean[:,:,:1].shape),mean],axis=2)
    ok=sh.covers(area,sh.linestrings(path))
    p=softmax(l,axis=1)*(1-expit(u)[:,None])
    w=p*ok; use=(w.sum(1)>1e-10)&~ok.all(axis=1)
    p[use]=w[use]*((p[use].sum(1)/w[use].sum(1))[:,None])
    return loc,mean,d,l,u,ok,np.column_stack([p,expit(u)])

def run(mode,seed):
    targets=pd.read_csv(study/'accuracy3.csv.gz').query("model=='map'").drop_duplicates(['ds','r','f','id'])
    parts=[]
    for (ds,r),t in targets.groupby(['ds','r']):
        a=dict(np.load(root/f'test_{ds}_{r}.npz'))
        area,_=geometry(ds,r);sh.prepare(area)
        np.testing.assert_array_equal(t[['id','f']].values,a['ids'])
        loc,_,d,l,u,ok,w=predict(a,area,mode,seed)
        k=np.arange(len(t)); b=l.argmax(1);c=w[:,:8].argmax(1)
        dist=np.linalg.norm(loc-a['gt'][:,None],axis=-1)
        out1=t[['ds','r','f','id','site']].copy()
        out1['off0']=(~ok[k,b]).astype(int);out1['off1']=(~ok[k,c]).astype(int)
        out1['ade1']=dist[k,c].mean(1);out1['fde1']=dist[k,c,-1]
        out1['minADE']=dist.mean(2).min(1)
        out1['miss']=(dist[:,:,-1].min(1)>2).astype(int)
        out1['missce']=np.logaddexp(u,0)-u*out1.miss
        if mode=='map':
            out1['gap_ade']=abs(t.ade1-out1.ade1)
            out1['gap_fde']=abs(t.fde1-out1.fde1)
            out1['off_diff']=abs(t.off1-out1.off1)
        parts.append(out1)
    z=pd.concat(parts,ignore_index=True)
    if mode=='map':
        print(z[['gap_ade','gap_fde','off_diff']].agg(['max','mean','sum']),flush=True)
        assert z.gap_ade.max()<5e-5 and z.off_diff.sum()==0
    z.to_csv(out/f'{mode}{seed}.csv.gz',index=False,compression={'method':'gzip','mtime':0})

def summarize():
    modes=['single','history','current_axis','axis']
    joined=[];items=[];traces=[]
    for mode in ['map']+modes:
        for seed in ([37] if mode=='map' else [37,41,53]):
            d=out/f'{mode}{seed}.csv.gz'
            if not d.exists():continue
            t=pd.read_csv(d)
            for group,b in t.groupby('site'):
                items.append(dict(site=group,mode=mode,seed=seed,n=len(b),**b['off0 off1 ade1 fde1 minADE miss missce'.split()].mean(),p95=b.ade1.quantile(.95)))
            joined.append(t.assign(mode=mode,seed=seed))
            if mode!='map':
                j=json.loads((out/f'{mode}{seed}.json').read_text())
                ep=j['best_epoch'];_,a,b,c=j['history'][ep-1]
                traces.append(dict(mode=mode,seed=seed,epoch=ep,minADE=a,topADE=b,objective=a+b/2,parameters=j['parameters']))
    pd.DataFrame(traces).to_csv(out/'validation.csv',index=False)
    r=pd.DataFrame(items);r.to_csv(out/'results.csv',index=False)
    s=r.drop(columns='seed').groupby(['site','mode']).mean()
    print(s.round(6).to_string(),flush=True);s.to_csv(out/'means.csv')
    if len(items)!=26:return
    allrows=pd.concat(joined)
    z=allrows.groupby(['site','ds','r','mode']).ade1.agg(['sum','count'])
    z['sum']/=np.where(z.index.get_level_values(3)=='map',1,3)
    rows=[]
    for site in [False,True]:
        totals=z.xs(site).unstack(-1);p=totals['sum'];q=totals['count']['map'].values
        rng=np.random.default_rng(37); J=rng.integers(len(q),size=(20000,len(q)))
        for a,b in [('single','history'),('history','axis'),('current_axis','axis'),('map','axis'),('map','history'),('map','single'),('single','current_axis')]:
            e=(p[a]-p[b]).values
            l,h=np.quantile(e[J].sum(1)/q[J].sum(1),[.025,.975])
            rows.append(dict(site=site,ref=a,alt=b,gain=e.sum()/q.sum(),lo=l,hi=h,improved=(e>0).sum(),total=len(e)))
    pd.DataFrame(rows).to_csv(out/'paired.csv',index=False)

if __name__=='__main__':
    for seed in (37,41,53):
        for mode in (['map'] if seed==37 else [])+['single','history','axis','current_axis']:
            if (out/f'{mode}{seed}.pt').exists() and not (out/f'{mode}{seed}.csv.gz').exists():
                print(mode,seed,flush=True);run(mode,seed)
    summarize()
