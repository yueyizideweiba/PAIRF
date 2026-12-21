from road_fit import *
from stable import official,stabilize
from scipy.special import softmax,expit
new=out/'v3';new.mkdir(exist_ok=True)
@lru_cache(2)
def get_net(mode):
    model=MapQTP(mode=='map')
    model.load_state_dict(torch.load(out/(mode+'37.pt'),map_location='cpu',weights_only=True))
    return model.eval().to(dev)
@torch.inference_mode()
def infer(a,mode='map'):
    net=get_net(mode)
    args=[torch.as_tensor(a[k],device=dev) for k in ['x','m','v']]
    loc,d,l,u=[x.cpu().numpy().astype(float) for x in net(*args)]
    miss=expit(u[:,None])
    pi=np.column_stack([softmax(l,axis=1)*(1-miss),miss])
    R=a['R']
    mean=loc@R[:,None].swapaxes(-1,-2)+a['pos'][:,None,None]
    cov=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
    return mean,cov[..., [0,0,1],[0,1,1]],pi
def source(f):
    ds,r,rows=pickle.loads(f.read_bytes())
    missing,log=vet(ds,r,rows)
    a=dict(np.load(root/('test_'+f.name+'.npz')))
    pp=[p for _,_,q in rows for p in q]
    assert np.array_equal(a['ids'],[[o.track_id,o.frame] for _,o,*_ in pp])
    np.testing.assert_allclose(a['pos'],[o.position for _,o,*_ in pp],atol=1e-6)
    np.testing.assert_allclose(a['gt'],(np.array([g[4::5,:2] for _,_,_,g,_ in pp])-a['pos'][:,None])@a['R'],atol=1e-5)
    def rec(mode):
        it=iter(zip(*infer(a,mode)))
        return [(e,t,[(x,y,next(it),g,k) for x,y,_,g,k in p]) for e,t,p in rows]
    ans=[]
    for mode in ['old','blind','map']:
        inputs0=rows if mode=='old' else rec(mode)
        sets,stats=filter_rows(ds,r,inputs0,missing)
        stats['model']=mode
        ans.append(stats)
    pd.concat(ans).to_csv(new/(f.name+'.pred.gz'),index=False)
    return ds,r,sets,log
def prepare(f):
    dest=new/(f.name+'.pkl')
    if dest.exists():return
    ds,r,sets,log=source(f)
    dest.write_bytes(pickle.dumps((ds,r,sets,log),protocol=5))
    print(f.name,len(sets[1]),flush=True)
def checktum(f):
    dest=new/(f.name+'.cmp')
    if dest.exists():return
    ds,r,sets,log=pickle.loads((new/(f.name+'.pkl')).read_bytes())
    vals=[]
    for i in range(0,len(sets[1]),48):
        sub=sets[1][i:i+48];parts=[v for _,_,p in sub for v in p]
        es,os,pr,gt,_=zip(*parts)
        glr=scores(es,os,pr,'conditional',hold=True)[:,0,0]
        u=inputs(es,os,pr)[0][:,:1].transpose(0,1,3,2,4).reshape(len(parts),75,9,1,16)
        peak=quadrature(u,[[0,0]],256)[...,0].clip(0,1)
        n=0
        for e,t,p in sub:
            sl=slice(n,n+len(p));n+=len(p)
            vals.append([e,t['frame'],*official(p,audit=True),1-(1-glr[sl]).prod(),(1-(1-peak[sl]).prod(0)).max()])
    pd.DataFrame(vals,columns='e f stable calls low high glr peak'.split()).to_csv(dest,index=False)
    print(f.name,flush=True)
def paths():
    return sorted(site.glob('*_*'))+sorted(tmp.glob('*_*'))
if __name__=='__main__':
    if 'tum' in sys.argv:stabilize()
    for f in paths():
        (checktum if 'tum' in sys.argv else prepare)(f)
