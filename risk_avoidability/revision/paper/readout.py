"""Post hoc readout experiment with matched recurrent and attention baselines."""
from replicate import *
from experiments.prediction.qtp_velocity import expected_ade_choice
def paired(ids,delta):
    rng=np.random.default_rng(37)
    out=np.zeros((5000,2))
    for d in range(4):
        v=np.array([(delta[(ids[:,0]==d)&(ids[:,1]==r)].sum(),sum((ids[:,0]==d)&(ids[:,1]==r))) for r in np.unique(ids[ids[:,0]==d,1])])
        out+=v[rng.integers(len(v),size=(5000,len(v)))].sum(1)
    return np.quantile(out[:,0]/out[:,1],[.025,.975])
if __name__=='__main__':
    rows=[]
    for split in [range(12,16),range(20,24)]:
        a=load(split);dom=a['ids'][:,0];gt=a['gt']
        for name in ['QTP-motion','GRU','Transformer','full_37','full_17','full_73','direct_37','no_anchor_37','no_neighbors_37']:
            if name=='QTP-motion':
                if split.start!=12:continue
                original=aligned(a)
                paths=original['QTP'][...,1]
                l=np.log(original['weights'][:,:8].clip(min=1e-30))
            elif name not in ('GRU','Transformer'):
                net=PredictorQTP(str(ROOT/(name+'.pt'))).model.to(DEVICE)
                qt,l,*_=infer(net,split)
                paths=qt[...,1]
            else:
                net=Network(name).to(DEVICE).eval()
                net.load_state_dict(torch.load('runs/journal/'+name+'.pt',map_location=DEVICE,weights_only=False)['state'])
                with torch.no_grad():
                    pred=[net(torch.tensor(a['baseline'][i:i+256],device=DEVICE),torch.tensor(dom[i:i+256],device=DEVICE)) for i in range(0,len(dom),256)]
                    paths,l=[torch.cat(z).cpu().numpy() for z in zip(*pred)]
            p=torch.as_tensor(l).softmax(1)
            medoid=expected_ade_choice(torch.as_tensor(paths),p).numpy()
            dist=np.linalg.norm(paths-gt[:,None],axis=-1)
            v,w=[dist[np.arange(len(dom)),ix] for ix in (l.argmax(1),medoid)]
            lo,hi=paired(a['ids'],(w-v).mean(-1))
            for i,ds in enumerate(DOM+('All',)):
                m=dom==i if i<4 else dom>=0
                rows.append(dict(start=split.start,model=name,ds=ds,n=m.sum(),map_ade=v[m].mean(),ade=w[m].mean(),
                                 map_fde=v[m,-1].mean(),fde=w[m,-1].mean(),changed=(l.argmax(1)[m]!=medoid[m]).sum(),
                                 delta_lo=lo if i==4 else None,delta_hi=hi if i==4 else None))
    df=pd.DataFrame(rows)
    df.to_csv(Path(__file__).parent/'study/readout.csv',index=False)
    print(df[df.ds=='All'].to_string(index=False))
