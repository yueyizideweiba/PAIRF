"""An audit of gradients from training data and of the m-calibration branch.
Use paired random mini-batches. Norms are pre-update, pre-clip; not loss multipliers."""
from road_fit import *
import pandas as pd
from pathlib import Path
dest=Path(__file__).parent/'study/x17'
def audit():
 train=data('train');val=data('val')
 rows=[];baseline=[]
 for seed in [37,67,97]:
    torch.manual_seed(seed)
    model=MapQTP().to(dev);par=tuple(model.mix.parameters())
    ids=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(1301+seed))[:32*1024].to(dev).view(32,1024)
    for stage in ['init','fitted']:
        if stage=='fitted':model.load_state_dict(torch.load(dest/'paired'/f'base_{seed}.pt',map_location=dev,weights_only=True))
        for k,u in enumerate(ids):
            a,b,i,miss,l,p,e,s=assess(model,[x[u] for x in train])
            terms=[a[i,b].mean(),a[:,0].mean(),(.05*s+.5*(e-s).relu()).mean(),F.cross_entropy(l,b),F.binary_cross_entropy_with_logits(p,miss)]
            coeff=[1.,.40,.20,.12,.045]
            torch.testing.assert_close(sum(w*q for w,q in zip(coeff,terms)),loss(model,[x[u] for x in train]))
            for w,term,name in zip(coeff,terms,['minADE','first','width','rank','miss']):
                g=torch.autograd.grad(term,par,retain_graph=True)
                norm=torch.stack([v.square().sum() for v in g]).sum().sqrt().item()
                rows.append([seed,stage,k,name,w,term.item(),norm,w*norm])
    with torch.no_grad():
        frac=torch.cat([assess(model,[x[u] for x in train])[3] for u in torch.arange(len(train[0]),device=dev).split(4096)]).mean()
        a,b,i,m,l,u,e,s=assess(model,val)
        ss=json.loads((dest/'paired'/f'base_{seed}.json').read_text())['best']
        assert abs(ss['missBCE']-F.binary_cross_entropy_with_logits(u,m).item())<.0001
        baseline.append([seed,frac.item(),m.mean().item(),F.binary_cross_entropy(frac.expand_as(m),m).item(),F.binary_cross_entropy_with_logits(u,m).item(),((frac-m)**2).mean().item(),((u.sigmoid()-m)**2).mean().item()])
 a=pd.DataFrame(rows,columns='seed stage batch term weight loss raw_norm weighted_norm'.split())
 a.to_csv(dest/'gradients.csv',index=False)
 print(a.groupby(['stage','term'])[['loss','raw_norm','weighted_norm']].median().round(6))
 d=pd.DataFrame(baseline,columns='seed trainfreq valfreq constantBCE networkBCE constantBrier networkBrier'.split())
 print(d.round(6));d.to_csv(dest/'miss_control.csv',index=False)
if __name__=='__main__':audit()
