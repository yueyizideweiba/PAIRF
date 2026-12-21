"""Report the pre-defined mixed sample, stability tests, matched pairs and the conditional cost."""
from report15 import *
def save():
    rows=[];cross=[]
    for label,kind,methods in [('final','restart',['zero','','half','hard','tight','flat','reset','clear','majority','regret']),('primary','resume',['zero','','clear','majority','regret']),('balance','resume',['zero','','regret']),('balance','restart',['zero','','regret'])]:
        def load(tag):
            files=sorted((old if tag=='hold' and label!='balance' else D).glob(f'{label}_{kind}_*_*_{tag}.csv'))
            assert len(files)==(2 if label=='balance' else 1),files
            return pd.concat([pd.read_csv(p).assign(seed=int(p.name.split('_')[2])) for p in files],ignore_index=True)
        hold=load('hold'); ok=~hold.hit
        for method in methods:
            t=load(C+method);assert t[['seed','case']].equals(hold[['seed','case']])
            if method=='zero':off=t
            for metric,mask,name in [('hit',ok|~ok,'hit'),('bg',ok,'induced')]:
                x=off[metric][mask];y=t[metric][mask]
                cross.append([label,kind,method or 'full',name,len(x),x.sum(),y.sum(),*dif(x,y)])
            rows.append([label,kind,method or 'full',len(t),ok.sum(),t.hit.sum(),t.ego.sum(),t.bg.sum(),t.bg[ok].sum(),t.success.sum(),t.progress.mean()])
    summary=pd.DataFrame(rows,columns='group kind adjustment n clear hit ego bg induced success progress'.split())
    summary.to_csv(D/'sensitivity.csv',index=False)
    pd.DataFrame(cross,columns='group kind adjustment outcome n before after avoided added pp low high p'.split()).to_csv(D/'sensitivity_pairs.csv',index=False)
    return summary
if __name__=='__main__':print(save().to_string(index=False))
