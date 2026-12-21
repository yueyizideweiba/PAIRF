"""Joint contact-free progress, denominator includes early terminations."""
import numpy as np
import pandas as pd
from interaction_stats import out,names

def combined(split):
    df=pd.read_csv(out/'interaction_guard.csv.gz')
    v=pd.concat([df[df.split==split]]+[pd.read_csv(out/f'interaction_{split}_{kind}.csv.gz') for kind in ('merge','cross')])
    assert not v.duplicated(['kind','case','policy']).any()
    assert v.groupby(['kind','case']).size().eq(len(names)+2).all()
    return v

def summary():
    frames=[]
    for split in ('test','lag','stress'):
        d=combined(split)
        free=~d.contact
        ratio=d.distance/(5*d.speed)
        d['clear']=free
        for k in [50,60,70,75,80,90]:
            d[f'pass{k}']=free&(ratio>=k/100)
        d['retained']=np.where(free,ratio,0.)
        cols=['contact','clear','braked']+[k for k in d if k.startswith('pass')]
        g=d.groupby('policy')
        df=g[cols].sum()
        df['retained']=g.retained.mean()
        df['n']=g.size()
        frames.append(df.assign(split=split))
    x=pd.concat(frames)
    x.to_csv(out/'interaction_progress.csv')
    return x
if __name__=='__main__': print(summary().to_string())
