"""One observation, balanced hypotheses and fixed delay, analytic Bayes-optimal failure risk."""
from pathlib import Path
from scipy.special import ndtr
import pandas as pd
import numpy as np
root=Path('revision/results')
def bayes(acc,last,t,delay=.1,sigma=.25):
    # Crossing paths differ by acc*t^2. Before reveal, both worlds produce identical histories.
    error=ndtr(-np.asarray(acc)*t**2/(2*sigma))
    return np.where(t+delay<=np.asarray(last)+1e-9,error,.5)

def study():
    df=pd.read_csv(root/'continuous.csv').query('n==35').copy()
    assert (df.margin<0).all() and len(df)==98
    rows=[]
    for sigma in [.1,.25,.5]:
        for delay in [0.,.1,.2]:
            for t in np.arange(9)/10:
                loss=bayes(df.acc,df['last'],t,delay,sigma)
                rows.append(dict(sigma=sigma,delay=delay,t=t,usable=(t+delay<=df['last']+1e-9).sum(),
                                 mean=loss.mean(),example=loss[df.example][0]))
    z=pd.DataFrame(rows)
    z.to_csv(root/'information.csv',index=False)
    print(z[(z.sigma==.25)&(z.delay==.1)])

if __name__=='__main__':study()
