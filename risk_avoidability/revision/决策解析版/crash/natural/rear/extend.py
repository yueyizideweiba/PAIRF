"""Examine the unobserved continuation of the pre-impact driving phase."""
from itertools import product

import numpy as np
import pandas as pd

from compare import HERE,prepare
from reactive import configs
from truncation import trial


def extend(d):
    # Lead vehicle stationary, driver holds the last acceleration until stopped
    # or overtaken by automatic control. The rear state is simulated by trial().
    r=d.iloc[-1]
    xs=r.gF
    v=r.v
    rows=[]
    for i in range(1,61):
        w=max(0.,v+.1*r.acc)
        xs-=.05*(v+w)
        rows.append(dict(t=r.t+.1*i,v=w,acc=(w-v)/.1,gF=xs,vF=0.,gR=np.nan,vR=np.nan))
        v=w
    return pd.concat([d,pd.DataFrame(rows)],ignore_index=True)


if __name__=='__main__':
    q=prepare(pd.read_csv(HERE/'radar.csv'))
    prefix=q[q.sync<q[q.acc>=3.].sync.iloc[0]]
    extended=extend(prefix)
    # Check whether the continued braking leads to a complete stop within the extension.
    at_stop=np.flatnonzero(extended.v.to_numpy()<=0.)[0]
    assert len(prefix)<at_stop
    rows=[]
    for idx,driver in enumerate(configs()):
        for carry,backup,mode,delay in product((False,True),(False,True),('pairf','recover','deficit'),(.7,1.1)):
            result=trial(extended,driver,delay,backup,mode,carry)
            # trial() by default adds another 6 seconds. Record hits beyond the
            # common follow-up boundary separately and recheck the common horizon.
            in_window=result['n']<=len(prefix)+60 and bool(result['overlap'])
            rows.append(dict(config=idx,carry=carry,backup=backup,mode=mode,delay=delay,
                             in_window=int(in_window),**result))
    f=pd.DataFrame(rows)
    f.to_csv(HERE/'decelerating.csv',index=False,float_format='%.9f')
    print(f.groupby(['mode','delay','backup','carry'])[['overlap','in_window','front','rear']].sum().to_string())
