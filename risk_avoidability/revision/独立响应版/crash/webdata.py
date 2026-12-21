"""Bake the synchronized replays for offline viewer. No browser simulation."""
from pathlib import Path
import numpy as np
import json
import pandas as pd
from response import configs,events,run_case

def main():
    reference=pd.read_csv('response.csv').query('warm').set_index(['event','config','mode','delay','backup'])
    cases=events()[0]
    store={}
    for e,q in cases.items():
        for idx,config in enumerate(configs()):
            for mode in ('pairf','recover'):
                for delay in (.7,1.1):
                    for backup in [False,True]:
                        s,tr=run_case(q,config,delay,mode,True,backup)
                        original=reference.loc[(e,idx,mode,delay,backup)]
                        assert s['overlap']==original.overlap and np.isclose(s['min_front'],original.min_front,atol=1e-6)
                        values=np.round(tr[['xe','xf','xr','ve','vr','ego_accel','rear_accel','gf','gr']].to_numpy()*1000).astype(int)
                        series=np.diff(values,axis=0,prepend=np.zeros((1,values.shape[1]),dtype=int))
                        def stamp(x):
                            return -1 if not np.isfinite(x) else round(x*10)
                        row=dict(data=series.tolist(),end=stamp(s['log_end']),brake=stamp(s['sent']),aeb=stamp(s['aeb_time']),
                                 overlap=s['pair'])
                        key=f'{e}.{idx}.{mode}.{round(delay*10)}.{int(backup)}'
                        store[key]=row
    print('cases',len(store))
    Path('viewer-data.js').write_text('const cases='+json.dumps(store,separators=(',',':'))+';\n')

if __name__=='__main__':
    main()
