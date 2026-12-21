from pathlib import Path
import json,pandas as pd,numpy as np
D=Path(__file__).parent/'study/x17'
def losses():
    rows=[]
    for p in sorted((D/'paired').glob('*.json')):
        j=json.loads(p.read_text());assert len(j['history'])==48 and j['best']==min(j['history'],key=lambda x:x['score'])
        assert j['train']==176000 and j['val']==17600
        rows.append(dict(seed=j['seed'],variant=j['variant'],**j['best'],**dict(zip(('anchor','width','rank','miss'),j['weights']))))
    df=pd.DataFrame(rows)
    assert df.groupby('variant').seed.nunique().eq(3).all() and len(df)==30
    df.to_csv(D/'loss_results.csv',index=False)
    a=df.groupby('variant')[['minADE','topADE','Q','coverage','CE','missBCE','brier']].agg(['mean','std'])
    a.to_csv(D/'loss_stats.csv')
    return df
if __name__=='__main__':
    df=losses()
    print(df.groupby('variant')[['minADE','topADE','Q','coverage','CE','missBCE','brier']].mean().round(5))

