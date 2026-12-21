"""Verify held-out physical location IDs against all train/calibration, legacy test and replay files."""
import pandas as pd
from unseen import J,out,sites
from paired_study import files
import json
def run():
    a=pd.read_csv(out/'recheck.csv')
    used=[(s.ds,s.file,'prediction') for s in a.itertuples()]
    for path in files():
        first=json.loads(path.read_text())['cases'][0]
        used.append((first['dataset'],first['recording'],'replay'))
    used.extend((ds,r,'holdout') for ds,m in sites.items() for ids in m.values() for r in ids)
    roots={ds:J.REG.resolve_data_dir(ds,J.C.load_config()) for ds in a.ds.unique()}
    rows=[]
    for ds,r,role in used:
        meta=pd.read_csv(J.REG._pick(roots[ds],int(r),'recordingMeta.csv')).iloc[0]
        rows.append((ds,int(meta.locationId),r,role))
    df=pd.DataFrame(rows,columns='ds loc r role'.split())
    df.to_csv(out/'site_audit.csv',index=False)
    before=set((ds,l) for ds,l,r,role in rows if role!='holdout')
    after=set((ds,l) for ds,l,r,role in rows if role=='holdout')
    assert not before & after and len(after)==7
    print('Prior',sorted(before),'new',sorted(after))
if __name__=='__main__':run()
