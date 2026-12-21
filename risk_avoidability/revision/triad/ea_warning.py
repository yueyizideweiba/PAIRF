from ea_baseline import *
from paired_study import files,J
from multiprocessing import Pool
import json
def run(path):
    cs=json.loads(path.read_text())['cases'];ds=cs[0]['dataset'];r=cs[0]['recording']
    obs=[(c['ego'],v['frame'],v['ids']) for c in cs for v in c['rows']]
    _,cur=J.read(ds,r,{t for _,t,_ in obs})
    return [calc((ds,r,e,t,state(cur[t][e]),[state(cur[t][i]) for i in ids])) for e,t,ids in obs]
if __name__=='__main__':
    with Pool(3) as pool:data=sum(pool.map(run,files()),[])
    p=pd.DataFrame(data,columns='ds r e f pairs EA'.split())
    assert len(p)==20804
    p.to_csv(out/'ea_warning.csv.gz',index=False)
    b=pd.read_csv(out/'ea_all.csv')
    j=b.merge(p,on=['ds','r','e','f'],validate='1:1')
    np.testing.assert_allclose(j.EA_x,j.EA_y)
