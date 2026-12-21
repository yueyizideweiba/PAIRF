"""Transfer protocol locked to the first 6 recordings of inD location 2, next 2 of each exiD test location."""
from analysis3 import *
import unseen as u
import road_data as rd
from recheck import gate
here=out.parent/'replication';here.mkdir(exist_ok=True)
locations=[('inD',2,j) for j in range(18,24)]+[('exiD',k,r) for k,j in enumerate([41,55,63,75,80],2) for r in [j,j+1]]
assert not {f'{ds}_{r}' for ds,l,r in locations}&{f.name for f in paths()}
def select_raw():
    u.work=here
    net=u.J.PredictorQTP(str(u.ROOT/'full_37.pt'));net.model.to(u.J.device)
    cal=u.J.CF.load(str(u.ROOT/'region.json'))
    for ds,loc,r in locations:
        dest=here/f'{ds}_{r}'
        if not dest.exists():u.run(ds,loc,r,net,cal)
def evaluate():
    stabilize()
    rd.site=here;tabs=[]
    for ds,loc,r in locations:
        f=here/f'{ds}_{r}';dst=new/(f.name+'.rep.gz')
        if not dst.exists():
            waitfile(f)
            rd.build((ds,r,'test'))
            prepare(f)
            checktum(f)
            evalfile(f)
            _,_,sets,log=pickle.loads((new/(f.name+'.pkl')).read_bytes())
            a=pd.read_csv(new/(f.name+'.actions.gz'))
            masks=[]
            for i in range(0,len(sets[1]),32):
                es=[p[0][0] for _,_,p in sets[1][i:i+32]]
                masks.append(road_test(es,poses(es),surface(ds,r))[0])
            a['road']=np.concatenate(masks).ravel()
            vals=pd.read_csv(new/(f.name+'.cmp'))
            for col in ['stable','peak','glr']:a[col]=vals[col].to_numpy().repeat(20)
            a.assign(ds=ds,r=r,site=loc).to_csv(dst,index=False)
        tabs.append(pd.read_csv(dst))
    a=pd.concat(tabs)
    for key,v in [('all',a),*a.groupby('ds')]:
        x=v.iloc[::20]
        print(key,len(x),x.hit.sum(),[ap(x.hit,x[col]) for col in ['w','peak','stable','glr']])
        tab,r=choices(v)
        print(tab.to_string(index=False))
        tab.to_csv(out/f'replicate_{key}.csv',index=False)
        r.to_csv(out/f'replicate_{key}.csv.gz',index=False)
if __name__=='__main__':
    if 'select' in sys.argv:select_raw()
    else:evaluate()
