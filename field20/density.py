from analysis3 import *
def audit():
    d=pd.read_csv(out/'decisions3.csv.gz',low_memory=False).query('model=="new"').reset_index(drop=True)
    # Include every changed action against no pairing, plus all interventions and a 2% unaffected control.
    d=d[(d.jointpair!=d.jointnopair)|(d.jointpair!=0)|(d.index%50==0)].copy()
    runs=[]
    for (ds,r),u in d.groupby(['ds','r']):
        f=new/f'{ds}_{r}.pkl'
        _,_,sets,_=pickle.loads(f.read_bytes());q={(e,t['frame']):(e,t,p) for e,t,p in sets[1]}
        rows=[q[e,j] for e,j in zip(u.e,u.f)]
        valid=pd.read_csv((out/('corrected' if ds=='highD' and r>=58 else 'audited')/f'{ds}_{r}.csv.gz'))
        lookup={(e,j):idx for idx,(e,j) in enumerate(valid[['e','f']].values[::20])}
        ok=valid.road.to_numpy().reshape(-1,20)[[lookup[e,j] for e,j in zip(u.e,u.f)]]
        for n in [512,1024]:
            b=pd.concat([evalbatch(rows[i:i+24],n) for i in range(0,len(rows),24)])
            z=np.stack([b[k].to_numpy().reshape(-1,20) for k in ['w','h','wp','hp']])
            a=online(z,ok,'pair')
            u=u.copy()
            u['a'+str(n)]=a;u['hit'+str(n)]=b.hit.values.reshape(-1,20)[np.arange(len(u)),a]
        runs.append(u)
        print(ds,r,len(u),flush=True)
    x=pd.concat(runs)
    x.to_csv(out/'density.csv.gz',index=False)
    for g in [x,x[x.jointpair!=x.jointnopair]]:
        print(len(g),sum(g.jointpair!=g.a512),sum(g.jointpair!=g.a1024),g[['jointpair_hit','hit512','hit1024']].sum().to_dict())
if __name__=='__main__':audit()
