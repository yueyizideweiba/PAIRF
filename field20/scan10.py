from plates5 import *
for ds,r in [('rounD',21),('exiD',79)]:
 _,_,sets,log=pickle.loads((m.out/'v3'/f'{ds}_{r}.pkl').read_bytes())
 tab=pd.read_csv(m.out/'actions3.csv.gz')
 tab=tab[(tab.ds==ds)&(tab.r==r)]
 for e,eg,p in sets[1]:
    f=eg['frame'];g=tab[(tab.e==e)&(tab.f==f)&tab.road]
    if not (g.action.eq(0)&g.hit).any() or not g.new.any():continue
    obj=p[0][0];_,sat=m.transformed(p,m.poses([obj]),np.zeros(len(p),int))
    hi=sat.reshape(-1,2,20)<=0
    for j in [0,1]:
        ids=np.array([o.track_id for _,o,*_ in p])
        names=lambda a:ids[hi[:,j,a]].tolist()
        for a in g[g.new].action:
            if names(0) and names(a) and not set(names(0))&set(names(a)):
                print(ds,r,e,f,j,a,names(0),names(a),ids.tolist(),flush=True)
