from updated import *
from loop import select as policy
from risk_eval import evalbatch
from scenes import X,T,D
def lookup(key):
    ds,r,e,t=key
    _,_,sets,log=pickle.loads((new/f'{ds}_{r}.pkl').read_bytes())
    return [[u for u in s if u[0]==e and u[1]['frame']==t] for s in sets],log
def detail(key):
    sets,log=lookup(key);p=sets[1][0][2]
    d=evalbatch(sets[1],256)
    o=p[0][0];pose=poses([o]);a=surface(key[0],key[1]);k=road_test([o],pose,a)[0]
    v=np.stack([d[x].to_numpy()[None] for x in ['w','h','wp','hp']])
    f=(v[0]+v[2])/2;d['F']=f[0];d['H']=(v[1]+v[3])[0]/2
    print(key, [x[1].track_id for x in p],classify(f,k),[policy(v,k,j)[0] for j in ['nopair','pair','brake']])
    print(d.loc[k[0],['action','hit','new','w','h','F','H']].round(4).to_string(index=False))
    q,sat=transformed(p,pose,np.zeros(len(p),int))
    print(sat.reshape(-1,2,20).min((1,2)))
    for i,(_,ob,*_) in enumerate(p):
        if ob.track_id not in [557,555,95,65]:continue
        for l in (0,.3):
            r,h=[x[0,:,0] for x in quadrature(q[i:i+1],[[0,0]],256,transitions=True)]
            print(ob.track_id,l,'r',r[[0,21,23,29,37]],'h',h[[0,21,23,29,37]])
            q[i,...,7:11]+=.3;q[i,...,12:15]+=.3
if __name__=='__main__':
    for key in [T,X,D,('rounD',21,556,21187)]:detail(key)
    for f in paths():
        if f.name not in ['rounD_12','rounD_13','rounD_17','rounD_21','inD_13','inD_15']:continue
        d=pd.read_csv(new/(f.name+'.pred.gz'))
        u=lambda k:d[d.model==k].set_index(['e','f','id'])
        a=u('map');b=u('blind')
        ids=(b.off0==1)&(a.ade0<.65)&(a.off0==0)
        print(f.name,a[ids][['ade0','valid']].assign(blind=b.ade0).sort_values('blind',ascending=False).head(3))
