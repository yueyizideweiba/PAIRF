"""Diagnostic reproduction on named examples in the original journal tables, not held-out tests."""
from maps import *
items=[('highD',6,908,19105),('exiD',0,148,2232),('rounD',4,433,17931),('rounD',4,531,22182),('rounD',1,157,15583)]
def original(ds,rid,e,f,net,cal):
    k='old'+str(e)
    cases=pd.read_csv('runs/journal/tables/cases.csv')
    sel=cases.query('dataset==@ds and recording==@rid and ego==@e')
    assert f in sel.frame.values
    tr,cur=J.read(ds,rid,range(sel.frame.min()-75,sel.frame.max()+76))
    ids={}
    for j in sel.frame:
        pos=cur[j][e].position
        dist=sorted((math.dist(pos,v.position),i) for i,v in cur[j].items() if i!=e)
        ids[j]=[i for d,i in dist[:5] if d<=60]
    pred=J.predict(net,ds,tr,cur,sorted({(j,i) for j in ids for i in ids[j]+[e]}),cal)
    parts=[(cur[j][e],cur[j][i],pred[j,i]) for j in ids for i in ids[j]]
    it=iter(np.concatenate([batch(*zip(*parts[j:j+128])) for j in range(0,len(parts),128)]))
    series=[]
    for j in ids:
        p=np.stack([next(it) for i in ids[j]],axis=-1)
        z=choose(p)
        series.append(dict(frame=j,ids=ids[j],pair=p.tolist(),selected=z['selected']))
    r=next(u for u in series if u['frame']==f)
    exz,yaw=geometry([cur[f][e]])
    with (cache/(k+'.pkl')).open('wb') as fp:
        pickle.dump(dict(ds=ds,rid=rid,e=e,f=f,tr=tr,cur=cur[f],pred={i:pred[f,i] for i in ids[f]+[e]},ids=ids[f],row=r,series=series,exz=exz[0],yaw=yaw[0]),fp)
    dims[k]=(51,32,0,0)
    print(k,ids[f],cur[f][e].position,flush=True)
    make(k)
if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for arg in items:original(*arg,net,cal)
