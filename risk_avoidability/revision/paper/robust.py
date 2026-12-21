"""Additional temporal correlation, yaw, and quadrature sensitivity on exactly matched replays."""
from core import *
def run(path,net,cal):
    cases=json.loads(path.read_text())['cases']
    ds,rid=cases[0]['dataset'],cases[0]['recording']
    rows=[(c['ego'],r) for c in cases for r in c['rows'] if r['complete']]
    if not rows:return []
    tr,cur=J.read(ds,rid,{r['frame']+k for e,r in rows for k in (0,20,40,60,75)})
    pred=J.predict(net,ds,tr,cur,sorted({(r['frame'],i) for e,r in rows for i in r['ids']}),cal)
    parts=[]
    for e,r in rows:
        f=r['frame']
        for i in r['ids']:
            future=[(*tr[i][k].position,tr[i][k].yaw) for k in range(f+1,f+76)]
            parts.append((cur[f][e],cur[f][i],pred[f,i],future))
    stats=[]
    for j in range(0,len(parts),128):
        es,os,pr,fut=zip(*parts[j:j+128])
        sat=sat_margin(es,os,fut,np.arange(1,76)/25)<=0
        s,_=inputs(es,os,pr)
        v,_=inputs(es,os,pr,stable=False)
        q=[expand(quadrature(inp,np.zeros((1,2)),n,rotate)[:,:,0]).clip(0,1) for inp,n,rotate in [(s,256,False),(s,1024,False),(s,1024,True),(v,1024,False)]]
        stats.extend(zip(sat,*q))
    it=iter(stats)
    out=[]
    for e,r in rows:
        sat,*pairs=[np.stack(z,-1) for z in zip(*[next(it) for i in r['ids']])]
        for label,x in zip(['base','high','varying','yaw'],pairs):
            result=choose(x)
            a=result['selected'];b=result['unguarded']
            sc=result['risk'][0,0]
            out.append((ds,rid,e,r['frame'],label,a,a!=r['selected'],sc,abs(sc-r['ours']),sat[0,0].any(),sat[:,a].any(),(sat[:,a]>sat[:,0]).any(),sat[:,b].any(),(sat[:,b]>sat[:,0]).any()))
    print(path.name,len(rows),flush=True)
    return out
if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    d=[]
    for p in sorted((cache/'coherent').glob('*.json')):
        dst=cache/('convergence_'+p.stem+'.pkl')
        if '--reuse' in sys.argv and dst.is_file():
            row=pickle.loads(dst.read_bytes())
        else:
            row=run(p,net,cal)
            dst.write_bytes(pickle.dumps(row))
        d.extend(row)
    df=pd.DataFrame(d,columns='ds r e f label a changed score diff actual either new_actor scene scene_new'.split())
    assert len(df)==13125*4
    df.to_csv(cache/'robust.csv.gz',index=False)
    df['loss']=(df.score-df.actual)**2
    s=df.groupby('label').agg(n=('score','size'),changed=('changed','sum'),mean=('score','mean'),mae=('diff','mean'),maxerr=('diff','max'),Brier=('loss','mean'),either=('either','sum'),new_actor=('new_actor','sum'),scene=('scene','sum'),scene_new=('scene_new','sum'))
    print(s.to_string())
    s.to_csv(here/'study/robust.csv')
