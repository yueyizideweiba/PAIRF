"""Within-draw transition study. Build inputs only from the original frozen split."""
from core import *
from curvature import turn
import tempfile
from pathlib import Path
def build(path, net, cal):
    cases=json.loads(path.read_text())['cases']
    ds,rid=cases[0]['dataset'],cases[0]['recording']
    rows=[(c['ego'],r) for c in cases for r in c['rows'] if r['complete']]
    if not rows:return (ds,rid,[])
    tr,cur=J.read(ds,rid,{r['frame']+k for e,r in rows for k in (0,20,40,60,75)})
    pred=J.predict(net,ds,tr,cur,sorted({(r['frame'],i) for e,r in rows for i in r['ids']}),cal)
    frame=[]
    for e,r in rows:
        f=r['frame']
        parts=[]
        for i in r['ids']:
            future=np.array([(*tr[i][k].position,tr[i][k].yaw) for k in range(f+1,f+76)])
            parts.append((cur[f][e],cur[f][i],pred[f,i],future,turn(tr[e],f)))
        frame.append((e,r,parts))
    return ds,rid,frame
def files():
    return sorted((cache/'coherent').glob('*.json'))
tmp=Path(tempfile.gettempdir())/'pairstudy-v1'
if __name__=='__main__' and '--prepare' in sys.argv:
    tmp.mkdir(exist_ok=True)
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for p in files():
        d=build(p,net,cal)
        (tmp/p.stem).write_bytes(pickle.dumps(d,protocol=5))
        print(p.name,len(d[2]),flush=True)

# Holding is identical for all response delays. The first and last entries
# reproduce the two original commands exactly, including their common draws.
fine=np.linspace(.7,1.1,21)
ts=np.arange(1,76)/25
def solve(parts):
    es,os,pr,gt,k=zip(*parts)
    s,_=inputs(es,os,pr)
    speed=np.linalg.norm([x.velocity for x in es],axis=1)
    q=[];h=[]
    for j in range(0,len(fine),4):
        d=fine[j:j+4]
        dist=longitudinal(speed,ts,delays=d)
        b=np.concatenate((dist[:,0,:1],dist[:,:,1:].reshape(len(es),-1,75)),1)
        a=np.repeat(s[:,:1],b.shape[1],axis=1)
        a[...,0]-=(b-b[:,:1])[:,:,None]
        for dest,v in zip((q,h),quadrature(a,[[0,0]],transitions=True)):
            dest.append(v[:,[0,1,2,3]+sum(([0,i,i+1,i+2] for i in range(4,len(b[0]),3)),[]),0].reshape(len(es),len(d),4))
    sat=sat_margin(es,os,gt,ts,delays=fine)<=0
    return np.concatenate(q,axis=1).clip(0,1),np.concatenate(h,axis=1).clip(0,1),sat
def measure(ds,rid,rows):
    parts=[p for e,r,pp in rows for p in pp]
    outs=[]
    for j in range(0,len(parts),48):
        outs.extend(zip(*solve(parts[j:j+48])))
    it=iter(outs)
    pairs=[]; actions=[]
    for e,r,pp in rows:
        f=r['frame']
        x,h,sat=[np.stack(v,-1) for v in zip(*(next(it) for i in pp))]
        # Match endpoint estimates to the original unmodified implementation.
        assert np.abs(x[[0,-1]]-r['pair']).max()<2.e-5
        x=x.astype(float); h=h.astype(float)
        for n,ix in [(2,[0,-1]),(21,slice(None))]:
            xx,hh=x[ix],h[ix]
            net=choose(xx); event=choose(xx,added=hh)
            if n==2:assert net['selected']==r['selected']
            for rule,a in [('scene',net['unguarded']),('net',net['selected']),('event',event['selected'])]:
                S=sat[ix,a]
                L=sat[:,a]
                actions.append((ds,rid,e,f,n,rule,a,S.any(),(S>sat[ix,0]).any(),L.any(),(L>sat[:,0]).any(),
                    net['transfer'][a],event['transfer'][a],net['risk'][:,a].max(),h[:,a].max(),
                    (x[:,a]-x[:,0]).max(),(1-(1-x[:,a]).prod(1)).max()))
        for a in (1,2,3):
            for d in (0,-1):
                for j,i in enumerate(r['ids']):
                    g=x[d,a,j]-x[d,0,j]
                    if h[d,a,j]>.02 and g<=.02:
                        pairs.append((ds,rid,e,f,i,a,fine[d],x[d,0,j],x[d,a,j],g,h[d,a,j],h[d,a,j]-g,sat[d,0,j],sat[d,a,j]))
    print(ds,rid,len(rows),len(pairs),flush=True)
    return actions,pairs
if __name__=='__main__' and '--measure' in sys.argv:
    acts=[];pairs=[]
    for p in files():
        ds,rid,rows=pickle.loads((tmp/p.stem).read_bytes())
        a,b=measure(ds,rid,rows)
        acts.extend(a);pairs.extend(b)
    df=pd.DataFrame(acts,columns='ds r e f n rule a contact new full_contact full_new G H W H21 G21 W21'.split())
    assert len(df)==6*13125
    df.to_csv(here/'study/delays.csv.gz',index=False)
    pd.DataFrame(pairs,columns='ds r e f object a delay base after G H B base_hit after_hit'.split()).to_csv(here/'study/cancellation.csv',index=False)
    print(df.assign(brake=df.a>0,masked=(df.H>.02)&(df.G<=.02)).groupby(['n','rule'])[['brake','contact','new','full_contact','full_new','masked']].sum())
