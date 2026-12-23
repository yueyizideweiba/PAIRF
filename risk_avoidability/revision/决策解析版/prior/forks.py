"""Inspect four changes in the forward cohort. Fork before the first different command."""
from pathlib import Path
import numpy as np,pandas as pd,builtins,copy
import forward27 as fw
fw.init()
s=fw.b.s
dest=Path(__file__).resolve().parent
pairs="EF ER EC FR FC RC".split()
rows=[];actions=[];summary=[]
def instrument(code,file,how,*args,**kwargs):
    if file=='audit25':
        code=code.replace('    for j in range(125):','''    if resume is not None:
        st,history,queue0,react,brake,angular,a,go,moved=copy.deepcopy(resume)
    for j in range(fork if resume is not None else 0,125):
        if j==fork and resume is None:
            snapshots.append(copy.deepcopy((st,history,queue0,react,brake,angular,a,go,moved)))''')
        code=code.replace('        effort+=','''        record(j,st,lead,go,wait,react,aa,a,brake,angular,locals())
        effort+=''')
        code=code.replace('        hit=(contacts','        hit=(contacts')
    return builtins.compile(code,file,how,*args,**kwargs)
s.compile=instrument
def record(j,st,lead,go,wait,react,aa,a,brake,angular,g):
    e,f,r,c=st[0];soft=kind=='softlead'
    we=float(np.clip((2.65-abs(e[1]))/1.60,0.,1.)*(e[0]>r[0])) if soft else float(lead[0]==0)
    q=dict(tick=j,t=j*.04,rear_target_E=we,rear_target_F=1-we,go=int(go[0]),wait=int(wait[0]),release_test=int(g['can_go' if soft else 'pass_first'][0]),past_E=int(e[0]>c[0]+3.8),c_distance=-c[1],e_to_cross=c[0]-e[0],r_to_cross=c[0]-r[0],rear_next=react[j,0,0],cross_next=react[j,0,1],rear_applied=aa[0,0],cross_applied=aa[0,1],brake=a[0],heading=angular[0,j],brake_queue=' '.join(map(str,brake[0,j:j+18].astype(int))),steering_queue=' '.join(f'{x:.6g}' for x in angular[0,j:j+18]))
    buf.append(q)
for kind,num,seed,fork,old,new,expected in [('recheck',558,19368255,0,19,11,(125,101)),('softlead',516,19369777,0,19,11,(106,125)),('softlead',808,19369777,10,0,1,(125,96)),('softlead',1030,19369777,30,0,1,(125,118))]:
    mod,k,env=s.environment(kind,True);d=mod.sample(k,1152,seed).iloc[[num]]
    assert int(d.case.iloc[0])==num
    snapshots=[];env.update(fork=fork,record=record,resume=None,snapshots=snapshots,copy=copy)
    policy=s.closure(True,{})
    def control(obs,poses,valid,pol,hist):
        if mode=='one': pol='renew17pair' if len(hist[0])==41+fork else 'renew17ref'
        return policy(obs,poses,valid,pol,hist)
    env['control17']=control
    for mode in ['ref','pair','one','full']:
        buf=[]
        if mode in ['pair','one']: env['resume']=snapshots[0]
        else:env['resume']=None
        t,l=env['simulate'](k,d,'renew17'+('pair' if mode=='full' else mode),save=True)
        t=t[0]
        gaps=s.trial17.contacts(t);hits=(gaps<=0).any(1);stop=int(hits.argmax()) if hits.any() else 125
        if mode=='ref':
            ref=t;assert stop==expected[0] and l[l[:,1]==fork,2]==old
        if mode=='pair':
            side=t;assert np.array_equal(t[:fork+19],ref[:fork+19]) and stop==expected[1] and l[0,2]==new
        if mode=='full':
            assert np.array_equal(side,t)
            continue
        key=dict(kind=kind,case=num,mode=mode)
        for z in l:
            if z[1]<=stop: actions.append(dict(**key,t=z[1]*.04,apply=(z[1]+18)*.04,choice=z[2],nominal=z[4],cost_r=z[5],cost_a=z[6]))
        for q in buf:
            j=q['tick']
            if j>=stop:break
            rows.append(dict(**key,**q,**dict(zip(pairs,gaps[j+1])),**{v+'_'+u:y for v,p in zip('EFRC',t[j+1]) for u,y in zip(['x','y','vx','vy','angle'],p)}))
        z=pd.DataFrame(buf[:stop-(fork if mode!='ref' else 0)])
        def onset(q):return float(z[q].t.min()) if q.any() else None
        result=dict(**key,fork=fork*.04,lag=.04*round(float(d.lag.iloc[0])/.04),min_gap=gaps[:stop+1].min(),**dict(zip(pairs,gaps[:stop+1].min(0))),first='+'.join(np.array(pairs)[gaps[stop]<=0]) or 'clear',t=.04*stop,ymax=abs(t[:stop+1,0,1]).max(),R_mixed=onset(z.rear_target_E<1),C_start=onset(z.go==1),C_release=onset(z.wait==0),R_braked=onset(z.rear_applied<-.1),E_final=t[stop,0,2],R_final=t[stop,2,2])
        summary.append(result)
for name,l in [('steps',rows),('commands',actions),('forks',summary)]:
    out=pd.DataFrame(l)
    out.to_csv(dest/(name+'.csv'),index=False,float_format='%.10g')
print(out.round(3).to_string(index=False))
