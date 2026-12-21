"""Evaluate and diagnose the new field on the frozen spatial probe and observed origins."""
import pickle
from types import SimpleNamespace as NS
from benchmark import tmp,files,out,measure,replay_grid,overlap,inputs,ts
from experiments.solver.exposure import query,weights
from sklearn.metrics import average_precision_score
import pandas as pd
import numpy as np

def recorded(parts,R,g):
    """Same continuous geometry evaluated on true neighbor states, without QTP."""
    result=np.zeros(len(g))
    for e,o,_,gt,_ in parts:
        w,_,l=np.array(e.dimensions)/2
        b,_,a=np.array(o.dimensions)/2
        p=(gt[:,:2]-e.position)@R
        p[:,0]-=np.linalg.norm(e.velocity)*ts
        c,s=(np.stack([np.sin(gt[:,2]),np.cos(gt[:,2])],1)@R).T
        C,S=abs(c),abs(s)
        x=p[:,0]-g[:,:1];y=p[:,1]-g[:,1:2]
        r=np.maximum.reduce([abs(x)/(l+a*C+b*S),abs(y)/(w+a*S+b*C),abs(c*x+s*y)/(a+l*C+w*S),abs(s*x-c*y)/(b+l*S+w*C)])
        result=np.maximum(result,np.exp2(-r*r)@weights(75))
    return result

def main():
    spatial=pd.read_csv(out/'spatial.csv').set_index(['ds','r','e','f'])
    grid=np.stack(np.meshgrid(np.arange(-30,31),np.arange(-12,13)),-1).reshape(-1,2)
    diag=[];real=[]
    for file in sorted(tmp.glob('*_*')):
        ds,r,rows=pickle.loads(file.read_bytes())
        for j in range(0,len(rows),32):
            block=rows[j:j+32]
            p=[u for e,info,parts in block for u in parts]
            es,os,preds,gt,_=zip(*p)
            state,R=inputs(es,os,preds)
            h,E=query(state[:,:1])[:,:,:,0]
            offset=0
            for e,info,parts in block:
                count=len(parts);sl=slice(offset,offset+count)
                obj=parts[0][0];rots=R[offset];offset+=count
                f=info['frame']
                v=np.linalg.norm(obj.velocity)
                vel=np.array([u[1].velocity for u in parts])@rots
                rel=(np.array([u[1].position for u in parts])-obj.position)@rots
                pidx=E[sl,0].argmax()
                a=vel[pidx]
                real.append(dict(ds=ds,r=r,e=e,f=f,n=count,v=v,front=rel[pidx,0],lat=rel[pidx,1],
                        target=info['ids'][pidx],u=a[0],side=a[1],speed=np.linalg.norm(a),
                        moving=sum(np.linalg.norm(vel,axis=1)>1.5),maxlen=max(o.dimensions[2] for _,o,*_ in parts),
                        score=E[sl,0].max(),hard=1-(1-h[sl,0]).prod()))
                if (ds,r,e,f) not in spatial.index:continue
                c=NS(obj=obj,center=np.array(obj.position),ids=info['ids'],cur={i:u[1] for i,u in zip(info['ids'],parts)})
                mask=~overlap(c,rots,grid)
                g=grid[mask]
                y=replay_grid(parts,rots,g)
                target=recorded(parts,rots,g)
                hh,ee=query(state[sl,:1],g)[:,:,0]
                ref=spatial.loc[ds,r,e,f]
                assert len(y)==ref.free and y.sum()==ref.positives
                d=dict(ds=ds,r=r,e=e,f=f,m=len(y),pos=y.sum(),old_ap=ref.path_ap)
                for name,b in [('hard',1-(1-hh).prod(0)),('exposure',ee.max(0))]:
                    ap,rec=measure(y,b) if 0<y.sum()<len(y) else (np.nan,np.nan)
                    d[name+'_ap']=ap;d[name+'_rec']=rec
                    d[name+'_saturated']=int((b>=.95).sum())
                    d[name+'_mae']=abs(b-target).mean()
                    # Exposure captured under a 10% screen, assigning equal weight to ties.
                    k=.1*len(y);cut=np.partition(b,-int(np.ceil(k)))[-int(np.ceil(k))]
                    w=(b>cut)+(b==cut)*(k-(b>cut).sum())/(b==cut).sum()
                    d[name+'_mass']=w@target/target.sum() if target.sum()>1.e-6 else np.nan
                diag.append(d)
        print(ds,r,len(real),len(diag),flush=True)
    d=pd.DataFrame(diag)
    assert len(d)==230 and d.m.sum()==328191 and d.pos.sum()==31408
    d.to_csv(out/'exposure_space.csv',index=False)
    b=pd.DataFrame(real).merge(pd.read_csv(out/'benchmark.csv.gz')[['ds','r','e','f','label','path0','path1','path2','path3','selected']],validate='one_to_one')
    assert len(b)==13125
    b.to_csv(out/'exposure_origin.csv.gz',index=False)
    print('Origin',[(col,average_precision_score(b.label,b[col])) for col in ('path0','hard','score')])
    print(d.groupby(['ds','r']).mean().mean(),d[['hard_saturated','exposure_saturated']].sum())
if __name__=='__main__':main()
