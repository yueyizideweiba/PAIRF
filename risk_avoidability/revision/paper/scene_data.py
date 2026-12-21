"""Regenerate vehicle states for matched plates separately from statistical evaluation."""
from art import *
from paired_study import tmp
from unseen import work
from external_field import basis
from benchmark import replay_grid,overlap
from experiments.solver.path_contact import inputs,quadrature
from types import SimpleNamespace as S

# Widths in metres. Local Y points down for the original highD coordinates.
frames=[('inD',17.,0.,-3.),('rounD',26.,5.,11.),('highD',27.,2.,0.),('exiD',27.,12.,0.)]
def from_case(ds,r,e,f,folder=tmp):
    _,_,rows=pickle.loads((folder/f'{ds}_{r}').read_bytes())
    entry=next(v for u,v,parts in rows if u==e and v['frame']==f)
    parts=next(parts for u,v,parts in rows if u==e and v['frame']==f)
    obj=parts[0][0]
    ids=entry['ids']
    cur={e:obj};pred={};tr={}
    for i,(_,o,q,gt,_) in zip(ids,parts):
        cur[i]=o;pred[i]=q
        tr[i]={f:o,**{f+j+1:S(position=s[:2],yaw=s[2]) for j,s in enumerate(gt)}}
    path=next(Path('highD_inD_exiD_rounD/'+ds+'-dataset').rglob('%02d_recordingMeta.csv'%r)).parent
    bg,ext=BG.load(ds,r,str(path))
    return S(ds=ds,rid=r,e=e,f=f,obj=obj,ids=ids,cur=cur,pred=pred,tr=tr,center=np.array(obj.position),
             bg=bg,ext=ext,p=ids[0],row=entry,field={})

@lru_cache(8)
def view(name):
    return from_case('highD',22,372,7041) if name=='highD' else data(name)

def prepare():
    from external_learned import grid,load
    from external_field import drift
    from sklearn.metrics import average_precision_score as ap
    model=load('SafeBaseline');rows=[]
    for name,hx,dx,dy in frames:
        c=view(name)
        x=np.arange(-hx,hx+.1,.25)+c.center[0]+dx
        z=np.arange(-hx,hx+.1,.25)+c.center[1]+dy
        pts=(np.stack(np.meshgrid(x,z),-1).reshape(-1,2)-c.center)
        R=basis(c.obj);g=pts@R
        es=[c.obj]*len(c.ids)
        os=[c.cur[i] for i in c.ids];pred=[c.pred[i] for i in c.ids]
        truth=[np.array([[*c.tr[i][j].position,c.tr[i][j].yaw] for j in range(c.f+1,c.f+76)]) for i in c.ids]
        parts=list(zip(es,os,pred,truth,[None]*len(es)))
        # Replay has no scores, learned forecasts or threshold inputs.
        y=replay_grid(parts,R,g)
        mask=overlap(c,R,g)
        dr=drift(c.obj,os,g)
        gs=grid(model,c.obj,os,g,c.ds=='highD')
        s,B=inputs(es,os,pred)
        np.testing.assert_allclose(R,B[0],atol=1.e-6)
        risk=1-(1-quadrature(s[:,:1],g)[:,0].clip(0,1)).prod(0)
        k=np.linalg.norm(g,axis=1).argmin()
        assert not mask[k] and np.linalg.norm(g[k])<1e-6
        if name!='highD':np.testing.assert_allclose(risk[k],c.field['raw'][1],atol=1e-5)
        scores=np.array([dr,gs,risk])
        assert np.isfinite(scores).all()
        np.savez_compressed(home/'cache'/('plates_'+name+'.npz'),x=x,z=z,scores=scores.reshape(3,len(z),len(x)),
                        mask=mask.reshape(len(z),len(x)),truth=y.reshape(len(z),len(x)))
        group=(y[~mask].astype(int)*2+(risk[~mask]>=.5).astype(int))
        counts=np.bincount(group,minlength=4)
        rows.append([c.ds,c.rid,c.e,c.f,len(g),mask.sum(),*counts,*scores[:,k]])
        print('Plate',rows[-1],flush=True)
    pd.DataFrame(rows,columns='ds r e f grid overlap tn fp fn tp drift gssm pairf'.split()).to_csv(home/'study/plate_audit.csv',index=False)
if __name__=='__main__':prepare()
