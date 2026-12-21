"""Compare vehicle identities up to the earlier stopping time. Also report fully observable, initially clear episodes separately."""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import binomtest
V=Path(__file__).parent
D=V/'study/new'
def calc():
  result=[];matched=[];later=[]
  for tag,label,kinds in [('primary','base','merge cutbrake abort cross resume'),('fresh','new','signal timid hesitate'),('fresh','aware','aware'),('fresh','blind','occluded'),('final','restart','restart'),('locked','locked_cross','cross'),('locked','locked_resume','resume'),('locked','locked_restart','restart')]:
    cols=['front','rear','other','FR','FC','RC']
    def get(method):
      folder=(V/'study/nine') if tag=='primary' and method=='protect' else D
      def read(kind):
        src,=folder.glob(f'{tag}_{kind}_*_*_{method}.csv')
        x=pd.read_csv(src).set_index(['kind','case']).sort_index()
        assert np.array_equal(x.index.get_level_values(1),np.arange(len(x)))
        assert (x.policy==method).all() and (x.hit==x[cols].any(axis=1)).all()
        return x
      return pd.concat([read(k) for k in kinds.split()])
    hold=get('hold')
    left=get('solo14')
    right=get('tier')
    end3=np.minimum.reduce([hold.stop,left.stop,right.stop])
    def flags(x):return (x[cols].to_numpy()&(x.stop.to_numpy()<=end3)[:,None])
    ref=flags(hold)
    def paired(n,a,b):
      avoid=int((a&~b).sum());ind=int((b&~a).sum())
      matched.append([label,n,len(a),a.sum(),b.sum(),avoid,ind,binomtest(avoid,avoid+ind).pvalue if avoid+ind else 1])
    for name,mask in [('bg',slice(3,None)),('any',slice(None))]:
      paired(name,*[((flags(x)&~ref)[:,mask]).any(1) for x in [left,right]])
      paired(name+'_strict',*[((flags(x)&(~ref.any(axis=1))[:,None])[:,mask]).any(1) for x in [left,right]])
    for method in ['solo14','nop','protect'] if tag!='locked' else ['solo14','nop','guard14']:
      left=get(method)
      end3=np.minimum.reduce([hold.stop,left.stop,right.stop])
      ref=flags(hold)
      a,b=[((flags(x)&~ref)[:,3:]).any(1) for x in [left,right]]
      paired('paired_'+method,a,b)
      later.append([label,method,int((a&~b).sum()),int((a&~b&right.hit).sum()),int((a&~b&right.bg).sum()),int((b&~a).sum()),int((b&~a&left.hit).sum()),int((b&~a&left.bg).sum())])
    for method in ['solo14','nop','tier']+(['guard14','stress14'] if tag=='locked' else ['protect','resid']):
      a=get(method); assert hold.index.equals(a.index)
      end=np.minimum(a.stop,hold.stop)
      before=hold[cols].to_numpy() & (hold.stop<=end).to_numpy()[:,None]
      after=a[cols].to_numpy() & (a.stop<=end).to_numpy()[:,None]
      introduced=(after&~before); removed=(before&~after)
      assert np.array_equal((after.astype('i')-before.astype('i')),introduced.astype('i')-removed.astype('i'))
      result.append([label,method,len(a),a.hit.sum(),a.ego.sum(),a.bg.sum(),a.success.sum(),(~hold.hit).sum(),(a.bg&~hold.hit).sum(),(a.hit&~hold.hit).sum(),introduced.sum(),removed.sum(),introduced[:,3:].sum(),removed[:,3:].sum(),(a.hit & (hold.stop<a.stop)).sum(),(hold.hit & (a.stop<hold.stop)).sum()])
  pd.DataFrame(later,columns='group method avoided tier_hit tier_bg added other_hit other_bg'.split()).to_csv(D/'later.csv',index=False)
  pd.DataFrame(matched,columns='group metric n solo14 tier avoided induced p'.split()).to_csv(D/'common.csv',index=False)
  stats=pd.DataFrame(result,columns='group method n hit ego bg success clear newbg newhit pairs_added pairs_removed bg_added bg_removed later_policy later_hold'.split())
  stats.to_csv(D/'pairs.csv',index=False)
  print(stats.query("group=='base' or group.str.startswith('locked')",engine="python").to_string(index=False))
if __name__=='__main__':calc()
