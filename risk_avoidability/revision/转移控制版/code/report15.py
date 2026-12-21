from pathlib import Path
import pandas as pd,numpy as np,itertools,json,sys
from analysis5 import dif
root=Path(__file__).parent/'study'
D=root/'x15';old=root/'new'
C='renewfreebgtailexchange'
pol=dict(hold='hold',old='tier',solo='renewfreesolo',fixed='renewfreebgtail',off=C+'zero',full=C)
groups={'center':('shifted',['center'],1536),'mutual':('shifted',['mutual'],1536),'test':('test15',['restart'],3072),'base':('primary',['merge','cross','cutbrake','abort','resume'],5120),'timing':('fresh',['signal','timid','hesitate'],1536),'unaware':('fresh',['occluded'],1024),'aware':('fresh',['aware'],1024),'prior':('final',['restart'],768),'stress':('blind15',['restart'],3072),'mild':('mild15',['restart'],768),'pilot':('confirm',['restart'],3072)}
def dataset(g,m):
    lab,types,n=groups[g]
    parts=[]
    for kind in types:
        policy=pol.get(m,m)
        if lab=='primary' and kind not in ['cross','resume'] and m=='solo':policy='solo14'
        folder=old if policy in ('hold','tier','solo14') and lab in ('primary','fresh','final') else D
        files=sorted(folder.glob(f'{lab}_{kind}_*_*_{policy}.csv'))
        if len(files)!=(4 if lab in ('test15','blind15','confirm') else 2 if lab=='shifted' else 1):raise FileNotFoundError((g,m,kind,policy))
        for path in files:
            d=pd.read_csv(path);sd,sz=map(int,path.stem.split('_')[2:4])
            assert len(d)==sz and np.array_equal(d.case,range(len(d))) and d.kind.eq(kind).all() and d.policy.eq(policy).all()
            d['seed']=sd
            assert (d.hit==(d.ego|d.bg)).all() and (d.bg==(d.FR|d.FC|d.RC)).all()
            parts.append(d)
    q=pd.concat(parts,ignore_index=True)
    assert len(q)==n and not q.duplicated(['kind','case','seed']).any()
    return q
def compute(partial=False):
    stats=[];tests=[];examples=[]
    for g in groups:
        bag={}
        for key in (list(pol) if g!='pilot' else ['hold','old','solo','renewfreezero','fixed','renewfreebg','renewfreebgtailreset']):
            if key=='fixed' and g in ('test','center','mutual'):continue
            try:d=dataset(g,key)
            except FileNotFoundError:
                if partial:continue
                raise
            if key=='hold':h=d
            if 'hold' not in bag and key!='hold':continue
            assert h[['seed','kind','case']].equals(d[['seed','kind','case']])
            d['induced']=~h.hit&d.bg
            d['anynew']=~h.hit&d.hit
            d['induced_ego']=~h.hit&d.ego
            bag[key]=d
            rec=dict(group=g,policy=key,n=len(d),clear=int((~h.hit).sum()),**{k:int(d[k].sum()) for k in ['hit','ego','bg','induced','anynew','induced_ego','success','steer','RC','FR','FC']},progress=d.progress.mean(),effort=d.effort.mean(),changed=int((d.changed>0).sum()))
            stats.append(rec)
        target='full' if g!='pilot' else 'fixed'
        if target not in bag:continue
        a=bag[target]
        for m,b in bag.items():
            if m==target:continue
            for var in ['hit','ego','bg','induced','anynew','induced_ego','success']:
                q=~h.hit if var in ['induced','anynew','induced_ego'] else h.hit|~h.hit
                x=b[var][q];y=a[var][q]
                tests.append([g,m,target,var,int(q.sum()),int(x.sum()),int(y.sum()),*dif(x,y)])
            if m=='off':
                for i in np.flatnonzero(a.hit!=b.hit):
                    examples.append([g,i,int(h.seed[i]),int(h.case[i]),h.kind[i],int(h.hit[i]),int(b.bg[i]),int(a.bg[i]),int(b.hit[i]),int(a.hit[i]),int(b.stop[i]),int(a.stop[i])])
    s=pd.DataFrame(stats)
    e=pd.DataFrame(tests,columns='group ref full metric n before after avoided added pp low high p'.split())
    s.to_csv(D/'primary.csv',index=False);e.to_csv(D/'contrasts.csv',index=False)
    pd.DataFrame(examples,columns='group i seed case kind holdhit offbg fullbg offhit fullhit offstop fullstop'.split()).to_csv(D/'changes.csv',index=False)
    print(s[['group','policy','hit','ego','bg','induced','anynew','success']].to_string(index=False))
    return s,e
if __name__=='__main__':compute('partial' in sys.argv)

