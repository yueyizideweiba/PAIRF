"""Independent table reconstruction from per-proposal files. No simulator imports."""
import numpy as np,pandas as pd,os
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score as ap
v=Path(os.environ['V'])/'study'
a=pd.read_csv(v/'actions3.csv.gz')
p=pd.read_csv(v/'accuracy3.csv.gz')
print('prediction raw and dedup')
for q in [p,p.drop_duplicates(['model','ds','r','f','id'])]:
 print(q.groupby(['site','model']).agg(n=('id','size'),off0=('off0','mean'),off1=('off1','mean'),ade0=('ade0','mean'),ade1=('ade1','mean'),fde1=('fde1','mean')).round(6))
ext=pd.concat([pd.read_csv(f) for f in sorted((v/'v3').glob('*.rep.gz'))])
A=np.arange(20);b=np.tile(np.arange(4)*2.,5);l=np.repeat([0,1.8,-1.8,3.5,-3.5],4)
mild=(b<=2)&(abs(l)<=1.8);order=np.argsort(b*b+l*l,kind='stable')
def best(ok,cost):return order[np.argmin(np.where(ok,cost,np.inf)[:,order],axis=1)]
def choose(F,c,road,eps=.05):
    safe=(road&mild&(F<=eps)).any(1)
    floor=np.where(road,F,np.inf).min(1)
    ok=road&(~safe[:,None]|mild)&(F<=np.where(floor<=eps,eps,floor+.02)[:,None])
    r=best(ok,c+F)
    r=np.where(F[:,0]<=eps,0,r)
    return r,ok
def audit(q):
 assert (q.action.to_numpy().reshape(-1,20)==A).all()
 s=q.iloc[::20].copy()
 print('AP',len(s),s.hit.sum(),[round(ap(s.hit,s[k]),5) for k in ['w','peak','glr','stable']])
 mask=s.road.values
 s=s[mask].reset_index(drop=True)
 w,h,wp,hp,valid,hit,new=[q[i].values.reshape(-1,20)[mask] for i in ['w','h','wp','hp','road','hit','new']]
 assert (w<=wp+1e-6).all() and (h<=w+1e-6).all() and (hp<=wp+1e-6).all()
 F=(w+wp)/2;H=(h+hp)/2
 cost=.008*((b/6)**2+np.repeat([0,.25,.25,1,1],4))
 r,ok=choose(F,cost,valid)
 i=np.arange(len(s))
 both=best(ok&(F<=F[i,r,None]),F+cost+H)
 loose=best(ok,F+cost+H)
 for z in [both,loose]:z[F[:,0]<=.05]=0
 fixed=both.copy()
 for _,g in s.groupby(['ds','r']):
    kk=g.index.to_numpy()
    slots=both[kk]
    c=np.where(valid[kk],w[kk],1e6)[:,slots]
    a0,j=linear_sum_assignment(c)
    assert (c[a0,j]<2).all()
    fixed[kk[a0]]=slots[j]
 phase=np.select([F[:,0]<=.05,((F<=.05)&valid&mild).any(1),((F<=.05)&valid).any(1)],[0,1,2],3)
 print('grades',np.bincount(phase),np.bincount(phase[hit[i,both]],minlength=4),'changed vs r',(r!=both).sum())
 def easiest(road):
    safe=road&(w<=.05)
    safe &= (~(safe&mild).any(axis=1))[:,None] | mild
    return np.where(safe.any(1),best(safe,np.zeros_like(w)),best(road,w))
 rb,ob=choose(F,cost,valid&(b[None]>=0)&(l==0))
 brake=best(ob,F+cost+H);brake[F[:,0]<=.05]=0
 out=[]
 for name,x in [('hold',0*r),('brake',brake),('min',easiest(valid)),('hard',easiest(valid&(h<=.02))),('loose',loose),('noH',r),('PAIRF',both),('same-count',fixed)]:
    out.append([name,len(s),int(hit[i,x].sum()),int(new[i,x].sum()),int((x!=r).sum())])
 print(out)
 return out
rows=[]
for name,data in zip(['primary','site','extra'],[a[~a.site],a[a.site],ext]):
 rows.extend([[name]+row for row in audit(data)])
pd.DataFrame(rows,columns='group method n hit new changed_vs_noH'.split()).to_csv('replay25.csv',index=False)
