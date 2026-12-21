from pathlib import Path
import numpy as np,pandas as pd,json
out=Path(__file__).parent/'study'
def gap(a,k):
 a=a.copy();a[...,4][a[...,0]<-9000]=0.
 e=a[:,k,None]
 b=a
 dx=b[...,0]-e[...,0];dy=b[...,1]-e[...,1]
 c=abs(np.cos(e[...,4]-b[...,4]));s=abs(np.sin(e[...,4]-b[...,4]))
 def sep(x,y):
  p=np.cos(x[...,4]);q=np.sin(x[...,4])
  return np.maximum(abs(dx*p+dy*q)-.5*(x[...,5]+c*y[...,5]+s*y[...,6]),abs(dx*q-dy*p)-.5*(x[...,6]+c*y[...,6]+s*y[...,5]))
 g=np.maximum(sep(e,b),sep(b,e))
 g[(b[...,0]<-9000)|(b[...,10]>0)|(b[...,5]<=0)|(abs(b[...,7]-e[...,7])>=3.)]=np.inf
 g[:,k]=np.inf
 return g
def episode(j,pol,folder='trace'):
 name=f'{j}_{pol}_idm'
 p=Path(folder)/'log'/name
 data=np.load(p.with_suffix('.npz'));a=data['a'];k=int(data['k'])
 return a,k,gap(a,k),data['info']
def audit():
 rows=[]
 for j in range(32,352):
  if not Path(f'trace/log/{j}_joint_idm.npz').exists():continue
  sets=[]
  for pol in ['field','joint']:
   f=f'{j}_{pol}_idm.json'
   a,b=[json.load(open(p+f)) for p in ('log/','trace/log/')]
   for key in ('hit','goal','out','changed','steps','v','pair'):assert a[key]==b[key],(key,j)
   sets.append(episode(j,pol))
  (a,k,m,t),(b,_,n,u)=sets
  i=min(len(a),len(b));assert np.allclose(a[0,a[0,:,0]>-9000],b[0,b[0,:,0]>-9000]),j
  e=np.linalg.norm(a[:i,k,:2]-b[:i,k,:2],axis=1)
  l=(m[:i]-0.).min();r=n[:i].min()
  ix=t[:,1]!=t[:,2];diff=ix.argmax() if ix.any() else -1
  assert diff<0 or np.allclose(a[diff,a[diff,:,0]>-9000],b[diff,b[diff,:,0]>-9000]),j
  rows.append([j,l,r,diff,e.max(),(m[:i].min(-1)<.5).sum(),(n[:i].min(-1)<.5).sum()])
 d=pd.DataFrame(rows,columns='j before after step delta n0 n1'.split())
 print(len(d), (d.step>=0).sum(),(d.delta>.05).sum(),d.n0.sum(),d.n1.sum())
 print(d.nlargest(6,'delta').round(3))
 d.to_csv(out/'clear4.csv',index=False)
if __name__=='__main__':audit()
