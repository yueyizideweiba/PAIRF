import study25 as s, numpy as np,pandas as pd
for kind in s.SHIFT+s.NEW:
 j=(s.BASE+s.SHIFT+s.NEW).index(kind)
 m,k,e=s.environment(kind,True)
 q=pd.read_csv(s.output/f'new_{kind}.csv.gz')
 l=q[q['mode']=='legacy'].set_index('case')
 b=q[q['mode']=='ref'].set_index('case')
 ids=l.index[(l.hit!=b.hit)|(l.ego!=b.ego)]
 d=m.sample(k,768,6854219+121*j).iloc[ids]
 if not len(d):continue
 e['control17']=s.closure(True,{})
 x,L=e['simulate'](k,d,'renew17legacy',save=True)
 for i,id in enumerate(ids):
    row=L[(L[:,0]==i)&(L[:,2]!=L[:,3])][0]
    print(kind,id,'first',row[1:7].round(4),'hit' if l.hit[id] else 'save',np.array(['E-F','E-R','E-C','F-R','F-C','R-C'])[l.loc[id,['front','rear','other','FR','FC','RC']].values.astype(bool)])
    print('gap/speed/closure:', np.round([x[i,0,0,0]-x[i,0,2,0]-4.6,x[i,0,0,2],x[i,0,2,2]-x[i,0,0,2]],3))
