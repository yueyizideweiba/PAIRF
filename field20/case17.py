from plates5 import *
for key,ids in [(('rounD',21,680,26226),[10,18])]:
 c=current(key)
 print(key,c.center,list(c.cur),c.ids)
 print(c.tab.iloc[ids].to_string())
 for k in ids:
  print(k,c.xy[0,k,-1],[(i,float(round(gap(c,i,k,0).min(),2)),int(gap(c,i,k,0).argmin())) for i in c.ids])

