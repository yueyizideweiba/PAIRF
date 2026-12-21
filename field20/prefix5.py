from analysis5 import *
rows=[]
for base,(tag,kinds) in sets.items():
 a=pd.concat([pd.read_csv(root/f'prefix5_{k}.csv') for k in kinds])
 for t in (0,.3,1.,1.5):
    u,v=a.direct<=t,a.guard<=t
    rows.append([base,t,len(a),int(u.sum()),int(v.sum()),*dif(u,v)])
ds=pd.DataFrame(rows,columns='test threshold n direct guard cleared added pp lo hi p'.split())
ds.to_csv(root/'paired_prefix5.csv',index=False)
print(ds[ds.threshold.isin([0,1])].round(4).to_string(index=False))
