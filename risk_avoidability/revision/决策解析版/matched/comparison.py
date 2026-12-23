from pilot import *
z=pd.read_csv('crossfit.csv')
def report(name,q):
 ds=[]
 for g,v in d.groupby((d.suite-1)//4):
  m=q.loc[v.index];y=v[m]
  ds.append((len(y),y.saved.sum(),y.bad.sum(),y.good.sum(),y.xnew.sum()))
 print(name,np.array(ds).sum(0),np.array(ds)[:,2]-np.array(ds)[:,3],np.array(ds)[:,1])
report('raw',z.good>z.bad)
for l in [.02,.04,.06,.08,.1,.125,.25,.5]:
 report('margin'+str(l), (z.good>z.bad) |(z.saved*l>z.bad))
 report('max'+str(l), (z.good>z.bad) |((z.saved>z.bad)&(z.bad<l)))
for l in [.01,.02,.05,.1]:
 report('top'+str(l), (z.good>z.bad) | ((z.saved>z.bad)&(z.saved>.1)&(z.bad<l)))
print(pd.crosstab(pd.cut(z.oth,[-1,.01,.05,.1,.2,1.]),pd.cut(z.bad,[-1,.01,.05,.1,.2,1.])))
