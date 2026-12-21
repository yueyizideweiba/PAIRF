from analysis5 import *
s=pd.read_csv(root/'gate5.csv')
rows=[]
for site,t in s.groupby('site'):
    for model,u in t.groupby('net'):
        z=t[t.net=='base'].reset_index(drop=True);u=u.reset_index(drop=True)
        assert z[['ds','recording','n']].equals(u[['ds','recording','n']])
        take=np.random.default_rng(327).integers(len(u),size=(10000,len(u)))
        error=(u.sumADE-z.sumADE).values
        d=error[take].sum(1)/u.n.values[take].sum(1)
        rows.append([site,model,len(u),u.n.sum(),u.raw_off.sum(),u.off.sum(),u.sumADE.sum()/u.n.sum(),u.sumFDE.sum()/u.n.sum(),u.sumMinADE.sum()/u.n.sum(),(error<0).sum(),error.sum()/u.n.sum(),*np.quantile(d,[.025,.975])])
results=pd.DataFrame(rows,columns='site model records n raw_off off ADE FDE all8_minADE improved_records dADE lo hi'.split())
results.to_csv(root/'gated_summary5.csv',index=False)
print(results.round(5).to_string(index=False))
