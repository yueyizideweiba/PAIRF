from analysis5 import dif,root
import pandas as pd,numpy as np
D=root/'x17'
def main():
    import ast
    plan=ast.literal_eval(next(l for l in (root.parent/'cohort17.py').read_text().splitlines() if l.startswith('plan='))[5:])
    modes=['hold','solo','previous','plain','resplain','res','absres','resnoguard','resnohard','resnocap','rescover']
    l=[]; rows=[]; contrasts=[]
    for kind,s,n in plan:
        d={}
        for m in modes:
            p=D/f"test17_{kind}_{s}_{n}_{('renew17' if m!='hold' else '')+m}.csv"
            if not p.exists():break
            t=pd.read_csv(p)
            assert len(t)==n and np.all(t.case==np.arange(n)) and (t.hit==(t.bg|t.ego)).all()
            t['new']=t.bg&~d.get('hold',t).hit
            t['failed']=~t.success
            d[m]=t
        if len(d)==len(modes):l.append((kind,d))
    if not l:return
    if len(l)==7:l.append(('combined',{m:pd.concat([d[m] for k,d in l],ignore_index=True) for m in modes}))
    for k,d in l:
        for m,t in d.items():
            rows.append([k,m,len(t),*t[['hit','ego','bg','new','success']].sum().tolist(),t.switched.sum(),t.progress.mean(),t.effort.mean()])
            for b in ['solo','resplain','plain','previous','res']:
                for x in ['hit','ego','bg','new','failed']:
                    contrasts.append([k,m,b,x,*dif(d[b][x],t[x])])
    out=pd.DataFrame(rows,columns='type model n hit ego bg new success switch progress effort'.split())
    out.to_csv(D/'summary_guards.csv',index=False)
    pd.DataFrame(contrasts,columns='type model ref metric improve worsen pp lower upper p'.split()).to_csv(D/'paired_guards.csv',index=False)
    print(out.iloc[:,:8].to_string(index=False))
if __name__=='__main__':main()
