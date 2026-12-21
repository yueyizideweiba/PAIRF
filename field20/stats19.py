"""Budget fallback and diagnostic checks. Run from audit files; no simulator needed."""
from analysis5 import dif,root
import json,gzip,pandas as pd,numpy as np
D=root/'x17'
def aggregate():
    rows=[];paired=[]
    groups={'test17':(7,9984),'extra18':(5,7680),'proxy19':(4,4096)}
    modes=('solo','resplain','res','resplainbudget','resbudget')
    for tag,(cnt,n) in groups.items():
        sets={}
        for f in sorted(D.glob(tag+'_*_hold.csv')):
            t=f.stem.split('_')[1]
            h=pd.read_csv(f)
            assert t not in sets
            s={}
            for m in modes:
                p=f.with_name(f.name.replace('_hold.csv','_renew17'+m+'.csv'))
                if not p.exists():break
                a=pd.read_csv(p)
                assert len(a)==int(f.stem.split('_')[3]) and np.all(a.case==np.arange(len(h))) and np.all((a.ego|a.bg)==a.hit)
                assert a.kind.eq(t).all() and a.policy.eq('renew17'+m).all()
                a['new']=a.bg & ~h.hit
                s[m]=a
            if len(s)==len(modes):sets[t]=s
        if len(sets)==cnt:
            sets['all']={m:pd.concat([a[m] for a in sets.values()],ignore_index=True) for m in modes}
            assert len(sets['all']['res'])==n
        for t,s in sets.items():
            for m,a in s.items():
                rows.append([tag,t,m,len(a),*a[['hit','ego','bg','new','success']].sum().tolist()])
                for b in ('solo','resplainbudget','resplain','res'):
                    for x in ('hit','ego','new','success'):
                        paired.append([tag,t,m,b,x,*dif(s[b][x],a[x])])
    out=pd.DataFrame(rows,columns='set scene model n hit ego bg new success'.split())
    print(out[out.scene=='all'].to_string(index=False))
    if sum(out.scene=='all')!=15:return
    out.to_csv(D/'summary19.csv',index=False)
    pd.DataFrame(paired,columns='set scene model reference metric lost gained pp lower upper p'.split()).to_csv(D/'paired19.csv',index=False)
def public():
    rows=[]
    for l in gzip.open(D/'all18.jsonl.gz','rt'):
        j,bg,v=json.loads(l)
        changed=any(any(q[m][2]!=q['ego'][2] for _,q in v[m]['decisions']) for m in ('aligned','remove'))
        if changed:
            file=D/f'fallback_{j}_{bg}.json'
            if not file.exists():print('Pending',j,bg);return
            a=json.loads(file.read_text())
        else:a=v
        for m in ('aligned','remove'):
            x=a[m];y=a['aligned' if m=='remove' else 'remove']
            diff=next(((u,d[m][2],d['ego'][2]) for u,d in x['decisions'] if d[m][2]!=d['ego'][2]),None)
            other=next(((u,d['aligned'][2],d['remove'][2]) for u,d in x['decisions'] if d['aligned'][2]!=d['remove'][2]),None)
            assert other==next(((u,d['aligned'][2],d['remove'][2]) for u,d in y['decisions'] if d['aligned'][2]!=d['remove'][2]),None)
            if other is None:assert all(x[k]==y[k] for k in ('hit','steps','road','goal','events','close'))
            if diff is None:assert all(x[k]==v['ego'][k] for k in ('hit','steps','road','goal','events','close'))
            rows.append([j,bg,m,int(changed),int(diff is not None),int(other is not None),x['hit'],x['road'],x['goal'],len(x['events'])])
    df=pd.DataFrame(rows,columns='j bg method rerun diff_ego diff_P hit road goal events'.split())
    assert len(df)==1348
    print(df.groupby(['bg','method']).sum().to_string())
    df.to_csv(D/'public19.csv',index=False)
if __name__=='__main__':public();aggregate()

