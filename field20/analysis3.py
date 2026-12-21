from risk_eval import *
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from scipy.optimize import linear_sum_assignment
from decision import select as classic
from loop import select as online
def all_data(partial=False):
    tables=[];old=[];p=[]
    for f in paths():
        dst=out/('corrected' if f.parent==site and f.name.startswith('highD') else 'audited')
        if partial and (not (new/(f.name+'.actions.gz')).exists() or not (dst/(f.name+'.csv.gz')).exists()):continue
        x=pd.read_csv(waitfile(new/(f.name+'.actions.gz')))
        y=pd.read_csv(waitfile(dst/(f.name+'.csv.gz')))
        for k in ['e','f','action','new','hit']:np.testing.assert_array_equal(x[k],y[k])
        np.testing.assert_allclose(x.margin,y.margin,atol=.00001)
        for k in ['ds','r','site','road']:x[k]=y[k]
        for path,df in [(new/(f.name+'.cmp'),x),(dst/(f.name+'.stable'),y)]:
            s=pd.read_csv(path)
            assert (s.low+s.high).sum()==0
            assert np.array_equal(s[['e','f']].values,df[['e','f']].values[::20])
            for k in ['stable','peak','glr']:
                if k in s:df[k]=np.repeat(s[k].to_numpy(),20)
        tables.append(x);old.append(y)
        p.append(pd.read_csv(new/(f.name+'.pred.gz')).assign(ds=y.ds[0],r=y.r[0],site=y.site[0]))
    return [pd.concat(z,ignore_index=True) for z in [tables,old,p]]
def choices(y):
    Z={k:y[k].to_numpy().reshape(-1,20) for k in 'road w h g hit new margin'.split()}
    row=y.iloc[::20].reset_index(drop=True)
    use=Z['road'][:,0]
    Z={k:v[use] for k,v in Z.items()}
    row=row[use].reset_index(drop=True)
    w,h,valid=Z['w'],Z['h'],Z['road']
    p,base,a=classic(w,h,valid)
    j=np.arange(len(p))
    action=dict(hold=0*j,brake=classify(w,valid&brake)[-1],single=classify(w,valid&((B==0)|brake))[-1],base=base,
                hard=classify(w,valid&(h<=.02))[-1],tier=a)
    if 'wp' in y:
        wp,hp=[y[k].to_numpy().reshape(-1,20)[use] for k in ['wp','hp']]
        z=np.stack([w,h,wp,hp])
        action['band']=classify((w+wp)*.5,valid)[-1]
        for rule in ['brake','nopair','pair']:
            action['joint'+rule]=online(z,valid,rule)
        action['pair0']=online(np.stack([w,h,w,h]),valid,'pair')
        row['grade']=classify((w+wp)*.5,valid)[2]
    for key in ['hard']+(['jointpair'] if 'wp' in y else []):
        fixed=action[key].copy()
        for _,g in row.groupby(['ds','r']):
            kk=g.index.to_numpy()
            slots=fixed[kk]
            cost=np.where(valid[kk],w[kk],1.e6)[:,slots]
            ix,cols=linear_sum_assignment(cost)
            assert (cost[ix,cols]<2).all()
            fixed[kk[ix]]=slots[cols]
        action['quota'+key]=fixed
    results=[]
    for k,q in action.items():
        ok=Z['hit'][j,q];n=Z['new'][j,q]
        results.append([k,len(ok),sum(q!=0),sum(L[q]!=0),sum(L[q]*B[q]!=0),sum(ok),sum(n),sum(h[j,q]>.02),sum(q!=base),sum(ok&~Z['hit'][j,base]),sum(~ok&Z['hit'][j,base]),sum(Z['margin'][j,q]<=.3)])
        row[k]=q;row[k+'_hit']=ok;row[k+'_new']=n
    return pd.DataFrame(results,columns='rule n edit turn comb hit new H changed loss gain near'.split()),row
def ci(u,v,y,gr):
    size=max(gr)+1
    weights=np.random.default_rng(37).multinomial(size,np.full(size,1/size),size=2000)
    def f(a):
        ix=np.argsort(-a);ends=np.r_[np.diff(a[ix])!=0,True]
        def apw(b):
            obs=b[:,gr[ix]]
            tp=(obs*y[ix]).cumsum(1)[:,ends]
            total=obs.cumsum(1)[:,ends]
            return (np.diff(tp,prepend=0,axis=1)*(tp/np.maximum(total,1))).sum(1)/np.maximum(tp[:,-1],1)
        return np.concatenate([apw(b) for b in np.array_split(weights,50)])
    return np.quantile(f(u)-f(v),[.025,.975])
def replay(partial=False):
    X,Y,P=all_data(partial)
    print(P.groupby(['site','model']).agg({'off0':'sum','off1':'sum','id':'size',**{k:'mean' for k in ['ade0','ade1','fde1','min1']}}))
    summary=[];rows=[];rank=[]
    for split in [False,True]:
        if not (X.site==split).any():continue
        for name,u in [('old',Y),('new',X)]:
            u=u[u.site==split].reset_index(drop=True)
            a=u.iloc[::20]
            print(name,split,len(a),a.hit.sum(),a.duplicated(['ds','r','e','f']).sum())
            for col in ['w','stable','peak','glr']:
                rank.append([split,name,col,ap(a.hit,a[col]),auc(a.hit,a[col]),((a[col]-a.hit.astype(float))**2).mean()])
            tab,detail=choices(u)
            summary.append(tab.assign(site=split,model=name))
            rows.append(detail.assign(model=name))
            if name=='new' and not partial:
                gr=a.groupby(['ds','r']).ngroup().values
                for other in [a.stable,a.peak,a.glr,Y[Y.site==split].iloc[::20].w]:
                    print('AP CI',other.name,ci(a.w.values,other.values,a.hit.values,gr))
                print('phase',detail.grade.value_counts(),flush=True)
                for k in ['base','jointnopair','quotajointpair']:
                    print(k,'changes',(detail.jointpair!=detail[k]).sum(),'gains/losses',sum(detail[k+'_hit']&~detail.jointpair_hit),sum(~detail[k+'_hit']&detail.jointpair_hit))
                    delta=detail.assign(ch=detail.jointpair_new.astype(int)-detail[k+'_new'].astype(int)).groupby(['ds','r']).ch.sum()
                    print('new changes',delta[delta!=0].to_dict())
    r=pd.DataFrame(rank,columns='site model score ap auc brier'.split());t=pd.concat(summary);d=pd.concat(rows)
    print(r.to_string(index=False));print(t.to_string(index=False))
    if not partial:
        for k,v in {'decisions3':d,'actions3':X,'legacy3':Y,'accuracy3':P,'scores3':r,'totals3':t}.items():v.to_csv(out/(k+'.csv.gz'),index=False)
if __name__=='__main__':replay('partial' in sys.argv)
