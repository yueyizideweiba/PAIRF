from analysis3 import *
def eval_transfer():
    z=pd.read_csv(out/'actions3.csv.gz')
    extra=pd.concat([pd.read_csv(f) for f in sorted(new.glob('*.rep.gz'))],ignore_index=True)
    rows=[]
    for name,x in [('main',z[~z.site]),('held',z[z.site]),('extra',extra)]:
        h=x[x.action==0]
        assert (x.action.values==np.arange(len(x))%20).all()
        x=x.copy()
        x['total']=x.w-h.w.values.repeat(20);x['pos']=x.g.clip(lower=0);x['mixed']=.5*(x.h+x.hp)
        x['bandpos']=.5*(x.g.clip(lower=0)+x.gp.clip(lower=0))
        x=x[x.road & h.road.values.repeat(20) & x.action.ne(0)]
        assert (x.h+1e-5>=x.g).all()
        for key in ['total','w','pos','h','bandpos','mixed']:
            rows.append(dict(split=name,name=key,n=len(x),cases=x.new.sum(),ap=ap(x.new,x[key]),auc=auc(x.new,x[key]),rejected=(x[key]>.02).sum(),miss=((x[key]<=.02)&x.new).sum()))
    r=pd.DataFrame(rows)
    print(r.to_string(index=False));r.to_csv(out/'transfer3.csv',index=False)
if __name__=='__main__':eval_transfer()
