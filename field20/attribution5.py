from analysis5 import *
def calculate():
 out=[]; rows=[]
 for label,tag,keys in [('基础','primary','merge cross abort cutbrake resume'),('开发','fresh','hesitate yieldlate'),('独立','blind','timid signal'),('后车横向避让检验','mutual','resume signal hesitate timid yieldlate')]:
    def combine(p):
        z=pd.concat([get(tag,k,p) for k in keys.split()],ignore_index=True)
        assert (z.hit==(z.ego|z.bg)).all() and (z.bg==z[['FR','FC','RC']].any(axis=1)).all()
        return z
    direct,b=combine('node'),combine('guard')
    for p in (['node','pair','sum','guard','guardraw']+(['guardplain','wideguard','guardinc'] if tag!='mutual' else [])):
        a=combine(p);assert a[['case','kind']].equals(b[['case','kind']])
        u=a[['FR','FC','RC']].values;v=b[['FR','FC','RC']].values
        r=(b.rear_brake-a.rear_brake).to_numpy()
        rng=np.random.default_rng(642)
        boot=np.concatenate([r[rng.integers(len(r),size=(100,len(r)))].mean(1) for _ in range(50)])
        out.append([tag,p,len(a),int(a.hit.sum()),int(a.ego.sum()),int(a.bg.sum()),int(a.success.sum()),a.rear_brake.mean(),(~u&v).sum(),(u&~v).sum(),r.mean(),*np.quantile(boot,[.025,.975])])
        for col in ('hit','ego','bg','success'):
            rows.append([tag,p,'guard',col,*dif(a[col],b[col])])
 pd.DataFrame(rows,columns='test a b item cleared added pp lo hi p'.split()).to_csv(root/'tests5.csv',index=False)
 result=pd.DataFrame(out,columns='group policy n hit ego bg success rear added removed delta lo hi'.split())
 print(result.round(4).to_string(index=False));result.to_csv(root/'attribution5.csv',index=False)
if __name__=='__main__':calculate()
