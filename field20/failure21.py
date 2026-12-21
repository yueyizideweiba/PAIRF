from explore21 import *
if __name__=='__main__':
 for g in DEST.glob('pilot*solo.csv'):
    if 'orig' in str(g):continue
    a=pd.read_csv(g)
    b=pd.read_csv(str(g).replace('solo','stricttail'))
    j=np.flatnonzero(b.ego&~a.ego)
    if not len(j):continue
    k=a.kind[0];seed=int(g.name.split('_')[2]);mod=unseen17 if k in ('aware','occluded') else trial17
    d=mod.sample(k,len(a),seed).iloc[j]
    print(d.to_string(),b.iloc[j].to_string(),a.iloc[j].to_string())
    for m in ['solo','stricttail']:
        tr,log=configure(mod,{})(k,d,'renew17'+m,save=True)
        print(log.round(5))
