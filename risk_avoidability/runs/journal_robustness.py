"""Paired recording bootstrap by dataset and held-out calibration of risk thresholds."""
from journal_style import *
from tools import score_holdout as sh
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(20261214)
N=5000
def weights(n):
    return np.vstack([np.ones((1,n)),rng.multinomial(n,[1/n]*n,size=N)])
rows=[]
def collect(metric,group,model,v):
    lo,hi=np.nanpercentile(v[1:],[2.5,97.5])
    rows.append(dict(metric=metric,dataset=group,method=model,estimate=v[0],lo=lo,hi=hi,valid=int(np.isfinite(v[1:]).sum())))

def predictions():
    d=dict(np.load(ROOT/'forecasts.npz'))
    group=d['ids'][:,0]
    rec=d['ids'][:,2]
    net=['GRU','Transformer','QTP']
    metrics={}
    for m in ['CV','CA']+net:
        traj=d['QTP'][...,1] if m=='QTP' else d[m] if m in net else d[m][:,None]
        err=np.linalg.norm(traj-d['gt'][:,None],axis=-1).mean(-1,dtype=float)
        rank=(d['weights'][:,:8] if m=='QTP' else d[m+'_p']).argmax(-1) if m in net else np.zeros(len(rec),int)
        metrics['ADE',m]=err[np.arange(len(rec)),rank]
        if m in net:metrics['minADE8',m]=err.min(1)
    sums=np.zeros((N+1,len(metrics)));counts=np.zeros(N+1)
    for g in range(4):
        masks=np.stack([(group==g)&(rec==r) for r in np.unique(rec[group==g])])
        w=weights(len(masks))
        sums+=w@(masks@np.array(list(metrics.values())).T)
        counts+=w@masks.sum(1)
    boot=dict(zip(metrics,(sums/counts[:,None]).T))
    for (k,m),v in boot.items():
        collect(k,'All',m,v)
        if m!='QTP':collect(k,'All','QTP - '+m,boot[k,'QTP']-v)

def risk():
    cases=sh.load(['runs/journal/benchmark_3s/*.json'],['runs/benchmark/labels_pred/*.json'],['runs/benchmark/labels_onset/*.json'],3,3)
    assert len(cases)==168 and sum(len(c['y']) for c in cases)==20804
    methods=[('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('ours','本文方法')]
    overall=[];operating=[]
    for ds in dslist:
        cc=[c for c in cases if c['dataset']==ds]
        rid=sorted({c['recording'] for c in cc})
        w=weights(len(rid))
        aucs=[]
        for k,name in methods:
            pos=[];neg=[]
            for r in rid:
                sample=[c for c in cc if c['recording']==r]
                sc=np.concatenate([c['scores'][k] for c in sample])
                y=np.concatenate([c['y'] for c in sample]).astype(bool)
                pos.append(sc[y]);neg.append(np.sort(sc[~y]))
            # Pairwise win counts including 1/2 credit for ties. Reweight whole recordings.
            wins=np.array([[.5*(np.searchsorted(b,p,'left').sum()+np.searchsorted(b,p,'right').sum()) for b in neg] for p in pos])
            denom=(w@list(map(len,pos)))*(w@list(map(len,neg)))
            v=np.divide(np.sum((w@wins)*w,axis=1),denom,out=np.full_like(denom,np.nan),where=denom>0)
            assert abs(v[0]-sh.auc_of(cc,k))<1e-8
            collect('AUC',ds,name,v)
            aucs.append(v)
            tp=fp=tn=fn=0
            for j,r in enumerate(rid):
                # Equivalent to pick_threshold on the other recordings' negatives.
                other=np.sort(np.concatenate([b for i,b in enumerate(neg) if i!=j]))
                bound=other[len(other)-int(.1*len(other))-1]
                nxt=other[other>bound]
                thr=(bound+nxt[0])/2 if len(nxt) else np.nextafter(bound,np.inf)
                tp+=np.sum(pos[j]>=thr);fn+=np.sum(pos[j]<thr)
                fp+=np.sum(neg[j]>=thr);tn+=np.sum(neg[j]<thr)
            operating.append(dict(dataset=ds,method=name,TPR=tp/(tp+fn),FPR=fp/(fp+tn),tp=tp,fn=fn,fp=fp,tn=tn))
        overall.append(aucs)
        collect('AUC',ds,'本文方法 - TTC',aucs[-1]-aucs[0])
    macro=np.mean(overall,axis=0)
    for (k,name),v in zip(methods,macro):
        collect('AUC','Macro',name,v)
        if k!='ours':collect('AUC','Macro','本文方法 - '+name,macro[-1]-v)
    table(operating,'threshold_transfer')
def main():
    predictions();risk()
    df=pd.DataFrame(rows);table(df,'recording_bootstrap')
    fig,ax=plt.subplots(1,2,figsize=(9.3,3.15));fig.subplots_adjust(wspace=.47)
    for i,metric in enumerate(['ADE','AUC']):
        subset=df[(df.metric==metric)&(df.dataset==['All','Macro'][i])&(~df.method.str.contains(' - '))].iloc[::-1]
        b=ax[i]
        for j,(_,r) in enumerate(subset.iterrows()):
            c=red if r.method in ('本文方法','QTP') else blue
            b.hlines(j,r.lo,r.hi,color=c,lw=1.4)
            b.plot([r.lo,r.hi],[j,j],'|',ms=7,color=c)
            b.plot(r.estimate,j,'o',color=c,ms=5)
        b.set_yticks(range(len(subset)),subset.method.tolist());b.invert_yaxis();b.margins(y=.14)
        if i:b.axvline(.5,c=slate,ls='--',lw=.9)
        grid(b,['首选轨迹 ADE / m','四数据集宏平均 AUC'][i],title=['(a) 轨迹预测','(b) 风险识别'][i],axis='x')
    print(df[(df.method=='本文方法 - TTC')|(df.method=='QTP - GRU')].to_string(index=False))
    save(fig,'按录像重采样置信区间')
if __name__=='__main__':main()
