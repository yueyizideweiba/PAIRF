from pathlib import Path
import numpy as np,pandas as pd,sys,os
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
root=Path(__file__).resolve().parent
def audit(folder,verify):
 sys.path.insert(0,str(root/folder))
 from analyze import read
 h=read(root/folder/'results');u=folder!='matched';first={'matched':49,'uniform':61,'qualify':73,'reserve':73,'release':73,'smooth':73}[folder]
 a=h['hold'];s=h['stop'];f=h['throughFree']
 assert len(a)==24576 and len(h)==(13 if folder=='smooth' else 12 if folder=='release' else 11 if folder=='reserve' else 23 if u else 20) and a.index.is_unique
 for k,z in h.items():
    assert z.index.equals(a.index)
    z['whole']=z.ego|(z.shadow>0);z['near']=z[['minER','minEF','minEC','minRC','minFC','minFR']].min(axis=1)
    assert (z.total==(z.near<=0)).all()
    z['intervened']=z.action>0
    z['passed']=z.passed.astype(bool)
    if k in ('stop','throughFree','soloCheckFree','ego','single','split','slotWide','slotWideFree','hold','through'):continue
    ego=k.lower().startswith('ego') or k=='pairedEgo'
    p,q=(h['ego'],h['soloCheckFree']) if ego else (s,f)
    diff=p.sequence!=q.sequence;fork=z['at']>=0
    assert (fork==diff).all(),(k,(fork!=diff).sum())
    assert np.all(z.loc[~diff,'choice']==-1)
    assert z.choice[fork].isin([1,53] if ego else [15,37]).all()
    if k.startswith("safe") or k in ('oneCycle','discrete'):
        # The modified brake may change both trajectories after the fork.
        for l,r,i in zip(p.sequence[diff],z.sequence[diff],z['at'][diff]):
            assert l[:i//5]==r[:i//5]
        assert (z.sequence[h['dropGate'].choice!=37]==p.sequence[h['dropGate'].choice!=37]).all()
        continue
    for field in ['sequence','mask','stop','minER','minRC','passed','hard','shadow']:
        assert (np.where(z.choice.isin([53,37]),q[field],p[field])==z[field]).all(),(k,field)
    assert all(left[:i//5]==right[:i//5] and left[i//5]!=right[i//5] for left,right,i in zip(p.sequence[diff],q.sequence[diff],z['at'][diff]))
 base=['stop','dropGate','absGate','directDelta','netGate','totalRisk','throughFree','slotWide','gate02','gate10']
 tests=[(b,'pairedGate') for b in base]+[('ego','pairedEgo'),('stop','gate02'),('stop','gate10'),('stop','absGate'),('stop','netGate')]
 if u:tests += [('ego','ego05'),('ego','ego01'),('slotWideFree','pairedGate'),('ego','pairedGate')]
 if u:tests+= [(b,'pairedEgo') for b in ('egoDrop','egoAbs','egoNet','ego01','ego05')]+[('legacy','pairedGate')]
 if folder in ['reserve','release','smooth']:
    tests=[(a,b) for a in ['stop','dropGate','pairedGate','safeAbs','safeNet','safeAny'] for b in ['safeGate']]+[('dropGate',k) for k in ['safeAbs','safeNet','safeAny','pairedGate']]
 if folder in ('release','smooth'):tests+=[('oneCycle','safeGate'),('dropGate','oneCycle')]
 if folder=='smooth':tests+=[('discrete','safeGate'),('dropGate','discrete')]
 rows=[];changes=[];failed=[];timing=[];stats=[];rand=np.random.default_rng(5089)
 group=a.index.get_level_values('suite')
 for i in range(3):
  start=first+4*i;block='ABC'[i]
  for lab,idx in [(block,(group>=start)&(group<start+4))]+[(str(l),group==l) for l in range(start,start+4)]:
    for k,df in h.items():
      z=df[idx]
      rows.append([lab,k,len(z),sum(~a.total[idx]),*[z[c].sum() for c in ['total','ego','other','new','whole','hardbrake','passed','intervened']],sum(z.choice.isin([37,53])),sum(z['at']>=0),z.progress.mean(),z.near.median(),z.near.quantile(.05),z.stop[z.total].mean()*.08])
      if lab==block:
       for t in [50,75,100,113]: timing.append([block,k,t*.08,*[sum((z.stop<=t)&z[c])for c in ['total','ego','other','new']]])
    if lab!=block:continue
    for b,k in tests:
      x,y=h[b][idx],h[k][idx];diff=x.sequence!=y.sequence
      for key in ['total','ego','other','new','whole','passed','hardbrake','intervened']:
        rm=int((x[key]&~y[key]).sum());add=int((~x[key]&y[key]).sum())
        v=np.zeros(20000)
        for l in range(start,start+4):
          old=x.loc[l,key];new=y.loc[l,key]
          neg=sum(old&~new);pos=sum(~old&new)
          r=rand.multinomial(len(old),np.array([neg,pos,len(old)-pos-neg])/len(old),size=len(v))
          v+=r[:,1]-r[:,0]
        changes.append([block,b,k,key,sum(diff),rm,add,add-rm,*np.quantile(v,[.025,.975]),binomtest(add,add+rm).pvalue if add+rm else 1,int((x.ego&y.other).sum()),int((x.other&y.ego).sum())])
      sel=(x['mask']!=y['mask'])|(x.stop!=y.stop)|(x.passed!=y.passed)
      fields='sequence mask stop minRC minER minEC near passed hard'.split()
      out=x.loc[sel,fields].add_prefix('old_').join(y.loc[sel,fields].add_prefix('new_'))
      out['base']=b;out['target']=k;out['hold']=a.loc[out.index,'mask']
      failed.append(out)
    z=h['pairedGate'];fork=idx&(z['at']>=0)
    for tag,score,outcome in [('p',z.p,f.other&~s.other),('b',z.b,~f.other&s.other),('e',z.e,s.ego&~f.ego),('common',z.n,s.other&f.other)]:
     m=outcome[fork];v=score[fork]
     stats.append([block,tag,len(m),sum(m),v.mean(),m.mean(),roc_auc_score(m,v) if len(m.unique())>1 else None,((v-m.astype(float))**2).mean()])
 def save(target,data,names=None):
    s=pd.DataFrame(data,columns=names.split() if names else None).to_csv(index=False,float_format='%.9g')
    p=root/folder/target
    if verify:assert s==p.read_text(),target
    else:p.write_text(s)
 save('totals.csv',rows,'block method n holdClear total ego other new egoWithShadow hard passed intervened switches opportunities progress medianGap p05Gap firstContactSec')
 save('paired.csv',changes,'block ref method key changed removed added delta lo hi p egoToOther otherToEgo')
 import gzip
 p=root/folder/'discordant.csv.gz';blob=pd.concat(failed).reset_index().to_csv(index=False,float_format='%.9g').encode()
 if verify: assert gzip.decompress(p.read_bytes())==blob
 else:p.write_bytes(gzip.compress(blob,mtime=0))
 save('horizon.csv',timing,'block method t total ego other new')
 save('forecast.csv',stats,'block event n count meanScore freq auc brier')
 print(folder,'verified',len(h)*len(a),'records')
 print(pd.read_csv(root/folder/'totals.csv').query("block in ['A','B','C'] and method in ['safeGate','safeNet','safeAbs','safeAny','pairedEgo','ego','pairedGate','stop','dropGate','absGate','netGate','directDelta','totalRisk']").iloc[:,:14].to_string(index=False))
if __name__=='__main__':
 for f in ['matched','uniform','qualify','reserve','release','smooth'] if 'both' in sys.argv else [sys.argv[1]]:audit(f,'--verify' in sys.argv)
