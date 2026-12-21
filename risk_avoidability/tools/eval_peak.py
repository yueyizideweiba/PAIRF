#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge the GPU time-peak shards and evaluate with GSSM as well."""
from __future__ import annotations
import glob, json, os, sys
from collections import defaultdict
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0,ROOT)
import tools.score_holdout as SH

def main():
    # merge peak into the cpool that already carries GSSM
    peak=defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(ROOT,'runs','benchmark','peak','shard_*.json'))):
        d=json.load(open(p,encoding='utf-8'))
        for c in d.get('cases',[]):
            k=(c['dataset'],int(c['recording']),int(c['ego']),int(c['start']))
            for r in c.get('rows',[]):
                peak[k][int(r['frame'])]=float(r['s_peak'])
    src=os.path.join(ROOT,'runs','benchmark','cpool_strong_gssm')
    dst=os.path.join(ROOT,'runs','benchmark','cpool_strong_full')
    os.makedirs(dst,exist_ok=True)
    missing=0
    for p in sorted(glob.glob(os.path.join(src,'*.json'))):
        d=json.load(open(p,encoding='utf-8'))
        for c in d.get('cases',[]):
            k=(c['dataset'],int(c['recording']),int(c['ego']),int(c['start']))
            for r in c.get('rows',[]):
                v=peak.get(k,{}).get(int(r['frame']))
                if v is None: missing+=1
                else: r['s_peak']=v
        json.dump(d,open(os.path.join(dst,os.path.basename(p)),'w',encoding='utf-8'),ensure_ascii=False)
    print('merged peak cases',len(peak),'rows',sum(len(v) for v in peak.values()),'missing',missing)
    SH.ALL=[('ours','Ours'),('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),
            ('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('s_ru','Ru-Prob'),
            ('s_glrc','GLR-C'),('s_gssm','GSSM'),('s_peak','Time-peak')]
    cases=SH.load([os.path.join(dst,'*.json')],
                  [os.path.join(ROOT,'runs','benchmark','labels_pred','*.json')],
                  [os.path.join(ROOT,'runs','benchmark','labels_onset','*.json')],3,3)
    report=[('ours','Ours'),('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),
            ('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('s_ru','Ru-Prob'),
            ('s_glrc','GLR-C'),('s_gssm','GSSM'),('s_peak','Time-peak')]
    per_ds,macro,usable=SH.evaluate(cases,0.10,5.0,report)
    print('n cases',len(cases),'rows',sum(len(c['y']) for c in cases))
    for _,name in report:
        m=macro[name]
        print('%-10s TPR %.3f FPR %.3f AUC %.3f TDCR %.3f TTW %.3f warn %.3f' %
              (name,m['TPR'],m['FPR'],m['AUC'],m['TDCR'],m['TTW'],m['TTW_hit']))
    for ds in usable:
        print(ds,'Ours %.3f/%.3f peak %.3f/%.3f gssm %.3f/%.3f'%(
            per_ds['Ours'][ds]['TPR'],per_ds['Ours'][ds]['AUC'],
            per_ds['Time-peak'][ds]['TPR'],per_ds['Time-peak'][ds]['AUC'],
            per_ds['GSSM'][ds]['TPR'],per_ds['GSSM'][ds]['AUC']))
    boot=SH.bootstrap(cases,0.10,5.0,400,report,seed=20261216)
    for name in ['Time-peak','GSSM']:
        for metric in ('TPR','AUC','TDCR','TTW_hit'):
            d=np.asarray(boot['Ours'][metric])-np.asarray(boot[name][metric])
            lo,hi=np.quantile(d,[0.025,0.975])
            print('Ours-%s %s delta %.4f CI [%.4f, %.4f]'%(name,metric,d.mean(),lo,hi))
    out={'n_cases':len(cases),'macro':macro,'per_dataset':per_ds,
         'std':{name:{k:float(np.std(boot[name][k])) for k in ('TPR','FPR','TTW','TTW_hit','TDCR','AUC')} for _,name in report}}
    json.dump(out,open(os.path.join(ROOT,'runs','benchmark','results_clean_full.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('wrote results_clean_full.json')

if __name__=='__main__': main()
