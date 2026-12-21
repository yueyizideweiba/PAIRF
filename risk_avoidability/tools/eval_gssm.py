#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate the released GSSM-current proxy scores on the 168-window benchmark."""
from __future__ import annotations
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import tools.score_holdout as SH

SH.ALL = [('ours','Ours'),('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),
          ('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('s_ru','Ru-Prob'),
          ('s_glrc','GLR-C'),('s_gssm','GSSM')]
cases = SH.load([os.path.join(ROOT,'runs','benchmark','cpool_strong_gssm','*.json')],
                [os.path.join(ROOT,'runs','benchmark','labels_pred','*.json')],
                [os.path.join(ROOT,'runs','benchmark','labels_onset','*.json')],3,3)
report = [('ours','Ours'),('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),
          ('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('s_ru','Ru-Prob'),
          ('s_glrc','GLR-C'),('s_gssm','GSSM')]
per_ds, macro, usable = SH.evaluate(cases, 0.10, 5.0, report)
print('n cases', len(cases), 'rows', sum(len(c['y']) for c in cases))
for _, name in report:
    m=macro[name]
    print('%-10s TPR %.3f FPR %.3f AUC %.3f TDCR %.3f TTW %.3f warn %.3f' %
          (name,m['TPR'],m['FPR'],m['AUC'],m['TDCR'],m['TTW'],m['TTW_hit']))
print('\nper-dataset TPR/AUC Ours vs GSSM:')
for ds in usable:
    print(ds, 'Ours', round(per_ds['Ours'][ds]['TPR'],3), round(per_ds['Ours'][ds]['AUC'],3),
          'GSSM', round(per_ds['GSSM'][ds]['TPR'],3), round(per_ds['GSSM'][ds]['AUC'],3))
boot=SH.bootstrap(cases,0.10,5.0,400,report,seed=20261216)
for metric in ('TPR','AUC','TDCR','TTW_hit'):
    d=np.asarray(boot['Ours'][metric])-np.asarray(boot['GSSM'][metric])
    lo,hi=np.quantile(d,[0.025,0.975])
    print('Ours-GSSM',metric,'delta',round(float(d.mean()),4),'CI',[round(float(lo),4),round(float(hi),4)])
out={'n_cases':len(cases),'macro':macro,'per_dataset':per_ds,
     'std':{name:{k:float(np.std(boot[name][k])) for k in ('TPR','FPR','TTW','TTW_hit','TDCR','AUC')} for _,name in report}}
json.dump(out,open(os.path.join(ROOT,'runs','benchmark','results_clean_gssm.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('wrote results_clean_gssm.json')
