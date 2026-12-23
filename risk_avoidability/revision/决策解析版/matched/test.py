from pilot import *
from sklearn.ensemble import ExtraTreesClassifier as ETC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
Y=pd.DataFrame(dict(saved=d.saved,bad=d.bad,good=d.good,common=d.xother&d.yother,own=d.xego,oth=d.yother,pri=d.xother),dtype=float)
Z=pd.DataFrame(np.zeros(Y.shape),columns=Y.columns)
for tr,te in GroupKFold(5).split(d,groups=(d.suite-1)//4):
 m=ETC(n_estimators=300,min_samples_leaf=6,max_features=.6,n_jobs=4,random_state=879)
 m.fit(d.iloc[tr][features],Y.iloc[tr]); Z.iloc[te]=np.array([p[:,1] for p in m.predict_proba(d.iloc[te][features])]).T
print({k:roc_auc_score(Y[k],Z[k]) for k in Y})
print(pd.DataFrame(m.feature_importances_,index=features).T.round(3).to_string())
def evals(q):
 print(pd.DataFrame(dict(modify=q,save=d.saved&q,nets=(d.ytotal.astype(int)-d.xtotal)*q,bad=d.bad&q,good=d.good&q,new=d.xnew&q)).groupby((d.suite-1)//4).sum().to_string())
for q in [Z.good>Z.bad,Z.own+Z.good>Z.bad,Z.bad<.01,Z.own+Z.good>2*Z.bad,Z.own+Z.good>3*Z.bad, (Z.own+Z.good>2*Z.bad)&(Z.bad<.03), (Z.own+Z.good>Z.bad)&(Z.bad<.015)]:
 evals(q)
Z.to_csv('crossfit.csv',index=False)
