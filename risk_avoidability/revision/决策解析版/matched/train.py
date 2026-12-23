from pilot import features,d
import numpy as np, sklearn,sys
from sklearn.ensemble import ExtraTreesClassifier
from pathlib import Path
from hashlib import sha256
X=d[features].to_numpy()
Y=np.array([d.saved,d.bad,d.good,d.yother&d.xother,d.xego,d.yother,d.xother]).T.astype(int)
assert len(Y)==4612 and Y.sum(0).tolist()==[189,135,49,225,189,360,274]
model=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=6,max_features=.6,n_jobs=3,random_state=879)
model.fit(X,Y)
print('Python',sys.version,'sklearn',sklearn.__version__,len(features),features)
nodes=[]
for m in model.estimators_:
 t=m.tree_
 for i in range(t.node_count):
    yy=t.value[i];p=yy[:,1]/yy.sum(1)
    nodes.append([t.feature[i],t.children_left[i]-i,t.children_right[i]-i,t.threshold[i],*p[[0,1,2,3]]])
pred=np.array([x[:,1] for x in model.predict_proba(X)]).T
assert np.allclose(pred[:,5],pred[:,1]+pred[:,3]) and np.allclose(pred[:,6],pred[:,2]+pred[:,3])
np.savetxt('forest.txt',np.array(nodes),fmt=['%d']*3+['%.16g']*5,header=str(len(nodes))+' '+str(len(model.estimators_)),comments='')
np.savetxt('features.check',np.c_[X[::40],pred[::40,:4]],fmt='%.17g')
print('tree nodes',len(nodes))
