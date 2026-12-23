from execute32 import *
import paired32
from paired32 import rank
def check(q,own,road,goal,edges,active,progress):
 out=rank(q,own,road,goal,edges,active,progress)
 global step
 if step in [0,1,4,8,9,10,11,12,13,14,16,18,20,21,22,23]:
    print('step',step,'observed',out[0],flush=True)
    own_a=np.stack(list(own.values()) or [np.zeros(30)]).max(0).reshape(2,-1)
    tt=np.zeros((2,15))
    for (i,j,t),v in edges.items():
        if i==9 and j==11:tt=np.maximum(tt,v.reshape(2,-1))
    w=np.column_stack([own_a.T,q.reshape(2,-1).T,road.reshape(2,-1).T,goal.reshape(2,-1).T,progress.reshape(2,-1).T,tt.T])
    print(np.round(w[:5],3))
    print('target max',np.round(tt,3))
 step+=1
 return out
step=0
paired32.rank=check
paired32.H=int(sys.argv[1])
trial(14001,'idm','joint')
