from plates4 import *
from experiments.solver.exposure import weights
def calc(c,i,k):
    s=c.data[c.ids.index(i),[0,k]].astype('d')
    z=draws(256);a,b=z.T
    x=s[...,0,None]+s[...,2,None]*a+s[...,3,None]*b
    y=s[...,1,None]+s[...,15,None]*a+s[...,6,None]*b
    sn,cs=s[...,4,None],s[...,5,None]
    q=np.maximum.reduce((abs(x)/s[...,7,None],abs(y)/s[...,8,None],
                    abs(x*cs+y*sn)/s[...,9,None],abs(x*sn-y*cs)/s[...,10,None]))
    tt=np.exp2(-q**2).mean(-1)*s[...,11]
    e=tt.sum(1)@weights(75)
    t=abs(tt[1].sum(0)-tt[0].sum(0)).argmax()
    v=s[0,:,0,11].argmax()
    pos=c.xy[0,0]+(s[0,v,:,:2]@inputs(*zip(*[p[:3] for p in c.parts]))[1][0].T)
    yaw=c.yaw[0,0]+np.arctan2(s[0,v,:,4],s[0,v,:,5])
    if v<8:assert np.max(abs(pos[4::5]-c.pred[i][0][v]))<.0001
    print('E',e,t,(t+1)*.04,'MODE',v,'ego',c.xy[0,[0,k],t],'obj',pos[t], 'obj0',pos[0], 'delta',tt.sum(1)[:,t])
    return e,t,pos,yaw
if __name__=='__main__':
 for key,i,k in [(X,95,9),(T,557,17)]:
    c=current(key);calc(c,i,k)
 import assist4 as l
 for p in ['nopair','pair']:
    x=l.cases('abort',1024,966273).iloc[[479]]
    t,cmd=l.simulate('abort',x,p,18,True)
    print('479',p,cmd[:,2],t[0,[0,25,46,61,85],:,[1]] if False else t[0,[0,25,46,61,85],:,1].round(3))
