"""Recreate the queries at the *observed* origin, independent of drawn pixel interpolation."""
from plates import *
from experiments.solver.exposure import query
from graphics import roadbranch
def main():
    records=[]
    for key,i in [(T,557),(X,95)]:
        c=get(key)
        k=c.sel if key==X else c.ref
        a=c.data[c.ids.index(i):c.ids.index(i)+1,[0,k]]
        h,ex=query(a,n=128)
        print(key,k,'at origin',ex.ravel(), 'h',h.ravel())
        dat=np.load(m.out/('ex%d.npz'%i))
        j=np.argmin(abs(dat['z']-c.center[1]))
        l=np.argmin(abs(dat['x']-c.center[0]))
        values=dat['ex'][:,j,l]
        print('nearest grid',values)
        records.append([*key,i,k,*ex.ravel(),*values])
    pd.DataFrame(records,columns='ds r ego frame target action E0 Ea grid0 grida'.split()).to_csv(m.out/'origin.csv',index=False)
    for key in [I,D,('inD',13,324,22964),('rounD',12,287,13807),('rounD',21,556,21187)]:
        c=get(key)
        if key==I:
            df,classes,scale=rc.raw('inD',12)
            t=df.loc[5]
            assert t.xCenter.nunique()==t.yCenter.nunique()==1 and t.shape[0]==28172
            print('stationary',len(t),t.iloc[0,:2].values)
    for ds,r,t,i in [('rounD',17,8582,246),('rounD',13,2447,65)]:
        c,x,p,q,ok,gt=roadbranch(ds,r,None,t,i,True)
        df,cl,scale=rc.raw(ds,r)
        o=c.cur[i];v=df.loc[i,t].values
        assert abs(scale-c.ext[1]/c.bg.shape[1])<1e-8
        np.testing.assert_allclose(np.r_[o.position,o.dimensions[0],o.dimensions[2]],v[[0,1,3,4]],atol=1e-7)
        assert abs(np.angle(np.exp(1j*(o.yaw-v[2]))))<1e-7
        print(ds,r,t,i,'candidates',ok.sum(),np.linalg.norm(x[[p.argmax(),q.argmax()]]-gt[4::5],axis=-1).mean(1))
        pd.DataFrame([[ds,r,'',t,i,o.cls,*o.position,o.yaw,o.position[0]/scale,-o.position[1]/scale,*o.dimensions[::2],np.linalg.norm(o.velocity),'','']],columns='dataset recording ego frame id cls X Y yaw column row width length speed phase selection'.split()).to_csv(m.out/f'view_{ds}_{r}_target{i}_{t}.csv',index=False)
if __name__=='__main__':main()
