"""Ablation with identical predictions and initial conditions. Numerical and set-inclusion checks."""
from maps import *
def table():
    out=[]
    for k in dims:
        c=data(k)
        row=pickle.load((cache/(k+'.pkl')).open('rb'))['row']
        calc=lambda q:1-np.prod(1-q[:,0])
        values=[calc(np.asarray(row['pair'])[0].T)]
        for steps,stable,rect,n in [(15,False,True,256),(15,False,False,256),(15,True,False,256),(75,True,False,256),(75,True,False,1024)]:
            s,R=config(c,steps=steps,stable=stable)
            if rect:q=ref(s,n=n,rectangle=rect)[1][...,-1]
            else:q=quadrature(s,np.zeros((1,2)),n)[:,:,0]
            values.append(calc(q))
            if steps==75 and n==256:
                for g in [(0.,0.),(-3.,2.),(4.,1.)]:
                    single=ref(s,g=g)[1]
                    assert np.all(np.diff(single,axis=-1)>=-1e-7)
                    y=quadrature(s,np.array([g]),n)[:,:,0]
                    np.testing.assert_allclose(single[...,-1],y,atol=1e-6)
                p=expand(q).transpose(1,2,0)
                r=choose(p)
                print(k,c.ids,'action',2*r['selected'],'W',r['risk'].max(0),'G',r['transfer'])
                print(p.max(0).T.round(5))
                t=np.load(cache/('field_'+k+'.npz'))
                v=t['scores'].reshape(6,-1);mask=t['mask'].ravel()
                assert np.allclose(v[:,np.argmin(((t['x']-c.center[0])**2+(t['z'][:,None]-c.center[1])**2).ravel())],t['raw'])
                np.testing.assert_allclose(t['raw'][1],r['risk'].max(0)[0],atol=1e-6)
                assert np.all((v[3]<=v[2])&(v[2]<=v[1])&(v[3]<=v[4])&(v[4]<=v[1]))
        out.append([k,*values,*t['raw'][2:],mask.mean(),*(v[:,~mask]>.5).mean(1)])
    d=pd.DataFrame(out,columns='case block shared_box shared_SAT stable dense dense1024 Ac Ae Ag delta mask O50 R50 C50 E50 G50 gain50'.split())
    print(d.round(5).to_string())
    d.to_csv(here/'audit.csv',index=False)
if __name__=='__main__':table()
