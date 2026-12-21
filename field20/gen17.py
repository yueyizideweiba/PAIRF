from pathlib import Path
s=Path('model15c.py').read_text().replace('def control15','def control17').replace('P=positive(e,a,w,pol)','pass').replace('P=positive(edge[:,:,:,1:],edge[:,:,:1,1:],w,pol)','e=edge[:,:,:,1:];a=e[:,:,:1]')
q=s.index('    k,r=choose15');u=s.index('    k,r=order')
s=s[:q]+'''    from safe17 import rank
    k,r,N,P=rank(F[:,order],valid[:,order],comfort[None,order],c[None,order],np.zeros(n,int),e[:,:,order,:],a,w,pol)
    N=N[:,np.argsort(order)];P=P[:,np.argsort(order)]
'''+s[u:]
Path('model17.py').write_text(s)
s=Path('trial15c.py').read_text().replace('from model15c import *','from model17 import *\nfrom model15c import control15').replace("    n=len(base);","    selector=control17 if pol.startswith('renew17') else control15\n    n=len(base);").replace('k,log=control15','k,log=selector').replace("dest=out/'x15'","dest=out/'x17'")
Path('trial17.py').write_text(s)
