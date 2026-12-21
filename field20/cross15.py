"""Shift the physical conflict line to the road center and vary whether rear driver can brake for the crossing car."""
from pathlib import Path
code=Path(__file__).with_name('trial15c.py').read_text()
code=code.replace("'restart'","'center','mutual'").replace('kind=="restart"','kind in ["center","mutual"]').replace("kind=='center','mutual'","kind in ['center','mutual']")
assert code.count('de=p.cx-x[:,0];dc=y[:,0]-y[:,3]')==1
code=code.replace('de=p.cx-x[:,0];dc=y[:,0]-y[:,3]','de=p.cx-x[:,0];dc=-y[:,3]')
marker='        aa=np.where('
assert code.count(marker)==1
code=code.replace(marker,'''        if kind=='mutual':
            tr=dr/np.maximum(.5,v[:,2]);tc=dc/np.maximum(.4,w[:,3])
            need=(dr>0)&(tr<p.sight)&(dc>-3.2)&(w[:,3]>.4)&(abs(tr-tc)<p.margin)
            react[j,:,0]=np.where(need,np.minimum(react[j,:,0],-np.minimum(p.limit,v[:,2]**2/(2*np.maximum(.3,dr-3.8)))),react[j,:,0])
        aa=np.where(''')
code=code.replace('    return d\ndef job','''    d['sight']=rng.uniform(1.5,3.1,n);d['margin']=rng.uniform(.4,1.2,n)
    return d
def job''')
exec(compile(code,'centerline','exec'))
