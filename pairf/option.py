"""Isolated hypothesis: a forward car in an adjacent lane can be approached under an explicit braking profile. Do not relax the side/rear veto."""
from pathlib import Path
import json,os,shutil
root=Path(os.environ['ROOT'])/'closed'
base=Path('closed')
p=Path('extra')
if not p.exists():shutil.copytree(base,p)
x=(base/'compact.py').read_text()
old='''                if -BASE < sp-p < BASE + 2. + (.15+.25)*v[0]:
                    clear &= ~overlap'''
new='''                if -BASE < sp-p < BASE + 2. + (.15+.25)*v[0]:
                    # Only re-admit an offset behind a moving, aligned leader
                    # that stays ahead even if the driver does not respond.
                    relax = np.zeros_like(overlap)
                    if sp-p>BASE+2 and v[j]>0 and np.cos(row[2]-axis(self.refs[0],sp)[2])>.98:
                        gap0=sp-p-BASE
                        horizon=np.minimum(t,2.55)
                        # Constant observed speed minus 0.4 m/s, including observed deceleration.
                        vf=max(0.,v[j]-.4)
                        decel=max(0.,-a[j])
                        dur=np.minimum(horizon,vf/max(decel,.001))
                        leader_m=vf*dur-.5*decel*dur**2
                        tau=np.minimum(np.maximum(horizon-lag,0.),v[0]/np.maximum(.001,be))
                        ego_m=v[0]*(np.minimum(horizon,lag)+tau)-.5*be*tau**2
                        dv=np.maximum(0.,v[0]-be*tau-(vf-decel*dur))
                        reserve=gap0+leader_m-ego_m-2.-(.15+.25)*dv
                        relax=(reserve.min((0,1))>=0.)&(b>0)&(neutral[:,:,:,j-1].max((0,1))<=.05)
                    clear &= ~overlap|relax'''
assert x.count(old)==1
(p/'compact.py').write_text(x.replace(old,new))
