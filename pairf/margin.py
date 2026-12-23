"""Test re-admission only when staying behind a braking lead fails the primary cutoff."""
from pathlib import Path
import shutil
d=Path('margin')
if not d.exists():shutil.copytree('extra',d)
src=Path('extra/compact.py').read_text()
a='            clear=feasible.copy()'
b='''            clear=feasible.copy()
            # A moving-gap test does not replace the lane-change veto near
            # cross traffic. It is an escape option behind a braking leader.
            follow_emergency=False
            if self.primary is not None:
                h=1+self.primary
                hd,dy=coord(self.refs[0],*xy[h,:2])
                aligned=np.cos(xy[h,2]-axis(self.refs[0],hd)[2])>.90
                stay=feasible&(dest==0.)
                follow_emergency=(hd>p and abs(dy)<1.6 and aligned and a[h]<-2.75
                                  and stay.any() and ref[stay].min()>.05)'''
assert src.count(a)==1
src=src.replace(a,b).replace('if sp-p>BASE+2','if follow_emergency and sp-p>BASE+2')
(d/'compact.py').write_text(src)
