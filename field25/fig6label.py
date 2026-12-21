from pathlib import Path
import os
p=Path(os.environ['D'])/'real/fig6.py'
s=p.read_text()
if 'shift6=' not in s:
    s=s.replace("  title(fig,x0+w*.5,.944,desc)","""  normal=np.array([-v[1],v[0]])/np.linalg.norm(v)
  shift6=abs((xy[1,i,-1]-p[434][0]) @ normal)
  print('terminal lateral shift',i,shift6)
  title(fig,x0+w*.5,.944,desc+f'　横移 {shift6:.2f} m')""")
    p.write_text(s)
