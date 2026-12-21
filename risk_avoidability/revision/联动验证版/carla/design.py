"""Follow-up stress grid. 3 speeds x 4 braking demands x 2 front gaps x 3 tail gaps x 3 delays."""
import itertools,json
from pathlib import Path
X=[]
for v,need,g1,g2,d in itertools.product([9.5,10.0,10.5],[2.,2.25,2.5,2.75],[9.,11.],[9.5,10.75,12.],[(7,15),(10,20),(13,25)]):
    # Demand is the constant deceleration that would stop 2 m before the stationary F.
    # v0 includes the empirical post-warmup scale from a separate development test.
    target=(v*1.025)**2/(2*need)+2.
    X.append([round(target,3),g1,g2,*d,v])
Path("grid.json").write_text(json.dumps({'s%03d'%i:x for i,x in enumerate(X)},indent=2))
