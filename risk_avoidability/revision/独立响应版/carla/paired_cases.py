"""Four previously undriven combinations of arrival offsets and initial gaps."""
import json
from pathlib import Path
specs={}
for i in range(4):
    s=json.loads(Path('test.json').read_text())['left'+str(1+i%2)]
    s['steps']=540
    p=s['poses']
    p[0][1]+=[-1.,-2.,-1.5,1.25][i]
    p[1][1]+=[.25,-1.,.4,-1.5][i]
    p[3][1]+=[-2.,1.6,-3.,-1.4][i]
    p[4][1]+=[-2.,-1.4,1.4,2.1][i]
    p[5][1]+=[.3,-2.5,1.7,2.4][i]
    p[6][1]=-54.+i
    s['delay'][4],s['delay'][5]=[(9,8),(7,12),(10,10),(6,9)][i]
    specs['independent'+str(i)]=s
Path('joint.json').write_text(json.dumps(specs,indent=2))
