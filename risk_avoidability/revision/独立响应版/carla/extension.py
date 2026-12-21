"""Secondary prospectively-fixed comparisons for short initial headways and asynchronous arrivals."""
import json,sys
from pathlib import Path
from copy import deepcopy
src=json.load(open('test.json'))
rows={}
for case in ['left','merge']:
    for k in range(4):
        a=deepcopy(src[case+str(k%2+1)])
        a['steps']=420
        p=a['poses'];gR=(8.4,7.1,9.4,8.8)[k];gT=(8.6,9.3,8.1,9.7)[k]
        p[1][1]=round(p[0][1]-4.79178-gR,4)
        p[2][1]=round(p[1][1]-4.79178-gT,4)
        p[1][2]=p[0][2]+(.5,.7,.3,.9)[k]
        p[2][2]=p[1][2]+(.3,-.2,.5,.15)[k]
        p[3][1]+=(-4.,-3.,2.,-1.)[k]
        p[4][1]+=(-6.,-3.,4.,2.)[k] if case=='left' else (13.,9.,19.,25.)[k]
        if case=="left":p[6][1]=-58.
        a['delay'][1]=[8,7,10,9][k]
        a['delay'][2]=[12,11,13,10][k]
        rows[case+'gap'+str(k)]=a
Path('extension.json').write_text(json.dumps(rows,indent=2))
