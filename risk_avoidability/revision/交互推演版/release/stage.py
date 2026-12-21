from pathlib import Path
import json
src=Path('execute.py').read_text().replace('from permit import','from overlap import shared,protect\nfrom permit import')
src=src.replace('    ox, oy, z, fov','    lines=shared(refs)\n    ox, oy, z, fov')
src=src.replace('                cmd[0] = last','''                limit=protect(lines,pos,vel)
                if limit is not None:
                    last=max(last,limit)
                cmd[0] = last''').replace('if last==0 and vel[0]','if limit is None and last==0 and vel[0]').replace('cmd=cmd,gas=gas,','cmd=cmd,gas=gas,limit=limit,')
Path('merge.py').write_text(src)
q=json.load(open('panel.json'))
for k in ['repeat','check']:
 res={}
 for name,s in q.items():
    kind=s['case']
    if k=='repeat' and kind!='weave':continue
    d=json.loads(json.dumps(s))
    if k=='check':
        idx=int(name[-1])
        d['delay']=[[9,18],[7,16],[10,21],[8,19]][idx]
        for i in ([3] if kind=='fork' else [3,4]):d['poses'][i][1]+=[-.5,.5,-.5,.5][idx]
    res[name]=d
 Path(k+'.json').write_text(json.dumps(res,indent=1))
