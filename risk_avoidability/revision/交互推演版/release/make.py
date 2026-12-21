from pathlib import Path
import json
src=Path('system27.py').read_text()
src=src.replace('import carla','import carla\nfrom permit import can_resume,drive')
src=src.replace('            if step >= 0:', '''            gas = [0.] * len(cars)
            if step >= 0:''')
src=src.replace('                cmd[0] = last','''                cmd[0] = last
                if last==0 and vel[0]<7.8 and can_resume(refs,pos,vel):
                    gas[0]=float(np.clip(.12*(8.-vel[0]),0.,.34))''')
a=src.index('                    cmd[j + 1] = float(')
b=src.index('                logs.append',a)
src=src[:a]+'''                    accel=drive(p[j]-p[j+1]-length,u[j+1]-u[j],b[j],u[j+1],spec['cruise'],spec['driver'])
                    cmd[j+1]=max(0.,-accel)
                    gas[j+1]=max(0.,accel*.17)
'''+src[b:]
src=src.replace('cmd=cmd,','cmd=cmd,gas=gas,').replace('else 0.0,\n                    ),','else gas[j],\n                    ),')
assert 'else gas[j]' in src
src=src.replace("brake=min(1.0, 0.25 * cmd[j])","brake=min(1.0, 0.25 * cmd[j])")
Path('execute.py').write_text(src)
def group(cases,drvs,steps=360):
 return {k+'_'+d:dict(s,driver=d,cruise=s['poses'][0][2],steps=steps) for k,s in cases.items() for d in drvs}
def config(k):
 return json.loads(Path('../carla/'+k+'.json').read_text())[k]
Path('demo.json').write_text(json.dumps(group({k:config(k) for k in ['left','fork','weave']},['lin','sat']),indent=1))
