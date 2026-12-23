"""Draw confirmation scenarios and freeze configuration independently of results."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
src=Path('generate.py').read_text()
groups=[]
for i,seed in enumerate((156271,608427,703981),1):
    name=f'confirm{i}'
    exec(compile(src.replace("617201",str(seed)).replace("save('cases',o)",f"save('guard/{name}',o)"),'generate.py','exec'),{})
    groups.append(dict(scope='test',batch=name,config='guard/'+name+'.json',methods=['joint','direct','nocap','strict','no_steer','no_primary','split','no_gap','lean']))
Path('guard/plan.json').write_text(json.dumps(groups,indent=2))
