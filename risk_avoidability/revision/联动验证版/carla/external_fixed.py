"""Hold predictor and planner fixed, change only the two simulated follower policies."""
import numpy as np
import json,itertools
from pathlib import Path
import carla21,controller,variants,inspect
env=vars(variants)
env.update({k:v for k,v in vars(controller).items() if k in ['DELAYS','BRAKES','LAG','follow','length']})
exec(inspect.getsource(controller.planner),env)
def rollout(history,nominal,mode):
    if mode in ('mean','instant_off'):return variants.rollout(history,nominal,mode)
    return controller.planner(history,nominal,mode)
def response(gap,nominal,dv,br):
    # Slower brake-response build-up than nominal, stronger closing speed feedback.
    return np.clip(.55*br+.72*dv+.10*(nominal-gap),0.,4.)
if __name__=="__main__":
    import sys
    if sys.argv[1]=='design':
        params=itertools.product([9.25,10.25],[2.05,2.35,2.65],[8.5,10.5],[9.0,10.,11.5,12.5],[(8,16),(11,22)])
        cases={f'v{k:03d}':[round((1.025*v)**2/(2*q)+2.,3),g,h,*d,v] for k,(v,q,g,h,d) in enumerate(params)}
        Path('external.json').write_text(json.dumps(cases,indent=2))
    else:
        env=vars(carla21)
        env.update(planner=rollout,follow=response)
        code=Path(carla21.__file__).read_text().split("if __name__=='__main__':")[1]
        exec('if True:'+code,env)
