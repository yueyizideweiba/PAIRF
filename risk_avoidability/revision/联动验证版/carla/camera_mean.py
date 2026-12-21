"""Execute with the response-mean objective on a second stretch of the same map."""
import numpy as np
import inspect,controller,carla21,variants
env=vars(variants)
env.update({k:v for k,v in vars(controller).items() if k in ['DELAYS','BRAKES','LAG','follow','length']})
exec(inspect.getsource(controller.planner),env)
def rollout(history,nominal,mode):
    if mode=='mean':return variants.rollout(history,nominal,mode)
    return controller.planner(history,nominal,mode)
from pathlib import Path
p=Path(__file__).with_name('camera_north.py')
exec(compile(p.read_text().replace("exec(compile(s,", "s=s.replace('from controller import *','from controller import length,dt,follow;planner=rollout')\nexec(compile(s,"),str(p),'exec'))
