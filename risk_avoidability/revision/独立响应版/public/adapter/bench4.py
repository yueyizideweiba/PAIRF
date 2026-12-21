from functools import partial
import os,sys,random,numpy as np,torch,json,time,gzip
from pufferlib.planning.registry import load_eval_config,create_ego_planner,create_traffic_controller
from pufferlib.evaluation import Evaluator,EvaluatorConfig
from pathlib import Path
def make(method,bg='idm'):
 c=load_eval_config([])
 for k,t in [('planner',method),('traffic',bg)]:
  c[k]['type']=t
  if t=='ppo':c[k][t].update(weights_path='bb/weights/simple_ppo.pt',device='cpu')
  if t=='smart':c[k][t].update(weights_path='bb/weights/SMART_epoch_030.pt',device='cuda')
  if t=='hybrid':c[k][t].update(ppo_weights_path='bb/weights/simple_ppo.pt',device='cpu')
 ec=EvaluatorConfig(output_dir='/tmp',split='validation',action_type='continuous',episode_length=91,goal_behavior=3,termination_mode=1,collision_behavior=2,offroad_behavior=2,viz=False,planner_viz=False)
 return Evaluator(ec,partial(create_ego_planner,c),partial(create_traffic_controller,c))
if __name__=='__main__':
 x=make(sys.argv[1]);j=int(sys.argv[2]);k=json.load(gzip.open(f'raw/{j:03d}.json.gz'))['metadata']['sdc_track_index']
 env=x._create_env(j,k)
 print('ENV',env,k)
 if env:
  env.reset();s=env.get_state()[0];print(s.keys(),s.get('active_agent_indices',[])[:5],str(s.get('agents',[{}])[0])[:450]);env.close()
  out=x._evaluate_map(j,j,k);print(str(out)[:1200])
