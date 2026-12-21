from trial4 import *
# Run the original Python evaluator separately as a check on the memory-light loop.
for j,t in [(2,'ppo'),(1,'pdm'),(3,'hybrid'),(0,'idm'),(87,'pdm')]:
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 d=json.load(open(f'log/{j}_{t}_idm.json'))
 x=make(t);r=x._evaluate_map(j,j,d['ego'])[0]
 obs=[r.collision_rate,r.offroad_rate,r.goal_reached,r.num_steps,r.mean_speed_mps]
 exp=[d[k] for k in ['hit','out','goal','steps','v']]
 print(j,t,obs,exp,flush=True)
 assert np.allclose(obs,exp,atol=.0001)
