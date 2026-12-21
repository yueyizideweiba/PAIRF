from road_data import *
import torch,sys,json
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp
dev='cuda'
torch.set_num_threads(1)
class MapQTP(nn.Module):
    def __init__(self,withmap=True):
        super().__init__()
        self.withmap=withmap
        self.probes=nn.Sequential(nn.Linear(120,96),nn.SiLU(),nn.Linear(96,48),nn.Tanh())
        self.mix=nn.Sequential(nn.Linear(151+48,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,160),nn.SiLU())
        self.out=nn.Linear(160,8*6+8*4+9)
        t=torch.arange(1,16)*.2
        self.register_buffer('t',t)
        self.register_buffer('basis',torch.stack([.5*t*t,.5*t*t*t/3,.5*t*t*(t/3)**2]))
        self.register_buffer('anchor',torch.tensor([[0,0],[.2,0],[-.2,0],[0,.24],[0,-.24],[-.9,0],[0,.95],[0,-.95]]))
        self.register_buffer('cal',torch.tensor([1.,1.,0.]))
    def forward(self,x,m,v):
        road=self.probes(m if self.withmap else m*0)
        y=self.out(self.mix(torch.cat([x,road],1)))
        a=x[:,122:124][:,None]+self.anchor[None]
        z=(y[:,:48].reshape(-1,8,2,3)@self.basis).transpose(2,3)+a[:,:,None]*self.basis[0,:,None]
        u=y[:,48:80].reshape(-1,8,2,2)
        d=.003+F.softplus(u[:,:,0:1]+u[:,:,1:2]*self.t[:,None]/3-1)*self.t[:,None]**1.5
        median=z+torch.stack([v[:,None]*self.t,torch.zeros_like(v[:,None]*self.t)],2)[:,None]
        return median,d,y[:,80:88]*self.cal[0],y[:,-1]*self.cal[1]+self.cal[2]
