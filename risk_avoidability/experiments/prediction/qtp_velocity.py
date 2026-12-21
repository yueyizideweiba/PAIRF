"""Motion-aligned QTP decoder. The training cache and the online adapter share features."""
import torch
from torch import nn
import torch.nn.functional as F


def frame(v):
    speed = v.norm(dim=-1, keepdim=True)
    axis = torch.where(speed > 1e-4, v / speed.clamp_min(1e-4), v.new_tensor([1., 0.]))
    return torch.stack([axis, torch.stack([-axis[:, 1], axis[:, 0]], 1)], 2)


class VelocityQTP(nn.Module):
    def __init__(self, variant='full'):
        super().__init__()
        self.variant = variant
        self.future_len, self.dt, self.k = 15, .2, 8
        self.ds = nn.Embedding(4, 8)
        self.neighbors = nn.Sequential(nn.Linear(4,32), nn.SiLU(), nn.Linear(32,16), nn.Tanh())
        self.encoder = nn.Sequential(nn.Linear(100+8+1+8+16, 192), nn.SiLU(),
                                     nn.Linear(192,192), nn.SiLU(), nn.Linear(192,160), nn.SiLU())
        self.out = nn.Linear(160, 8*6 if variant!='direct' else 8*30)
        self.score = nn.Linear(160,9)
        self.width = nn.Linear(160,8*2*2)
        t = torch.arange(1,16)*.2
        self.register_buffer('times', t)
        self.register_buffer('basis', torch.stack([.5*t*t,.5*t*t*(t/3),.5*t*t*(t/3)**2]))
        offsets = torch.tensor([[0,0],[.22,0],[-.22,0],[0,.26],[0,-.26],
                                [-.85,0],[0,.96],[0,-.96]])
        self.register_buffer('offsets', offsets.float() if variant!='no_anchor' else torch.zeros_like(offsets))
        self.register_buffer('cal', torch.tensor([1., 1., 0.]))  # rank multiplier, miss slope & intercept

    def features(self, hist, vl, nei):
        # Positions are graph-local, velocities in world axes. Rotate each with its own basis.
        rw, rl = frame(hist[:,-1,2:4]), frame(vl)
        valid = hist[:,:,4:]
        speed = vl.norm(dim=1,keepdim=True)
        moving = (speed>1e-4).float()[:,None]
        dv = (hist[:,:,2:4]-hist[:,-1:,2:4]) @ rw * valid * moving
        lag = torch.arange(19,-1,-1,device=vl.device,dtype=vl.dtype)/25
        dx = (hist[:,:,:2] + vl[:,None]*lag[None,:,None]) @ rl * valid
        motion = torch.cat([dx*4,dv,valid],-1).clamp(-6,6)
        acc = -dv[:,[17,14,9,0]]/vl.new_tensor([.08,.2,.4,.76])[None,:,None]
        nb = torch.cat([nei[:,:,:2] @ rl / 25, nei[:,:,2:4] @ rw * moving / 10], -1)
        return motion, acc.clamp(-6,6), speed, nb, nei[:,:,4:], rl

    def decode(self, features, vl, dom):
        motion, acc, speed, nb, mask, rl = features
        n = (self.neighbors(nb)*mask).sum(1)/mask.sum(1).clamp_min(1).sqrt()
        if self.variant=='no_neighbors':
            n = n*0
        h = self.encoder(torch.cat([motion.flatten(1), acc.flatten(1), speed/15, self.ds(dom), n],1))
        raw = self.out(h)
        if self.variant=='direct':
            delta = raw.view(-1,8,15,2)*self.times[None,None,:,None]**1.5
        else:
            coef = raw.view(-1,8,2,3)
            a = acc[:,1:2] + self.offsets[None]
            if self.variant=='no_anchor':
                a = a*0
            delta = (coef @ self.basis).transpose(-1,-2) + a[:,:,None]*self.basis[0,:,None]
        med = vl[:,None,None]*self.times[:,None]+delta @ rl[:,None].transpose(-1,-2)
        # Symmetric local-coordinate intervals trained by pinball loss.
        w = self.width(h).reshape(-1,8,2,2)
        width = .002 + F.softplus(w[:,:,0:1]+w[:,:,1:2]*self.times[:,None]/3-1)*self.times[:,None]**1.5
        qt = torch.stack([med-width,med,med+width],-1)
        score = self.score(h)
        known = score[:,:8]*self.cal[0]
        odds = score[:,8:]*self.cal[1]+self.cal[2]
        return qt, known, odds[:,0]

    def forward(self,node_feat,node_mask,edge_index,edge_feat,edge_mask,ego_index,
                ego_vel_local=None,ego_acc_local=None,domain_id=None,scale_m=None):
        if not torch.all(ego_index==0):
            raise ValueError('Expected ego at node zero')
        sc = scale_m[:,None,None]
        hist = torch.cat([node_feat[:,-20:,0,:4]*sc,node_mask[:,-20:,0,None]],2)
        hist = F.pad(hist,(0,0,20-hist.size(1),0))
        now = node_feat[:,-1,1:16,:4]*sc
        nei = torch.cat([now[:,:,:2],now[:,:,2:4]-hist[:,-1:,2:4],node_mask[:,-1,1:16,None]],2)
        vl = ego_vel_local*scale_m[:,None]
        qt, known, odds = self.decode(self.features(hist,vl,nei),vl,domain_id)
        logits = torch.cat([known,known.logsumexp(1,keepdim=True)+odds[:,None]],1)
        return {'quantiles':qt/scale_m[:,None,None,None,None], 'logits':logits}


def expected_ade_choice(centers, probabilities):
    """Return the index minimizing weighted ADE to the candidate centers.

    This readout only represents a finite mixture by one of its own trajectories.
    The collision solver still integrates the complete mixture. Accept unnormalised
    nonnegative weights (e.g., excluding the unknown branch).
    """
    if (centers.ndim != 4 or centers.shape[-1] != 2 or not centers.numel()
            or centers.shape[:2] != probabilities.shape
            or not torch.isfinite(centers).all() or not torch.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities.sum(1) <= 0).any()):
        raise ValueError("Expected finite B,K,T,2 trajectories with positive total weight")
    dist = (centers[:, :, None] - centers[:, None]).norm(dim=-1).mean(-1)
    return (dist * probabilities[:, None, :]).sum(-1).argmin(-1)
