"""Motion-conditioned refinement of QTP proposals in the target's local frame."""
import torch
from torch import nn
import torch.nn.functional as F


class MotionRefinement(nn.Module):
    """Use recent motion, proposal geometry and a supervised maneuver distribution."""

    def __init__(self, context_dim, steps, width=192):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(context_dim + 33, width), nn.LayerNorm(width),
                                   nn.SiLU(), nn.Linear(width, width))
        self.maneuver = nn.Linear(width, 5)
        self.embedding = nn.Parameter(torch.randn(5, width) * 0.02)
        self.geometry = nn.Linear(steps * 2, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.decode = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(),
                                    nn.Linear(width * 2, 8))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        self.unknown = nn.Linear(width, 1)
        nn.init.zeros_(self.unknown.weight)
        nn.init.zeros_(self.unknown.bias)
        t = torch.linspace(1 / steps, 1, steps)
        self.register_buffer("basis", torch.stack((3*t*(1-t)**2, 3*t*t*(1-t), t**3)))

    @staticmethod
    def history_features(nodes, mask, ego, velocity, scale):
        # Rotation from world velocities to local coordinates, inferred from the
        # same current velocity in both frames. At standstill this term vanishes.
        history = nodes[:, :, ego]
        world = history[:, -1, 2:4]
        denom = world.square().sum(-1).clamp_min(1e-10)
        cos = (world * velocity).sum(-1) / denom
        sin = (world[:, 0]*velocity[:, 1] - world[:, 1]*velocity[:, 0]) / denom
        features = [velocity * scale[:, None] / 15, scale[:, None] / 100]
        for lag in (1, 4, 8, 12, 19):
            index = max(0, history.size(1) - 1 - lag)
            past = history[:, index]
            valid = mask[:, index, ego] & (history.size(1) > lag)
            delta = (world - past[:, 2:4]) * scale[:, None]
            local = torch.stack((cos*delta[:, 0]-sin*delta[:, 1],
                                 sin*delta[:, 0]+cos*delta[:, 1]), dim=-1)
            feat = torch.cat((past[:, :2]*scale[:, None]/10, local,
                              past[:, 7:8], valid[:, None].to(nodes.dtype)), dim=-1)
            features.append(feat * valid[:, None])
        return torch.cat(features, dim=-1).clamp(-20, 20)

    def forward(self, context, motion, quantiles, logits, cv, scale):
        med = quantiles[..., quantiles.size(-1)//2]
        residual = (med - cv[:, None]) * scale[:, None, None, None]
        scene = self.scene(torch.cat((context, motion), dim=-1))
        maneuver = self.maneuver(scene)
        query = (scene + maneuver.softmax(-1) @ self.embedding)[:, None]
        query = query + self.geometry(residual.flatten(2) / 5)
        message, _ = self.attention(query, query, query, need_weights=False)
        raw = self.decode(self.norm(query + message))
        controls = 18 * (raw[..., :6].reshape(*raw.shape[:2], 2, 3) / 18).tanh()
        shift = (controls @ self.basis).transpose(-1, -2) / scale[:, None, None, None]
        center = (med + shift)[..., None]
        refined = center + (quantiles-med[..., None]) * raw[..., 6].clamp(-2, 2).exp()[:, :, None, None, None]
        known = logits[:, :-1] + raw[..., 7]
        # Keep the unknown odds independent of the additive shift in known scores.
        odds = logits[:, -1:] - logits[:, :-1].logsumexp(1, keepdim=True)
        unknown = known.logsumexp(1, keepdim=True) + odds + self.unknown(scene)
        return {"quantiles": refined, "logits": torch.cat((known, unknown), 1),
                "motion_logits": maneuver, "context": context}


def maneuver_label(endpoint, cv_endpoint, scale):
    """Five outcome proxies: steady, accelerating, decelerating, left/right deviation.

    The lateral labels use signed displacement normal to the CV direction.
    With negligible displacement the local x-axis supplies the reference.
    """
    direction = F.normalize(cv_endpoint, dim=-1)
    fallback = torch.zeros_like(direction)
    fallback[:, 0] = 1
    direction = torch.where((cv_endpoint.norm(dim=-1)*scale > 0.5)[:, None], direction, fallback)
    delta = (endpoint - cv_endpoint) * scale[:, None]
    along = (delta*direction).sum(-1)
    across = direction[:, 0]*delta[:, 1] - direction[:, 1]*delta[:, 0]
    longitudinal = torch.where(along > 1.5, 1, torch.where(along < -1.5, 2, 0))
    return torch.where((across.abs() > 1.5) & (across.abs() > along.abs()),
                       torch.where(across > 0, 3, 4), longitudinal)
