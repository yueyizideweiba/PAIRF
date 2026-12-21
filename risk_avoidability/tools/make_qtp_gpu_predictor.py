import os
src=r'F:\StudyFile\research\risk_avoidability\experiments\prediction\predictor_qtp.py.remote'
dst=r'F:\StudyFile\research\risk_avoidability\experiments\prediction\predictor_qtp_gpu.py'
s=open(src,encoding='utf-8').read()
s=s.replace('max_hist: int = 12, max_nodes: int = 16, calibration=None):',
            'max_hist: int = 12, max_nodes: int = 16, calibration=None, device: str = "cpu"):',1)
s=s.replace('        import torch\n        if not os.path.isfile(checkpoint_path):',
            '        import torch\n        self.device = torch.device(device)\n        if not os.path.isfile(checkpoint_path):',1)
s=s.replace('        self.model.eval()\n        self.horizon_s, self.dt = float(horizon_s), float(dt)',
            '        self.model.eval()\n        self.model.to(self.device)\n        self.horizon_s, self.dt = float(horizon_s), float(dt)',1)
s=s.replace('''        vl = torch.tensor([[vw[0] * c - vw[1] * s, vw[0] * s + vw[1] * c]],
                          dtype=torch.float32)
        dom = torch.tensor([DOMAINS.get(str(getattr(ctx, "dataset", "")), 0)])''',
            '''        vl = torch.tensor([[vw[0] * c - vw[1] * s, vw[0] * s + vw[1] * c]],
                          dtype=torch.float32, device=self.device)
        dom = torch.tensor([DOMAINS.get(str(getattr(ctx, "dataset", "")), 0)],
                           device=self.device)''',1)
for name in ['node_feat','node_mask','edge_index','edge_feat','edge_mask']:
    s=s.replace('torch.from_numpy(g.%s).unsqueeze(0)' % name,
                'torch.from_numpy(g.%s).unsqueeze(0).to(self.device)' % name)
s=s.replace('torch.tensor([g.ego_index])', 'torch.tensor([g.ego_index], device=self.device)')
s=s.replace('torch.tensor([float(g.normalizer.scale_m)])',
            'torch.tensor([float(g.normalizer.scale_m)], device=self.device)')
s=s.replace('qt = out["quantiles"][0].numpy()', 'qt = out["quantiles"][0].detach().cpu().numpy()')
s=s.replace('logits = out["logits"][0].numpy()', 'logits = out["logits"][0].detach().cpu().numpy()')
s=s.replace('score_calibration=self.model.cal.tolist()',
            'score_calibration=self.model.cal.detach().cpu().tolist()')
s=s.replace('out["motion_logits"][0].softmax(-1).tolist()',
            'out["motion_logits"][0].detach().cpu().softmax(-1).tolist()')
open(dst,'w',encoding='utf-8').write(s)
print('wrote',dst,len(s))
