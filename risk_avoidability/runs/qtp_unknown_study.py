"""Post-hoc logistic calibration for the all-candidates endpoint miss indicator."""
import json
from pathlib import Path
import torch
import numpy as np
import train_qtp_refinement as train

out = Path("runs/qtp_study")
torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load("runs/models/qtp_motion.pt",map_location="cpu",weights_only=False)
model = train.QuantileTrajectoryPredictor.from_signature(ck["signature"]).to(device).eval()
model.load_state_dict(ck["state_dict"])
head = model.refinement
model.refinement = None
parts = train.stream.discover("runs/cache/parts_h20","val",20)
ctx,hist,qt,logits,cv,scale,gt,dom = train.encode(model,parts,device)
with torch.no_grad():
    pred = head(ctx,hist,qt,logits,cv,scale)
    score = pred["logits"]
    x = (score[:,-1]-score[:,:-1].logsumexp(-1)).cpu().double()
    dist = (pred["quantiles"][:,:,-1,:,1]-gt[:,None,-1]).norm(dim=-1)*scale[:,None]
    y = (dist.min(-1).values>2).cpu().double()
coef = torch.tensor([1.,0.],dtype=torch.float64,requires_grad=True)
optimizer = torch.optim.LBFGS([coef],max_iter=80,line_search_fn="strong_wolfe")
def closure():
    optimizer.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(coef[0]*x+coef[1],y)
    loss.backward()
    return loss
optimizer.step(closure)
a,b = coef.detach().tolist()
test = np.load(out/"trajectories.npz")
raw = test["mp"][:,-1].astype(float).clip(1e-9,1-1e-9)
truth = (np.linalg.norm(test["motion"][:,:,-1]-test["gt"][:,None,-1],axis=-1).min(1)>2)
corrected = 1/(1+np.exp(-(a*np.log(raw/(1-raw))+b)))
report = dict(slope=a,intercept=b,n_fit=len(y),fit_recordings=[6,7],test_recordings=[12,13,14,15])
for j,k in enumerate(["inD","rounD","highD","exiD","all"]):
    g = test["ids"][:,0]==j if j<4 else np.ones(len(raw),bool)
    report[k]=dict(n=int(g.sum()),target=truth[g].mean(),raw=raw[g].mean(),corrected=corrected[g].mean(),
                   raw_brier=((raw[g]-truth[g])**2).mean(),corrected_brier=((corrected[g]-truth[g])**2).mean())
print(report,flush=True)
(out/"unknown_calibration_experiment.json").write_text(json.dumps(report,indent=2),encoding="utf8")
