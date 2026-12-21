from journal_infer import *
import pickle
from experiments.solver.types import Action

def poses(s,a):
    vx,vz=s.velocity
    return np.stack(ACS.rollout(ACS._pose_of(s),(vx,0,vz),Action(**a),3.,.2,PARAMS,dims=s.dimensions)["poses"])

def unknown(data):
    f=19069
    other,ego=[data["tr"][i][f] for i in (908,911)]
    print(ego)
    p=data["pred"][f,908][-1][-1]
    result={"p":float(p)}
    for dec in (0,4):
        a=Action("demo","brake" if dec else "keep",a_long=dec)
        ps=poses(ego,vars(a))
        r=ACS.unknown_contact_probability(ps,ego.dimensions,other.position,other.velocity,other.dimensions,.2,agent_yaw=other.yaw)
        result[str(dec)]=dict(xy=ps[:,[0,2],3].tolist(),q=r["p_by_step"],union=r["p"],weighted=p*r["p"])
    (ROOT/"unknown.json").write_text(json.dumps(result,indent=2))
    print(p,[(result[k]["q"][9],result[k]["weighted"]) for k in ('0','4')])

def field(data,r,extra=False):
    f=r["f"]
    e=data["tr"][data["e"]][f]
    pos=np.array(e.position)
    w,_,l=e.dimensions
    hx,hz={"highD":(49,13),"rounD":(27,21),"inD":(25,20),"exiD":(37,25)}[data["ds"]]
    xx,zz=np.meshgrid(np.linspace(-hx,hx,99),np.linspace(-hz,hz,63))
    grid=np.stack([xx,zz],-1).reshape(-1,1,1,2)+pos
    out=dict(extent=[pos[0]-hx,pos[0]+hx,pos[1]-hz,pos[1]+hz])
    paths=[poses(e,a) for a,*_ in r["actions"]]
    out["paths"]=np.array(paths)[:,:,[0,2],3]
    best=min((i for i,(a,*_) in enumerate(r["actions"]) if a['set_name']=='ue'),key=lambda i:r['actions'][i][1],default=0)
    out["best"]=best
    for k,ps in [("keep",paths[0]),("best",paths[best]),("static",np.stack([ACS._pose_of(e)]*15))]:
        if k=="static" and not extra:continue
        exz=ps[:,[0,2],3]-pos
        ey=np.arctan2(ps[:,0,2],ps[:,2,2])
        prod=np.ones(len(grid));uk=np.zeros_like(prod)
        for pid in r["ids"]:
            o=data["tr"][pid][f]
            xy,cov,p=data["pred"][f,pid]
            ox=o.position+np.array(o.velocity)*T[:,None]
            reach=T[:,None]**4*np.array([1,0,1])
            xy=np.concatenate([xy,ox[None]])
            cov=np.concatenate([cov,reach[None]])
            ow,_,ol=o.dimensions
            h=np.concatenate([contact(xy,cov,o.yaw,ow,ol,g+exz,ey,w,l) for g in np.array_split(grid,6)])*p
            prod*=1-h[:,:-1].sum(1)
            uk=np.maximum(uk,h[:,-1])
        out[k]=np.minimum(1.,1-prod+uk).reshape(xx.shape)
        if k!="static":
            error=abs(out[k][31,49]-r["actions"][0 if k=="keep" else best][1])
            assert error<1e-5,(error,k,data['ds'],f)
    return out

def choice(data):
    rows=data["rows"]
    peak=int(np.argmax([r["p"] for r in rows]))
    if data["ds"]=="rounD" and data["e"]==531:
        picks=[]
        for phase in ["warning","danger","occurrence"]:
            idx=[i for i,r in enumerate(rows) if r['phase']==phase]
            if idx:picks.append(idx[len(idx)//2])
        for i in (peak,30,75,107,10):
            if len(picks)<3 and i not in picks:picks.append(i)
        return [peak]+sorted(picks)
    return [peak]

if __name__=="__main__":
    for ds in ["highD","rounD","exiD","inD"]:
        for j in range(3):
            path=ROOT/f"{ds}_{j}.pkl"
            for _ in range(180):
                if path.exists():break
                time.sleep(3)
            if not path.exists():raise FileNotFoundError(path)
            data=pickle.load(path.open("rb"))
            if ds=="highD" and j==0:unknown(data)
            sel=choice(data)
            print(path,sel,flush=True)
            for i in set(sel):
                fp=ROOT/f"{ds}_{j}_{i}.npz"
                if not fp.exists():np.savez_compressed(fp,**field(data,data["rows"][i],True))
