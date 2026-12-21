from forecast5 import *
from scipy.special import softmax,expit
@torch.inference_mode()
def run_check():
 ref=pd.read_csv(out/'accuracy3.csv.gz').query("model=='map'")
 print(len(ref),ref.site.value_counts(),flush=True)
 nets={}
 for name in ['base','wide','quarter','shape']:
    n=model(name)
    n.load_state_dict(torch.load(out/'map37.pt' if name=='base' else dst/(name+'.pt'),map_location='cpu',weights_only=True))
    nets[name]=n.eval().to(dev)
 results=[]
 for (ds,r),d in ref.groupby(['ds','r']):
    z=dict(np.load(root.parent/'source5'/f'test_{ds}_{r}.npz'))
    ix={tuple(row):j for j,row in enumerate(z['ids'])}
    ix=np.array([ix[row] for row in d[['id','f']].itertuples(index=False,name=None)])
    area=surface(ds,r);sh.prepare(area)
    data=[torch.as_tensor(z[k][ix],device=dev) for k in ['x','m','v']]
    for key,net in nets.items():
        local,_,l,h=[t.cpu().double().numpy() for t in net(*data)]
        xy=local@z['R'][ix,None].swapaxes(-1,-2)+z['pos'][ix,None,None]
        weight=softmax(l,axis=1)*(1-expit(h[:,None]))
        line=np.concatenate([np.broadcast_to(z['pos'][ix,None,None,:],(len(ix),8,1,2)),xy],2)
        ok=sh.covers(area,sh.linestrings(line))
        masked=weight*ok
        k=np.where(masked.sum(1)>1e-10,masked.argmax(1),weight.argmax(1))
        e=np.linalg.norm(local-z['gt'][ix,None],axis=-1);i=np.arange(len(k))
        a=e[i,k].mean(1);b=e[i,k,-1]
        off0=~ok[i,weight.argmax(1)];off1=~ok[i,k]
        if key=='base':
            assert np.array_equal(k,d.c) and np.allclose(a,d.ade1,atol=3.e-5) and np.array_equal(off1,d.off1)
        results.append([key,ds,r,int(d.site.iloc[0]),len(ix),off0.sum(),off1.sum(),a.sum(),b.sum(),e.mean(2).min(1).sum()])
 t=pd.DataFrame(results,columns='net ds recording site n raw_off off sumADE sumFDE sumMinADE'.split())
 t.to_csv(out/'gate5.csv',index=False)
 w=t.groupby(['net','site']).sum(numeric_only=True)
 print(w.assign(ade=w.sumADE/w.n,fde=w.sumFDE/w.n,minade=w.sumMinADE/w.n)[['n','raw_off','off','ade','fde','minade']].round(5))
if __name__=='__main__':run_check()
