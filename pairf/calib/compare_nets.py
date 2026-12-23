"""Apply the frozen diagnostic to equal-width interaction ablations. Run after split_gap.py."""
import split_gap as sg
from split_gap import *
sys.path.insert(0,str(here.parent/'predict'))
from train import Interaction
from prepare import geometry,lane
models=tuple(os.environ.get('PAIR_GAP_MODELS','single history axis current_axis').split())
seed=int(os.environ.get('PAIR_GAP_SEED','37'))

def init(lib):
    global nets
    sg.setup(lib)
    nets={}
    for mode in models:
        model=Interaction(mode)
        model.load_state_dict(torch.load(here.parent/'predict'/f'{mode}{seed}.pt',map_location='cpu',weights_only=True))
        nets[mode]=model.eval()

def augment(ds,r,x,R,pos,v,extra):
    a,id,f,o,ix,mask=extra
    offsets=np.array([-19,-15,-10,-5,0])
    h=ix[:,:,None]+offsets
    ok=mask[:,:,None]&(h>=0)&(id[h]==id[ix][:,:,None])&(f[h]==f[o,None,None]+offsets)
    other=a[h];selfpast=a[o[:,None,None]+offsets]
    rel=(other[...,:2]-selfpast[...,:2])@R[:,None]/20
    dv=(other[...,5:]-selfpast[...,5:])@R[:,None]/10
    trend=(other[...,5:]-other[:,:,-1:,5:])@R[:,None]/2
    social=np.concatenate([rel,dv,trend,ok[...,None]],-1).clip(-3,3)*ok[...,None]
    np.testing.assert_allclose(social[:,:,-1,:4].reshape(len(o),-1),x[:,-16:],atol=1.e-6)
    direction=lane(geometry(ds,r)[1],pos,R,v)
    return np.column_stack([x,social.reshape(len(o),-1).astype('f'),direction])

def examine(row):
    ds,r,part=row
    info,area,x,probes,R,pos,v,ego,obs,gt,extra=sg.screen(ds,r,extended=True)
    xx=augment(ds,r,x,R,pos,v,extra)
    result={}
    info['part']=part
    info['truth']=oracle(ego,obs,gt)
    for mode in models:
        sg.net=nets[mode]
        outputs=predict(xx,probes,v)
        proposals=list(assemble(area,R,pos,*outputs))
        frames=[]
        for j in range(0,len(x),96):
            sl=slice(j,j+96)
            s,_=inputs(states(ego[sl]),states(obs[sl]),proposals[sl])
            frames.append(evaluate(s[:,0]))
        df=pd.concat([info,pd.concat(frames,ignore_index=True)],axis=1)
        df['score']=np.maximum(0,df.L-df.truth)
        result[mode]=df
    print(ds,r,part,len(info),flush=True)
    return result

def compare():
    jobs=sg.split()
    t=[(d,r,p) for (d,r),p in jobs.items() if p in ['cal','main','site','extra']]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'gap256.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-march=native','-fopenmp-simd','-fPIC','-shared',str(here/'gap256.cpp'),'-o',str(lib)],check=True)
        with get_context('fork').Pool(int(os.environ.get('PAIR_WORKERS','3')),initializer=init,initargs=[lib]) as pool:
            for group in ('cal','main','site','extra'):
                rows=pool.map(examine,[q for q in t if q[-1]==group],chunksize=1)
                ref=pd.read_csv(here/f'{group}.csv.gz',float_precision='round_trip')
                for mode in models:
                    dst=here/(mode+str(seed));dst.mkdir(exist_ok=True)
                    (dst/'recordings.csv').write_bytes((here/'recordings.csv').read_bytes())
                    df=pd.concat([row[mode] for row in rows],ignore_index=True)
                    for col in ['dataset','r','o','f','e','part','truth']:
                        np.testing.assert_array_equal(df[col],ref[col])
                    df.to_csv(dst/f'{group}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for mode in models:
        subprocess.run([sys.executable,'-B',str(here/'assess.py'),str(here/(mode+str(seed)))],check=True)

if __name__=='__main__':compare()
