from official import *
def order_tum(n=256):
    cache=so.get_cached_constants(dev)
    for key,val in zip(('nodes_xy','weights_xy'),np.polynomial.legendre.leggauss(n)):
        cache[key]=torch.tensor(val,dtype=torch.float32,device=dev)
if __name__=='__main__':
    import time
    order_tum()
    for f in sorted(site.glob('*_*'))+sorted(tmp.glob('*_*')):
        dest=work/(f.name+'.fine')
        if dest.exists():continue
        rows=fetch(f)
        vals=[]
        for e,t,p in rows:vals.append([e,t['frame'],*official(p,audit=True)])
        pd.DataFrame(vals,columns='e f fine calls low high'.split()).to_csv(dest,index=False)
        print(f.name,len(vals),np.array(vals)[:,3:].sum(0),flush=True)
