"""Checkpoint the frozen experiment every 48 paired cases; safe to resume."""
from interaction import *
import tempfile
def run():
    src=out/'interaction.sha256'
    for line in src.read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    work=Path(tempfile.gettempdir())/('interaction_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12])
    work.mkdir(exist_ok=True)
    net=J.PredictorQTP(str(ROOT/'full_37.pt'));net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for split,n,seed,delay in [('test',192,93401,.7),('lag',96,33257,1.1)]:
        for i,kind in enumerate(['merge','cross']):
            rows=[];traces=[];p=conditions(kind,n,seed+i)
            for k in range(0,n,48):
                path=work/f'{kind}_{split}_{k}.pkl'
                if not path.exists():
                    a,b=simulate(net,cal,kind,p.iloc[k:k+48],delay)
                    pd.to_pickle((a,b),path.with_suffix('.tmp'))
                    path.with_suffix('.tmp').replace(path)
                a,b=pd.read_pickle(path)
                rows.append(a);traces.append(b)
                print(split,kind,k,time.strftime('%T'),flush=True)
            d=pd.concat(rows)
            print(d.groupby('policy')[['ego','front','rear','other','background','contact','braked','changed']].sum().to_string(),flush=True)
            d.to_csv(out/f'interaction_{split}_{kind}.csv.gz',index=False)
            pd.concat(traces).drop(columns=['run']).to_csv(out/f'interaction_{split}_{kind}_trace.csv.gz',index=False)
if __name__=='__main__':run()
