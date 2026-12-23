from pathlib import Path
import numpy as np,json,os,sys,gzip,zipfile,shapely as sh
import pandas as pd
w=Path.cwd();root=Path(os.environ['ROOT'])/'closed'
sys.path.insert(0,str(root/'lean'))
os.chdir(root)
import analyze as a
def read(file):return json.loads(gzip.decompress(file.read_bytes()))
def extra(data,log,stop,boxes):
    pts=a.footprint([z['xyz'] for z in log[:stop]],boxes)
    gap=sh.distance(pts[:,0:1],pts[:,1:])
    v=np.array([z['v'] for z in log[:stop]])
    n=min(stop-1,10)
    y=[z['cmd'][2] for z in log[:stop] if z['cause'][2] in ['conflict0','follow0','urgent0']]
    turn=next((z['step']/20 for z in log[:stop] if z['info'].get('target',0)!=0),None)
    data.update(min_X=gap[:,0].min(),min_Y=gap[:,1].min(),min_A=gap[:,2].min(),touchFrames=int((gap.min(1)<=0).sum()),speed_min=v[:,0].min(),end_speed=v[-1,0],turn_s=turn,turn_dir=next((z['info']['target'] for z in log[:stop] if z['info'].get('target',0)!=0),0),Y_decel=max(0,max((v[:-n,2]-v[n:,2])/(n/20))),Y_request_E=-min(y+[0]),Y_hard_s=sum(i<=-4 for i in y)*.05)
def run():
    f=zipfile.ZipFile(root/'guard/logs.zip'); z=zipfile.Path(f); initial=json.loads((w/'all.json').read_text())
    cache={};log=[];pairs=[]
    for name,spec in initial.items():
        b,s=name.split('_');key=dict(batch=b,scene=s,family=a.family(s))
        fs={'only_primary':w/'priority'/name/'only_primary.json.gz'}
        for m in ['joint','no_steer','lean']:
            fs[m]=(w/'trials'/s if b=='third' else z/b/s)/(m+'.json.gz')
        ep={m:a.episode(p,spec,m,key,cache) for m,p in fs.items()}
        for m,k in ep.items():
            extra(*k);log.append(k[0])
            if m!='lean':pairs.append(a.difference(key,k,ep['lean']))
        if b=='third':
            y=read(root/b/s/'joint.json.gz')['log']
            assert all(all(l[k]==l2[k] for k in ['xyz','cmd','steer']) for l,l2 in zip(y,ep['joint'][1]))
    out=w/'audit';out.mkdir(exist_ok=True)
    tab=pd.DataFrame(log);change=pd.DataFrame(pairs)
    tab.to_csv(out/'cases.csv',index=False);change.to_csv(out/'matched.csv',index=False)
    q=tab.loc[tab.batch!='third']
    g=a.totals(q,['method']);g.to_csv(out/'totals.csv',index=False)
    a.totals(q,['family','method']).to_csv(out/'families.csv',index=False)
    print(g.to_string(index=False))
    print(tab.loc[tab.batch=='third',['scene','method','distance_m','min_X','min_Y','min_A','touchFrames','turn_dir','Y_hard_s','lat_max','offroad','first_s','pairs']].round(3).to_string(index=False))
    print(q.loc[q.method=='only_primary'].groupby('family')[['contact','ego','neighbor','done','short']].sum())
    print(q.loc[q.method=='lean'].groupby('family')[['contact','ego','neighbor','done','short','touchFrames']].sum())
    print(change.query('batch!="third" and ref=="only_primary"').groupby(['removed_pairs','added_pairs']).size())
if __name__=='__main__':run()
