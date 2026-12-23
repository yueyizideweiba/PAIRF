from checkstats import *
def compare(name,old,proposed):
 res=[];diffs=[];cache={}
 for n,spec in json.loads((w/(name+'.json')).read_text()).items():
  b,s=n.split('_');k=dict(batch=b,scene=s,family=a.family(s))
  before=(old/b/s/'lean.json.gz' if b!='third' else w/'trials'/s/'lean.json.gz') if name=='all' else old/n/'lean.json.gz'
  l,r=[a.episode(p,spec,'lean',k,cache)for p in (before,proposed/n/'lean.json.gz')]
  for lbl,e in zip(['published','preview'],[l,r]):
   extra(*e);e[0]['method']=lbl;res.append(e[0])
  diffs.append(a.difference(k,l,r))
 tab=pd.DataFrame(res);matched=pd.DataFrame(diffs)
 group=tab.query('batch!="third"');out=w/'audit'
 tab.to_csv(out/('variant_'+name+'.csv'),index=False);matched.to_csv(out/('variant_'+name+'_pairs.csv'),index=False)
 print('cases',name, 'changed',matched.groupby('batch').changed_actuator.sum())
 print(a.totals(group,['method']).to_string(index=False))
 print(group.groupby('method').agg(Y_seconds=('Y_hard_s','sum'),events=('Y_hard_s',lambda v:sum(v>0)),overlap=('touchFrames',lambda v:sum(v>0))))
 print(tab.merge(matched.query('changed_actuator==1')[['batch','scene']],on=['batch','scene'])[['batch','scene','method','contact','pairs','turn_dir','turn_s','min_X','min_Y','Y_hard_s','ego_gap_pre','distance_m','offroad','lat_max']].round(3).to_string(index=False))
if __name__=='__main__':
 if 'all' in sys.argv:compare('all',zipfile.Path(zipfile.ZipFile(root/'guard/logs.zip')),w/'proposed')
 if 'fresh' in sys.argv:compare('fresh',w/'fresh',w/'altfresh')
