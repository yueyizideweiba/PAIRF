"""Crossed path/policy experiment and Lanelet2 centerline-support audit for rounD."""
from paired_study import *
from arc import convert
import shapely as sh
import pyproj
import xml.etree.ElementTree as ET

def road_map():
    data=Path('highD_inD_exiD_rounD/rounD-dataset')
    meta=pd.concat(pd.read_csv(data/'data'/f'{j}_recordingMeta.csv') for j in range(12,24))
    assert (meta.locationId==0).all() and (meta[['xUtmOrigin','yUtmOrigin']].nunique()==1).all()
    origin=meta[['xUtmOrigin','yUtmOrigin']].values[0]
    project=pyproj.Transformer.from_crs('EPSG:4326','EPSG:32632',always_xy=True)
    osm=ET.parse(data/'lanelets/location0.osm')
    nodes={n.get('id'):np.array(project.transform(float(n.get('lon')),float(n.get('lat'))))-origin for n in osm.findall('node')}
    ways={w.get('id'):[nodes[r.get('ref')] for r in w.findall('nd')] for w in osm.findall('way')}
    roads=[]
    for rel in osm.findall('relation'):
        tags={v.get('k'):v.get('v') for v in rel.findall('tag')}
        if tags.get('type')!='lanelet' or tags.get('subtype')!='road':continue
        sides={v.get('role'):ways[v.get('ref')] for v in rel.findall('member') if v.get('role') in ('left','right')}
        l,r=sides['left'],sides['right']
        if np.linalg.norm(l[0]-r[-1])<np.linalg.norm(l[0]-r[0]):r=r[::-1]
        roads.append(sh.Polygon(l+r[::-1]).buffer(0))
    return sh.union_all(roads)
def cross(ds,rid,rows,regions):
    parts=[p for e,r,pp in rows for p in pp]
    outs=[]
    for j in range(0,len(parts),100):
        es,os,pr,gt,k=zip(*parts[j:j+100])
        s,_=inputs(es,os,pr)
        v=convert(s,es,os,k)
        q,h=[expand(y[:,:,0]).clip(0,1).astype(float) for y in quadrature(v,[[0,0]],transitions=True)]
        s0=sat_margin(es,os,gt,ts)<=0
        s1=sat_margin(es,os,gt,ts,k)<=0
        outs.extend(zip(q,h,s0,s1))
    it=iter(outs)
    es=[p[0][0] for _,_,p in rows]
    ks=[p[0][4] for _,_,p in rows]
    paths=[geometry(es,np.arange(76)/25,k)[0][:,0,0] for k in (None,ks)]
    in_map=[sh.intersects_xy(region,*np.moveaxis(paths,-1,0)) for region in regions]
    out=[]
    for j,(e,r,p) in enumerate(rows):
        x,h,s0,s1=[np.stack(v,-1) for v in zip(*(next(it) for z in p))]
        line=choose(r['pair'])
        arc=choose(x)
        add=choose(x,added=h)
        if not ks[j]:assert np.allclose(x,r['pair'],atol=2e-5)
        results={'keep':0,'line_scene':line['unguarded'],'line_net':line['selected'],
                 'arc_scene':arc['unguarded'],'arc_net':arc['selected'],'arc_event':add['selected']}
        for rule,a in results.items():
            out.append((rid,e,r['frame'],ks[j],rule,a,in_map[0][0,j,0],*[z[:,j].all(1)[i] for z in in_map for i in (0,1)],
                s0[:,a].any(),(s0[:,a]>s0[:,0]).any(),s1[:,a].any(),(s1[:,a]>s1[:,0]).any()))
    return out
if __name__=='__main__':
    road=road_map()
    regions=[road.buffer(w) for w in (0,.5,-.5)]
    for r in regions:sh.prepare(r)
    out=[]
    for p in files():
        if 'rounD' in p.stem:out.extend(cross(*pickle.loads((tmp/p.stem).read_bytes()),regions))
    df=pd.DataFrame(out,columns='r e f k rule a origin line arc line_p arc_p line_m arc_m contact_l new_l contact_c new_c'.split())
    assert len(df)==6*2439
    df.to_csv(here/'study/road.csv.gz',index=False)
    print(df.groupby('rule').sum(numeric_only=True).iloc[:,4:].T)
    for col in ['line','arc','line_p','arc_p','line_m','arc_m']:
        print(col,df[df[col]].groupby('rule')[['contact_l','new_l','contact_c','new_c']].sum())
