"""Save every candidate from the observed 1.50 s selector state for index.html."""
import json,re
from viewer import HERE,CARLA,drawmap,frames,source,field,NAMES,col,cv2,Image,np
from planner import separation

def main():
    z=source('middle')
    d=list(frames('middle'))[6]
    assert int(d['step'])==30 and int(d['k'])==16 and len(d['actions'])==21
    cap=cv2.VideoCapture(str(CARLA/'camera/middle/full.mp4'))
    for _ in range(31):
        ok,frame=cap.read()
        assert ok
    cap.release()
    camera=(z,frame[:,:,::-1],d['xy'])
    def floating(x):
        return float(x)
    results=[]
    k=int(d['k'])
    for i,(y,b) in enumerate(d['actions']):
        a,t,est=drawmap(dict(d,k=i),camera)
        pair=Image.new('RGB',(912,675),'#f9faf8')
        pair.paste(a,(0,0));pair.paste(t,(462,0))
        pair.save(HERE/('option%02d.jpg'%i),quality=94,subsampling=0)
        g=separation(d['ego'][:,i],d['other'][:,1,:,i])
        # Keep both discretizations separate. The viewer samples the interpolated grid.
        direct=float(field(d,i,1,1,.30,0,0)[0,0])
        assert abs(est-direct)<.001
        results.append(dict(id=i,offset=floating(y),b=floating(b),selected=i==k,
                         er=floating(est),exact=direct,per=d['per_object'][i].tolist(),
                         extra=floating(d['extra'][i]),common=floating(d['shared'][i]),
                         cost=floating(d['cost'][i]),safe=bool(d['safe'][i]),
                         nominal_min=g.min(1).tolist(),
                         first=[float(d['ts'][np.argmax(r<=0)]) if np.any(r<=0) else None for r in g]))
    Image.fromarray(np.tile(col(np.linspace(0.,1.,400)),(12,1,1))).save(HERE/'scale.png')
    raw=json.dumps(results,ensure_ascii=False,separators=(',',':'))
    path=HERE.parent/'index.html'
    source_text=path.read_text()
    out,count=re.subn(r'(<script type="application/json" id="options">).*?(</script>)',lambda m:m[1]+raw+m[2],source_text,flags=re.DOTALL)
    assert count==1
    path.write_text(out)
    (HERE/'options.json').write_text(raw+'\n')
    print(len(results),'candidates, winner',k)

if __name__=='__main__':main()
