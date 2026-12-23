from viewer import *
def ff(args,**kwargs):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y']+args,**kwargs)
def movie(name):
    z=source(name);inputs=list(frames(name));records=[]
    out=HERE/name
    cap=cv2.VideoCapture(str(CARLA/'camera'/name/'full.mp4'))
    proc=ff(['-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r','10','-i','pipe:','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-crf','16','-movflags','faststart',str(out.with_suffix('.mp4'))],stdin=subprocess.PIPE)
    for i,r in enumerate(z['log']):
        ok,frm=cap.read();assert ok
        d=inputs[i//5]
        assert d is not None
        xy=np.array(r['xyz'])[:,[0,1,3]];xy[:,2]=np.deg2rad(xy[:,2])
        pic,e=panel(d,(z,frm[:,:,::-1],xy),name,i*.05)
        if i%5==0:
            x={'time':i/20,'video':i/10+(3 if i>focus[name] else 0),'exposure':e}
            for key in ('k','primary','actions','score','shared','extra','per_object','cost','safe','v'):
                if key in d:x[key]=np.asarray(d[key]).tolist()
            if d['primary']:
                initial=d['score']<=max(.05,d['score'].min()+1.e-8)
                x.update(initial=initial.tolist(),direct=d['multi'].tolist(),
                         reopened=bool(np.any(d['safe'] & ~initial)))
            records.append(x)
        if i==focus[name]:pic.save(out.with_suffix('.jpg'),quality=95,subsampling=0)
        raw=pic.tobytes()
        for _ in range(31 if i==focus[name] else 1):proc.stdin.write(raw)
    proc.stdin.close();assert proc.wait()==0
    out.with_suffix('.json').write_text(json.dumps(records,ensure_ascii=False))
    q=ff(['-i',str(out.with_suffix('.mp4')),'-filter_complex_threads','1','-filter_complex','fps=7,scale=1000:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle','-loop','0',str(out.with_suffix('.gif'))])
    assert q.wait()==0
if __name__=='__main__':
    for name in sys.argv[1:] or list(focus):movie(name)
