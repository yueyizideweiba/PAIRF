"""Two synchronized, measured camera trials. Camera and log frame indices match."""
from viewer import *
sys.path.insert(0,str(HERE))
from movies import ff
ink='#202427'
sub='#53595e'
rows={'crossing6':('路口横穿与让行',82),
      'left0':('对向左转与并行交通',74),
      'merge0':('支路汇入与前车减速',79)}

def mark(draw,coords):
    placed=[]
    for j,(x,y) in enumerate(coords[:4]):
        if not (2<x<758 and 4<y<336): continue
        sign=-1 if j in (1,2) else 1
        opts=[]
        for sy in (sign*37,-sign*37,sign*55,-sign*55,0):
            for sx in (0,38,-38,59,-59):
                a,b=x+sx,y+sy
                if not (13<a<747 and 16<b<324):continue
                if any(abs(c-a)<26 and abs(e-b)<30 for c,e in placed):continue
                if (np.linalg.norm(coords-[a,b],axis=1)<34).any():continue
                opts.append((np.hypot(sx,sy)+5*(sy*sign<=0),a,b))
        if not opts: continue
        _,a,b=min(opts);placed.append((a,b))
        u=np.array([a-x,b-y])/np.hypot(a-x,b-y)
        pts=[(x+12*u[0],y+12*u[1]),(a-11*u[0],b-11*u[1])]
        draw.line(pts,'white',4);draw.line(pts,ink,1)
        draw.text((a,b),NAMES[j],anchor='mm',font=font(24),fill=ink,stroke_width=2,stroke_fill='white')

def render(name):
    top,focus=rows[name];p=HERE/'paired'/name
    vid=ff(['-f','rawvideo','-pix_fmt','rgb24','-s','1600x1000','-r','10','-i','pipe:','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-crf','16','-movflags','faststart',str(HERE/(name+'.mp4'))],stdin=subprocess.PIPE)
    streams=[]
    for mode in ['basiceq','full']:
        with gzip.open(p/(mode+'.json.gz')) as f:z=json.load(f)
        cap=[cv2.VideoCapture(str(p/(mode+'_'+v+'.mp4')))for v in ['bev','front']]
        assert all(c.get(7)==136 for c in cap)
        streams.append((z,cap))
    for i in range(136):
        im=Image.new('RGB',(1600,1000),'white');g=ImageDraw.Draw(im)
        word(g,24,31,top,29,ink,'lm',True)
        word(g,463,31,'CARLA Town05',24,ink)
        word(g,1574,31,'仿真时刻 %.2f s'%(i/20),25,ink,'rm')
        g.line((24,59,1574,59),fill=ink,width=2)
        for row,(z,cap) in enumerate(streams):
            xx=24+row*790
            log=z['log'];r=log[i]
            assert i==r['step'] and r['frame']==log[0]['frame']+i
            word(g,xx+380,92,['（a）BasicAgent（适配）','（b）PAIRF'][row],26,ink,'mm')
            cam=z['camera'];sc=568/math.tan(math.radians(cam['fov']/2))/(cam['z']-.7)
            center=(cam['x']-6,cam['y']+2) if name!='merge0' else (cam['x']-7,cam['y']+1)
            scale=10.5
            # Change the camera orientation so road progress is towards the right.
            src=cap[0].read()[1][:,:,::-1]
            matrix=np.array([[0,sc/scale,568+(center[1]-cam['y']-170/scale)*sc],[-sc/scale,0,568-(center[0]-cam['x']-380/scale)*sc]])
            crop=cv2.warpAffine(src,matrix,(760,340),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            def project(a):return np.rint((np.asarray(a[:2])-center)*scale+[380,170]).astype(int)
            for j in range(4):
                tr=np.array([project(t['xyz'][j]) for t in log[max(0,i-30):i+1]])
                cv2.polylines(crop,[tr],False,rgb(navy),4,cv2.LINE_AA)
                cv2.polylines(crop,[tr],False,rgb(cc[j]),2,cv2.LINE_AA)
            topview=Image.fromarray(crop);gg=ImageDraw.Draw(topview)
            mark(gg,np.array([project(xyz) for xyz in r['xyz']]))
            im.paste(topview,(xx,119))
            front=cap[1].read()[1][:,:,::-1]
            im.paste(Image.fromarray(cv2.resize(front[72:626],(760,329),interpolation=cv2.INTER_AREA)),(xx,467))
            pairs={}
            for t,a,b,_ in sorted(z['collisions']):
                key='–'.join(sorted([a,b]));s=t-log[0]['frame']
                if s<=i and key not in pairs:pairs[key]=s*.05
            event='    '.join('%s  %.2f s'%(k,v) for k,v in pairs.items())
            if not pairs:event='全程无接触' if i==135 else '尚无接触'
            word(g,xx+380,832,event,27,'#933526' if pairs else ink,'mm')
            word(g,xx+380,874,'车速（m/s）    E  %.1f      X  %.1f      Y  %.1f'%tuple(r['v'][:3]),24,ink,'mm')
            progress=r['pos'][0]-log[0]['pos'][0]
            word(g,xx+380,915,'自车沿路位移  %.2f m'%progress,24,sub,'mm')
        g.line((24,944,1574,944),ink,1)
        word(g,24,969,'E 自车     X 交互车     Y 邻道车     A 初始后车',23,ink)
        word(g,1574,969,'上排为俯视，下排为自车前视。实线为过去 1.5 s 的轨迹。',22,sub,'rm')
        if i==focus:im.save(HERE/(name+'.jpg'),quality=95,subsampling=0)
        raw=im.tobytes()
        for _ in range(21 if i==focus else 1):vid.stdin.write(raw)
    vid.stdin.close();assert vid.wait()==0
    for z,cap in streams:
        for v in cap:v.release()
    assert ff(['-i',str(HERE/(name+'.mp4')),'-filter_complex_threads','1','-filter_complex','fps=6,scale=880:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle','-loop','0',str(HERE/(name+'.gif'))]).wait()==0
if __name__=='__main__':
    for k in sys.argv[1:] or rows:render(k)
