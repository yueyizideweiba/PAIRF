"""Renderer shared by the online instrument and the four camera recordings."""
from samples import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import cv2,ctypes as ct,subprocess,os,math,time,tempfile
cv2.setNumThreads(1)
L=ct.c_double;P=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
with tempfile.TemporaryDirectory() as tmp:
    so=tmp+'/field.so'
    subprocess.run(['g++','-shared','-fPIC','-O3','-march=native',str(HERE/'field.cpp'),'-o',so],check=True)
    kernel=ct.CDLL(so).exposure
    kernel.argtypes=[ct.c_int,ct.c_int,L,L,L,ct.c_int,ct.c_int,P,P,P,P];kernel.restype=None
def field(d,k,nr=151,nc=101,res=.30,x0=28.,y0=-15.):
    out=np.zeros((nr,nc))
    w=2**(-d['ts']/1.5);w/=w.sum()
    kernel(nr,nc,res,x0,y0,len(w),len(d['other']),np.ascontiguousarray(d['ego'][:,k]),np.ascontiguousarray(d['other'][:,:,:,k]),w,out)
    return out
@lru_cache(None)
def lanes():
    with np.load(CARLA/'Town05_lanes.npz') as f:
        roads=list(f.values())
    return [(np.r_[r.min(0),r.max(0)],r)for r in roads]
@lru_cache(None)
def font(s):
    return ImageFont.truetype(os.getenv('SONGTI','/usr/local/share/fonts/simsun.ttc'),s)
@lru_cache(1000)
def glyph(t,s,c,a,bold):
    f=font(s)
    l,h,r,b=f.getbbox(str(t),anchor=a,stroke_width=int(bold))
    pic=Image.new('RGBA',(r-l,b-h))
    ImageDraw.Draw(pic).text((-l,-h),str(t),font=f,fill=c,anchor=a,stroke_width=int(bold),stroke_fill=c)
    return pic,l,h
def word(g,x,y,t,s=23,c='#142f40',a='lm',bold=False):
    pic,l,h=glyph(t,s,c,a,bold)
    g._image.paste(pic,(int(x+l),int(y+h)),pic)
def rgb(c):return tuple(bytes.fromhex(c[1:]))
navy='#102e40';teal='#00796f';grey='#476276';gold='#ffd25c'
cc=['#ffc545','#e35d48','#529fff','#2cc4a5','#eef5fa','#ae9ada']
scores=np.array([0,.025,.08,.16,.27,.45,.75,1.])
palette=np.array([[34,60,79],[39,95,125],[26,149,165],[84,199,171],[206,224,143],[255,196,95],[247,125,63],[194,53,43]])
def col(a):return np.stack([np.interp(a,scores,row) for row in palette.T],-1).astype('uint8')
NAMES='EXYABC'
titles={'middle':'前车急刹与两侧来车','merge':'支路汇入后减速','crossing':'横穿车辆变速','left':'对向左转与并行交通','live':'自车闭环决策'}
focus={'middle':30,'merge':50,'crossing':55,'left':55}
def act(y,b):
    s='直行' if y==0 else '左移' if y<0 else '右移'
    return s+('  %.1f'%b if b else '  0.0')
def mapbase(d,camera=None):
    # Fixed world orientation (+X is up). 15 px/m. Grid registered to the observation.
    xy=d['xy'];dx,dy=xy[0,:2]
    def uv(x,y):return np.array([225+(y-dy)*15,420-(x-dx)*15])
    line=np.zeros((675,450),np.uint8);mask=line.copy()
    for (x1,y1,x2,y2),poly in lanes():
        if x1>dx+29 or x2<dx-18 or y1>dy+16 or y2<dy-16:continue
        pts=np.rint([225,420]+(poly[:,::-1]-[dy,dx])*[15,-15]).astype(np.int32)
        cv2.fillPoly(mask,[pts],255)
        cv2.polylines(line,[pts],True,125,1,cv2.LINE_AA)
    tiled=np.where(mask[:,:,None]>0,np.array([51,73,88]),np.array([16,37,51])).astype(np.uint8)
    return uv,tiled,mask,line
def drawmap(d,cam=None):
    k=int(d['k']);xy=d['xy'];x,y=xy[0,:2]
    uv,bg,mask,line=mapbase(d)
    fieldview=field(d,k)
    fieldview=cv2.remap(fieldview,np.broadcast_to((np.arange(450)/4.5).astype('f'),(675,450)),np.broadcast_to((np.arange(675)/4.5).astype('f')[:,None],(675,450)),cv2.INTER_LINEAR)
    fc=col(fieldview)
    fieldbg=np.where(mask[:,:,None]>0,fc,bg)
    for mat in [bg,fieldbg]:
        mat[:]=cv2.add(mat,np.repeat((line//2)[:,:,None],3,axis=-1))
    if cam is not None:
        z,frm,raw=cam
        camera=z['camera'];f=camera['width']/2/math.tan(math.radians(camera['fov'])/2)
        scale=f/(camera['z']-.7)
        cx=568+(y-camera['y'])*scale;cy=568-(x-camera['x'])*scale
        # Output pixels are mapped to the overhead camera at half vehicle height.
        M=np.array([[scale/15,0,cx-225*scale/15],[0,scale/15,cy-420*scale/15]])
        real=cv2.warpAffine(frm,M,(450,675),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=(17,38,50))
        valid=cv2.warpAffine(np.ones(frm.shape[:2],np.uint8),M,(450,675),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        bg=np.where(valid[:,:,None]>0,real,bg)
    def path(m,t,c,w=3,dash=False):
        pts=np.rint([uv(*v[:2])for v in t]).astype('i')
        for ii in range(0,len(pts)-1,2 if dash else len(pts)-1):
            sub=pts[ii:ii+2] if dash else pts
            cv2.polylines(m,[sub],False,(19,44,53),w+2,cv2.LINE_AA)
            cv2.polylines(m,[sub],False,rgb(c),w,cv2.LINE_AA)
    for j,tr in enumerate(d['other'][:,1,:,k]):
        path(bg,np.vstack((xy[j+1],tr[:22])),cc[j+1],2,True)
    path(bg,np.vstack((xy[0],d['ego'][:,k])),gold,5)
    for mat_i,m in enumerate([bg,fieldbg]):
        poses=xy
        if mat_i==0 and cam is not None:
            assert raw.shape[1]==3
            poses=raw
        for j,(a,b,q) in enumerate(poses):
            if mat_i==0 and cam is not None:
                px,py=np.rint(uv(a,b)).astype(int)
                if not(0<=px<450 and 0<=py<675) or valid[py,px]:continue
            corners=np.array([[2.39589,1.082],[2.39589,-1.082],[-2.39589,-1.082],[-2.39589,1.082]])
            pts=corners@np.array([[np.cos(q),np.sin(q)],[-np.sin(q),np.cos(q)]])+[a,b]
            poly=np.rint([uv(*p)for p in pts]).astype('i')
            if mat_i==0:cv2.fillPoly(m,[poly],rgb(cc[j]))
            cv2.polylines(m,[poly],True,(15,34,47),4,cv2.LINE_AA)
            cv2.polylines(m,[poly],True,rgb(cc[j]),2,cv2.LINE_AA)
            if not mat_i:cv2.line(m,tuple((.85*poly[0]+.15*poly[3]).astype('i')),tuple((.85*poly[1]+.15*poly[2]).astype('i')),(20,40,53),5)
    cv2.circle(fieldbg,(225,420),6,(11,27,38),-1,cv2.LINE_AA);cv2.circle(fieldbg,(225,420),4,(255,255,255),-1,cv2.LINE_AA)
    a,b=Image.fromarray(bg),Image.fromarray(fieldbg)
    for image in [a,b]:
        g=ImageDraw.Draw(image)
        # Place small, outlined IDs off the vehicle roof. No opaque label background.
        positions=raw if cam is not None and image is a else xy
        coords=np.array([uv(*p[:2]) for p in positions])
        placed=[]
        for j,(px,py) in enumerate(coords):
            if not(1<px<449 and 1<py<674):continue
            angle=positions[j,2]
            direction=1 if j==0 or px>225 else -1
            opts=[]
            for side in (direction,-direction):
                for u in (35,58,82):
                    for h in (0,-21,21,-45,45):
                        x=px+side*u;y=py+h
                        if not (12<x<438 and 16<y<657) or (x<114 and y>618):continue
                        if any(abs(x-xx)<25 and abs(y-yy)<33 for xx,yy in placed):continue
                        delta=coords-[x,y]
                        ax,ay=np.cos(positions[:,2]),np.sin(positions[:,2])
                        if ((np.abs(-delta[:,1]*ax+delta[:,0]*ay)<48)&
                            (np.abs(delta[:,0]*ax+delta[:,1]*ay)<27)).any():continue
                        opts.append((u+.36*abs(h)+7*(side!=direction),x,y))
            if not opts:continue
            _,x,y=min(opts)
            placed.append((x,y))
            ray=np.array([x-px,y-py])
            length=np.linalg.norm(ray)
            dx,dy=ray/length
            radius=min(36/max(.01,abs(-dy*np.cos(angle)+dx*np.sin(angle))),
                       16/max(.01,abs(dx*np.cos(angle)+dy*np.sin(angle))))
            if length>radius+12:
                line=(px+radius*dx,py+radius*dy,x-10*dx,y-10*dy)
                g.line(line,'white',3);g.line(line,'#202427',1)
            g.text((x,y),NAMES[j],anchor='mm',font=font(24),fill='#111315',stroke_width=2,stroke_fill='white')
        # Scale bar at 15 pixels per metre. Stroke twice for varying road brightness.
        for ink,thick in [('white',5),('#191c1e',2)]:
            g.line([(20,651),(20,659),(95,659),(95,651)],ink,thick)
        g.text((57,638),'5 m',font=font(22),anchor='mm',fill='#111315',stroke_width=2,stroke_fill='white')
    return a,b,float(fieldview[420,225])

ink='#202427'
sub='#53595e'
red='#a03a23'
sea='#006a70'

def clearance_plot(im,d,x0=1020,x1=1568,y0=173,y1=387):
    """At each forecast step, take the closest projected gap under the nominal response."""
    from planner import separation
    k=int(d['k'])
    gap=separation(d['ego'],d['other'][:,1]).min(0)
    samples=np.column_stack([gap[:,0],gap[:,k]])
    # The four archived scenarios use the same axes. Extend if a new run leaves this range.
    high=max(16.,4.*math.ceil(float(samples.max())/4.))
    low=min(-4.,4.*math.floor(float(samples.min())/4.))
    X=lambda t: x0+(x1-x0)*t/4.2
    Y=lambda h: y1-(y1-y0)*(h-low)/(high-low)
    g=ImageDraw.Draw(im)
    word(g,x0,140,'最小投影间隙 / m',23,ink)
    def dash(a,b,c):
        g.line((a,b,a+14,b),c,3);g.line((a+22,b,a+36,b),c,3)
    if k:
        dash(1273,140,red)
        word(g,1320,140,'续行',23,ink)
        g.line((1425,140,1461,140),sea,4);word(g,1472,140,'所选',23,ink)
    else:
        g.line((1306,140,1342,140),sea,4);word(g,1353,140,'所选与续行重合',23,ink)
    for a in np.arange(low,high+.01,4):
        y=Y(a)
        g.line((x0-5,y,x0,y),ink,2)
        word(g,x0-13,y,'%d'%a,21,ink,'rm')
        if not a:g.line((x0,y,x1,y),'#91989b',2)
    for a in range(5):
        x=X(a)
        g.line((x,y1,x,y1+6),ink,2);word(g,x,y1+21,str(a),21,ink,'mm')
    g.line((x0,y0,x0,y1,x1,y1),ink,2)
    word(g,(x0+x1)//2,y1+47,'预测时距 / s',22,ink,'mm')
    # Supersample the curves and mark physical contacts at their first nonpositive ordinate.
    layer=Image.new('RGBA',(3*(x1-x0+13),3*(y1-y0+13)))
    graph=ImageDraw.Draw(layer)
    for i,c in [(0,red),(1,sea)]:
        if i==0 and not k:continue
        pts=[(round((X(t)-x0+6)*3),round((Y(h)-y0+6)*3)) for t,h in zip(d['ts'],samples[:,i])]
        if i:graph.line(pts,c,11,joint='curve')
        else:
            length=0.
            for q,r in zip(pts,pts[1:]):
                u,v=r[0]-q[0],r[1]-q[1]
                size=math.hypot(u,v)
                start=0.
                while start<size:
                    phase=(length+start)%63
                    if phase<.00001 or phase>62.99999:phase=0.
                    if abs(phase-39.)<.00001:phase=39.
                    stop=min(size,start+((39 if phase<39 else 63)-phase))
                    if phase<39:
                        part=[(q[0]+u*t/size,q[1]+v*t/size) for t in (start,stop)]
                        graph.line(part,c,10)
                    start=stop
                length+=size
        hits=np.flatnonzero(samples[:,i]<=0)
        if hits.size:
            u,v=pts[hits[0]]
            graph.ellipse((u-15,v-15,u+15,v+15),fill=c,outline='white',width=3)
    layer=layer.resize((x1-x0+13,y1-y0+13),Image.Resampling.LANCZOS)
    im.paste(layer,(x0-6,y0-6),layer)
    return samples

def panel(d,cam=None,name='live',t=None):
    a,b,val=drawmap(d,cam)
    im=Image.new('RGB',(1600,900),'white')
    g=ImageDraw.Draw(im)
    k=int(d['k']);step=int(d['step'])
    if t is None:t=step*.05
    v=cam[0]['log'][round(t*20)]['v'][0] if cam else float(d['v'][0])
    word(g,29,34,titles[name],29,ink,'lm',True)
    word(g,440,34,'CARLA Town05',24,sub,'lm')
    word(g,1571,34,'仿真时刻 %.2f s    规划时刻 %.2f s    自车速度 %.1f m/s'%(t,step*.05,v),24,ink,'rm')
    g.line((28,62,1571,62),ink,2)
    for x,h in [(253,'（a）'+('俯视影像' if cam else '车辆观测')+'与预测轨迹'),(725,'（b）风险场暴露值'),(1273,'（c）标称响应下的车身间隙')]:
        word(g,x,94,h,26,ink,'mm')
    im.paste(a,(28,120));im.paste(b,(500,120))
    y,bk=d['actions'][k]
    tag=('向左换道' if y<0 else '向右换道' if y else '原车道')
    if bk:tag+='并制动' if y else '制动'
    elif not y:tag+='行驶'
    clearance_plot(im,d)
    word(g,1273,486,'（d）候选机动与自车选择',26,ink,'mm')
    l,r=979,1571
    g.line((l,516,r,516),ink,2)
    stepname='%d 项候选'%len(d['actions'])
    if d['primary']:
        initial=d['score']<=max(.05,d['score'].min()+1.e-8)
        reopened=bool(np.any(d['safe'] & ~initial))
        if reopened:
            assert len(d['actions'])>7 and d['safe'][6] and d['multi'][initial].min()>.99
        idx=int(d['primary'])
        xs=[1013,1106,1214,1318,1420,1530]
        for xx,txt in zip(xs,['方向','制动','对 '+NAMES[idx],'新增','总分','筛选']):
            word(g,xx,541,txt,23,ink,'mm')
        g.line((l,565,r,565),ink,1)
        if len(d['actions'])==21:pool=[0,6,8,14,16]
        elif len(d['actions'])>7:
            order=d['shared']+d['extra']+d['cost']
            pool=list(dict.fromkeys([0,6,7,7+int(order[7:14].argmin()),int(d['short'].argmin()),1,2,5,8,12]))[:5]
        else:pool=[0,1,2,4,6]
        if k not in pool:pool[-1]=k
        for i,j in enumerate(sorted(pool)):
            h=588+i*42
            off,br=d['actions'][j]
            values=['原道' if off==0 else '左移' if off<0 else '右移',
                    '%.1f'%br,'%.3f'%d['score'][j],'%.3f'%d['extra'][j],
                    '%.3f'%(d['shared'][j]+d['extra'][j]+d['cost'][j]),
                    '选定' if j==k else '保留' if d['safe'][j] else '排除']
            for xx,txt in zip(xs,values):
                word(g,xx,h,txt,24,sea if j==k else ink,'mm',j==k)
        stepname='列出 5 / %d 项'%len(d['actions'])
    else:
        # The active selector returns before scoring in the absence of a primary threat.
        word(g,1275,578,'续行预测未触发避让',27,ink,'mm')
        word(g,1275,638,'各车在标称分支下的最高分值',23,sub,'mm')
        for j,u in enumerate(d['risk'][1,:,0,:].max(0)):
            word(g,1036+j*119,688,NAMES[j+1],25,ink,'mm')
            word(g,1036+j*119,733,'%.3f'%u,25,ink,'mm')
        stepname='未启动重选'
    g.line((l,778,r,778),ink,2)
    if len(d['actions'])==7 and y:tag='左侧车道目标' if y<0 else '右侧车道目标'
    word(g,l,812,tag+'    %.1f m/s²'%bk,25,ink)
    word(g,r,812,stepname,22,sub,'rm')
    note='标称续行分值的触发阈值为 0.05。'
    if d['primary']:
        note='总分含共同项、新增项与代价。制动单位为 m/s²。'
        if reopened:
            note='初筛方案风险均超 0.99，重新考虑原道最大制动。'
        elif d['score'].min()>.05:
            note='主威胁分值均超 0.05，只比较该项最低的候选。'
    word(g,l,855,note,22,sub)
    # Identical key samples for solid ego and dashed neighbour predictions.
    for c,w in [('#30383a',7),(gold,4)]:g.line((42,829,94,829),c,w)
    word(g,107,829,'自车 E　4.2 s',22,ink)
    for i,c in enumerate(cc[1:4]):
        for color,w in [('#30383a',5),(c,3)]:g.line((263+i*20,829,276+i*20,829),color,w)
    word(g,333,829,'邻车　2.2 s',22,ink)
    word(g,253,869,'相机画幅外以路网及车身轮廓补绘' if cam else '图示轨迹对应最近一次规划',21,sub,'mm')
    bar=np.tile(col(np.linspace(0.,1.,410)),(14,1,1))
    im.paste(Image.fromarray(bar),(520,810))
    for j in range(5):
        x=520+round(409*j/4)
        g.line((x,824,x,829),ink)
        word(g,x,843,['0','0.25','0.50','0.75','1'][j],20,ink,'mm')
    g.ellipse((575,864,587,876),'white',outline=ink,width=2)
    word(g,603,870,'自车起点暴露值  %.3f'%val,22,ink)
    return im,val
if __name__=='__main__':
    f=list(frames('middle'))[6]
    z=source('middle')
    cap=cv2.VideoCapture(str(CARLA/'camera/middle/full.mp4'));cap.set(1,30)
    im,_=panel(f,(z,cap.read()[1][:,:,::-1],f['xy']),'middle')
    im.save(sys.argv[1])
