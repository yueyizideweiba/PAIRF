"""Synchronized comparison of physical CARLA trajectories in Town05."""
from visualize import *
from check import footprint
import shapely
THEME='#122F45'
PANELW=492; PANELH=604
WIDTH=1540;HEIGHT=852
TITLES={
 'left':'左转来车加速驶入路口',
 'crossing':'横穿车加速后减速',
 'merge':'支路汇入后急刹',
 'middle':'前车急刹与左后方快车'}
HEADS=['（a）车道内制动','（b）短时侧向检查','（c）多车风险重选']
CAP={
'middle':[(0,'E 与 X 同向跟驰。左后方 Y 正在加速接近。'),(20,'X 开始急刹。三种策略此时尚未分歧。'),(30,'Y 落后 12.5 m，速度高出 5.3 m/s。短时检查选择向左避让。'),(45,'中图 Y 也已开始制动。右图 E 减速向右，准备跟在 A 后。'),(61,'中图 Y 追及 E。右图 Y 从左侧通过，E 与 X 拉开横向间距。'),(90,'左图制动后仍低速追尾。右图 E 跟在 A 后，已从右侧绕过 X。')],
'merge':[(0,'X 从支路转入，Y 从 E 的右后方靠近。'),(38,'X 并入后急刹。E 可留在车道内制动，也可向右移动。'),(50,'中图 E 向右移动，右图与左图都留在原车道内制动。'),(65,'中图 Y 为 E 制动，但剩余的间距不足。'),(74,'中图 E 与 Y 接触。左、右两图都减速跟随 X。')],
'crossing':[(0,'E 提前减速。X 从左侧接近路口，Y 在 E 左后方。'),(20,'X 加速横穿，三列中的自车均在原车道减速接近。'),(43,'X 随后减速，E 需要再次判断何时通过路口。'),(60,'中图 E 开始左移。右图 E 留在车道内继续制动。'),(83,'中图 E 与 Y 接触。另两列让 X 先行，避开了侧后方的 Y。')],
'left':[(0,'对向 X 准备左转，E 与左前方 Y 接近路口。'),(20,'X 加速进入左转弯道，随后因交叉风险减速。'),(55,'中、右两列跟在 Y 后方左移，左图仍在原车道制动。'),(90,'三组均未接触。变道使 E 更接近 Y，换来更大通行距离。')]}
CAP['middle'][0]=(0,'E 与 X 同向跟驰。Y 正从左后方快速接近。')
class View:
    def __init__(self,name,mode):
        z,self.player=load(name,mode)
        self.name=name; self.mode=mode
        self.coords=project(z);self.log=z['log']
        self.crash=(z['collisions'][0][0]-self.log[0]['frame']) if z['collisions'] else 999
        self.pair=''.join(sorted(z['collisions'][0][1:3])) if z['collisions'] else ''
        poly=footprint(np.array([s['xyz'] for s in self.log]),z['boxes'])
        self.gaps=shapely.distance(poly[:,0,None],poly[:,1:])
        self.stop_frame=None
    def frame(self,t,guide):
        ok,img=self.player.read();assert ok
        if t>self.crash:return self.stop_frame
        if self.name=='middle':
            x=584
            zoom=1.30
            y=np.clip(guide[t,0,1]-18,240,901)
        elif self.name=='merge':
            x=573
            zoom=1.15
            y=np.clip(guide[t,0,1]-65,268,868)
        else:
            x=586.
            zoom=min(1.16,.76+.40*max(0,min(1,(t-11)/39)))
            y=.5*(guide[t,0,1]+guide[t,1,1])
            y=np.clip(y,305/zoom+1,1135-305/zoom)
        pic,p=transform(img,self.coords,(x,y),zoom,PANELW,PANELH)
        draw=ImageDraw.Draw(pic)
        ids=[0,1,2,3] if self.name=='middle' else [0,1,2]
        trace(draw,p,t,ids,zoom)
        # Orient the labels to avoid neighbouring roofs and connect them to
        # the projected vehicle centre. Do not draw future paths.
        taken=[]
        for i in ids:
            u,v=loc=p[t,i]
            if not (8<=u<PANELW-8 and 10<v<PANELH-10):continue
            if self.name=='middle':
                direction=[1,-1,-1,1][i]
                if i==0 and self.mode=='one' and 45<=t<=61:direction=-1
            elif self.name=='merge':
                direction=[-1,-1,1][i]
            else:
                direction=1 if (i==0 or (i==1 and u>200)) else -1
            opts=[]
            for side in (direction,-direction):
                for length in (72,96,122):
                    for dy in ([0,-42,42,-70,70] if i!=1 else [-30,-60,0,30,60]):
                        pt=loc+(length*side,dy)
                        a,b=pt
                        if a<21 or a>PANELW-21 or b<20 or b>PANELH-20:continue
                        if any(abs(c-a)<40 and abs(d-b)<38 for c,d in taken):continue
                        if any(abs(c-a)<35 and abs(d-b)<48 for c,d in p[t]):continue
                        line=loc+(pt-loc)*np.linspace(.15,1,9)[:,None]
                        overlap=sum(np.min(((line[:,0]-c)/17)**2+((line[:,1]-d)/32)**2)<1 for j,(c,d) in enumerate(p[t]) if j!=i)
                        opts.append((overlap*150+length+abs(dy)*.35+45*(side!=direction),pt))
            if not opts: continue
            tag=min(opts,key=lambda a:a[0])[1];taken.append(tag)
            marker(draw,loc,tag,i,25,False)
        if t==self.crash:self.stop_frame=pic
        return pic
    def description(self,t):
        if t>=self.crash:
            return 'E 与 '+self.pair[-1]+' 接触',f'首碰定格   {self.crash/20:.2f} s','#992417'
        current=self.log[t];lateral=current['err'][0];speed=current['v'][0]
        braking=current['cause'][0]=='brake'
        if abs(current['lat'])>.02:
            if abs(lateral)>3.35:move='沿新车道行驶'
            elif braking:move='制动并'+('左移' if current['lat']<0 else '右移')
            else:move='向左移动' if current['lat']<0 else '向右移动'
        elif braking:move='直行制动'
        else:move='沿原车道行驶'
        return f'{move}    {speed:.1f} m/s',f'自车与邻车最小净距  {self.gaps[t].min():.2f} m',THEME
def film(name):
    views=[View(name,m) for m in PROFILES]
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}','-framerate','10','-i','-','-c:v','libx264','-threads','2','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',name+'.mp4'],stdin=subprocess.PIPE)
    for t in range(136):
        canvas=Image.new('RGB',(WIDTH,HEIGHT),'#F6F8FA');d=ImageDraw.Draw(canvas)
        d.rectangle((0,0,WIDTH,62),fill=THEME)
        label(d,(20,31),TITLES[name],31,'white','lm',1)
        label(d,(515,31),'自车 E（黄）  前车或来车 X（红）  邻道车 Y（蓝）',23,'#F5F8FA','lm')
        label(d,(WIDTH-22,31),f'{t/20:.2f} s',32,'white','rm',1)
        for j,v in enumerate(views):
            x=17+(PANELW+15)*j
            label(d,(x+PANELW/2,91),HEADS[j],27,THEME,'mm',1)
            panel=v.frame(t,views[2].coords);canvas.paste(panel,(x,116))
            action,metric,col=v.description(t)
            label(d,(x+PANELW/2,744),action,26,col,'mm',1)
            label(d,(x+PANELW/2,778),metric,23,col)
        d.line((17,803,1523,803),fill='#B7C8D4',width=2)
        label(d,(17,827),[msg for f,msg in CAP[name] if t>=f][-1],24,THEME,'lm')
        label(d,(WIDTH-22,827),'CARLA  Town05     0.5 倍速     实线为行驶历史',22,'#274656','rm')
        if t in (0,16,30,43,61,67,74,83,90,105,135):
            Path('frames').mkdir(exist_ok=True)
            canvas.save('frames/'+name+'_%03d.jpg'%t,quality=94,subsampling=0)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close();assert proc.wait()==0
    for v in views:v.player.release()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-threads','1','-i',name+'.mp4','-filter_complex_threads','1','-filter_complex','scale=1100:-2:flags=lanczos,split[t][p];[p]palettegen=stats_mode=full:reserve_transparent=1[pal];[t][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',name+'.gif'],check=True)
    print(name,'done',flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or TITLES:film(n)
