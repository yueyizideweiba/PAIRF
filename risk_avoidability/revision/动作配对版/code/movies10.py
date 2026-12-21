"""Reproject positions at every 40 ms. Stop individual replay panels at their first intersection."""
from roads10 import *
import subprocess,sys
web=Path(__file__).parent/'web'
web.mkdir(exist_ok=True)
def canvas(title):
    f=plt.figure(figsize=(width,width*9/16),dpi=1440/width,facecolor='#0c1e2c')
    f.text(.028,.937,title,fontsize=12.2,color='white',va='center')
    f.add_artist(Rectangle((.028,.041),.944,.007,color='#354757',transform=f.transFigure))
    return f
def title(f,x,s):
    f.text(x,.836,s,ha='center',va='center',color='#a5eee7',fontsize=9.3)
def line(f,x,y,s,sz=8.2,col='#f1f7fc',ha='center'):
    return f.text(x,y,s,fontsize=sz,ha=ha,va='center',color=col)
def render(f,draw,last,name,init=0):
    f.canvas.draw()
    wh=f.canvas.get_width_height()
    assert wh==(1440,810),wh
    background=f.canvas.copy_from_bbox(f.bbox)
    before=[set(u.get_children()) for u in f.axes]
    tf=set(f.get_children())
    path=str(web/(name+'.mp4'))
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1440x810','-r','25','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-threads','2','-movflags','+faststart',path],stdin=subprocess.PIPE)
    for frame in range(init,last+1):
        f.canvas.restore_region(background)
        draw(frame)
        line(f,.971,.936,'%.2f s   /   %.2f s'%(frame*.04,last*.04),10,'#f6c654','right')
        f.add_artist(Rectangle((.028,.041),.944*frame/last,.007,color='#52d5bd',transform=f.transFigure))
        for ax,ignore in zip(f.axes,before):
            items=sorted([a for a in ax.get_children() if a not in ignore],key=lambda a:a.zorder)
            for a in items:ax.draw_artist(a)
            for a in items:a.remove()
        for a in list(f.get_children()):
            if a not in tf:f.draw_artist(a);a.remove()
        n=2+(20 if frame==init else 0)+(52 if frame==last else 0)
        framebuf=f.canvas.buffer_rgba()
        for _ in range(n):p.stdin.write(framebuf)
    p.stdin.close();assert not p.wait()
    subprocess.run(['ffmpeg','-y','-v','error','-sseof','-1','-i',path,'-frames:v','1','-q:v','2',str(web/(name+'.jpg'))],check=True)
    plt.close(f);print(name,flush=True)
def heatfilm():
    f=canvas('风险场暴露值随预测时距的变化')
    c=current(T)
    axes=[];data=[]
    for j,k in enumerate([0,17]):
        x=.026+j*.485;u=f.add_axes([x,.207,.463,.583]);axes.append(u)
        title(f,x+.2315,['保持速度和方向','制动并转向'][j])
        mapview(u,c,[91.5,-31.25],21.6)
        data.append(dict(np.load(P/f'field_556_{k}.npz')))
    cb=f.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap=tide),cax=f.add_axes([.665,.117,.3,.023]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7,colors='white',pad=1,length=2)
    line(f,.027,.119,'环岛实测起点　自车 556　｜　颜色表示沿途接近程度',8,ha='left')
    def draw(n):
        for j,(u,k,d) in enumerate(zip(axes,[0,17],data)):
            t=n-1;v=d['heat'][t]
            u.imshow(v,origin='lower',extent=d['extent'],cmap=tide,vmin=0,vmax=1,interpolation='bilinear',alpha=.78*(1-np.exp(-v/.095)),zorder=2)
            for i,off in {558:(-22,-5),560:(21,-4),555:(-22,20),557:(21,9),559:(-21,-9),556:(-29,-14)}.items():
                actor(u,c,i,off,co=(ego if i==556 else target if i==557 else plum if i==555 else aux),edge=ego if i==556 else 'white')
            track(u,np.vstack([c.center,c.xy[0,k,:n]]),ego,lw=1.65)
            scale(u,21.6)
    render(f,draw,75,'field',1)
def replayfilm():
    f=canvas('同一次环岛交会，三种自车机动')
    c=current(turn);d,stops=timeline(c);axes=[]
    for j,title0 in enumerate(['保持','制动与大幅转向','制动与小幅转向']):
        x=.018+j*.325
        title(f,x+.157,title0)
        u=f.add_axes([x,.275,.314,.504]);axes.append(u)
        mapview(u,c,[91.5,-35.5],23.6);scale(u,23.6)
    line(f,.5,.116,'自车 556 按假设机动行驶，邻车沿记录轨迹回放。各画面停在首次相交或 3 s。',8.25,col='#bccee0')
    def draw(frame):
        for j,u in enumerate(axes):
            current=min(frame,stops[j]+1)
            t=current-1
            k=actions[j]
            for i in [555,557,559,556]:
                v=c.cur[i]
                q,ang=(c.xy[0,k],c.yaw[0,k]) if i==556 else (c.gt[i][:,:2],c.gt[i][:,2])
                path=np.vstack([v.position,q[:current]])
                pos=path[-1]
                if i!=559:track(u,path,ego if i==556 else cyan if i==557 else WHT,['-','--',':'][[556,557,555].index(i)],1.25,False)
                edge='#ff6747' if j<2 and i in [556,555+j*2] and t==stops[j] else WHT
                off={555:(-16,22) if pos[0]>82 else (-5,-20),557:(12,15),559:(-16,-13),556:(-24,-8)}[i]
                actor(u,c,i,off,co=(ego if i==556 else target if i==557 else plum if i==555 else aux),edge=edge,pos=pos,yaw=ang[t] if current else v.yaw)
            msg='%.2f s'%(.04*current)
            if t==stops[j]:msg+='　'+['与 555 接触','与 557 接触','全程分离'][j]
            line(f,.175+j*.325,.216,msg,8.6,col='#ffac81' if t==stops[j] and j<2 else '#e9f5ff')
    render(f,draw,75,'replay')
def simulator(aware):
    f=canvas('后车能否自行发现横穿车' if aware else '只改变自车动作，后车会怎样响应')
    trails=[np.load(P/('trace_'+key+'.npz')) for key in (['occluded_61','aware_61'] if aware else ['cross_413','cross_413'])]
    rows=[1,1] if aware else [1,2];axes=[]
    for j,s in enumerate(['后车只跟驰','后车自行避让'] if aware else ['自车大幅转向','自车制动并小幅转向']):
        top=.864-j*.377
        line(f,.026,top-.015,s,8.8,col='#abefe2',ha='left')
        u=f.add_axes([.025,top-.334,.95,.276]);axes.append(u)
    line(f,.5,.101,'两次自车指令相同，后车自行选择是否减速。' if aware else '黄车 E 是唯一受控车辆。白车 R 选择跟驰对象，绿车 C 自行判断是否通过。',8.05,col='#e2f0fc')
    def draw(n):
        for j,(a,u,row) in enumerate(zip(trails,axes,rows)):
            t=min(n,a['stop'][row]);q=a['q'][row];p=q[t]
            L,R=(-19,82) if aware else (-17,62)
            h=.276*9/16*(R-L)/1.9
            # Draw a fixed metric road with direction indicators at the boundary.
            for o in [1,2,3,0]:
                x,y=p[o,:2]
                off=[(-17 if x>R-8 else 12,12 if y>1 else 17),(-19,17),(-18,17),(20,16)][o]
                veh(u,q,t,o,off,7.55,txt=['自车 E','前车 F','后车 R','横穿车 C'][o],bad=(t==a['stop'][row] and a['g'][row,t,5]<=0 and o in [2,3]))
            if p[3,1]<-h+.65:note(u,(p[3,0]-L)/(R-L),.105,'C 距交会点 %.1f m'%abs(p[3,1]),WHT,7.6,'center')
            gap=a['g'][row,t,5]
            msg='R 与 C 首次接触　%.2f s'%(t*.04) if gap<=0 else 'R 与 C 投影间隙　%.2f m'%gap
            line(f,.975,.849-.377*j,msg,8.7,'#ffac81' if gap<=0 else '#f6d890','right')
    for u,a in zip(axes,trails):
        L,R=(-19,82) if aware else (-17,62)
        junction(u,a['q'][0,0,3,0],L,R,.276*9/16*(R-L)/1.9)
        scale(u,(R-L)/2)
    render(f,draw,121 if aware else 125,'yield' if aware else 'cascade')
if __name__=='__main__':
    for name in sys.argv[1:]:
        {'field':heatfilm,'replay':replayfilm,'yield':lambda:simulator(True),'cascade':lambda:simulator(False)}[name]()
