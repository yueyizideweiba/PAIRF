from art import *
import os,gzip,cv2
v=Path(__file__).resolve().parent
src=Path(os.environ['D'])/'carla'
fig=plt.figure(figsize=(width,1.94))
logs={}
for idx,(k,co) in enumerate([('noP','#aa462b'),('mean','#006952')]):
    b=fig.add_axes([0,.494*(1-idx),.607,.478])
    r=json.load(gzip.open(src/(k+'.json.gz')))
    rows=logs[k]=r['log']
    if idx==0:
        frame=r['collisions'][0][0]-rows[0]['frame'];assert frame==85
    else:assert not r['collisions']
    movie=cv2.VideoCapture(str(src/(k+'.mp4')))
    assert int(movie.get(cv2.CAP_PROP_FRAME_COUNT))==141
    movie.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,img=movie.read();movie.release();assert ok
    b.imshow(img[:,:,::-1])
    b.set(xlim=(630,1240),ylim=(392,260));b.axis('off')
    def x0(xyz):
        x,y,z,_=xyz; t=np.deg2rad(-89.841)
        r=-(x-11)*np.sin(t)+(y-29.64)*np.cos(t)
        f=(x-11)*np.cos(t)+(y-29.64)*np.sin(t)
        return 640+640/np.tan(np.deg2rad(50.5))*r/(f*np.cos(np.deg2rad(80))+(28-z-1.05)*np.sin(np.deg2rad(80)))
    pos=[x0(pt) for pt in rows[frame]['xyz']]
    for lab,x in zip(['E','F','R','T'],pos):
        b.text(x,276,lab,ha='center',va='center',color='white',fontsize=8,path_effects=[pe.withStroke(linewidth=1.3,foreground=ink)])
    b.text(633,372,['(a)  去 P','(b)  均值 P'][idx],ha='left',va='center',color='white',fontsize=7.6,bbox=dict(facecolor=co,edgecolor='none',pad=1.7))
    b.text(1229,375,'4.25 s',ha='right',va='center',color='white',fontsize=7.6,path_effects=[pe.withStroke(linewidth=1.2,foreground=ink)])
    if idx==0:
        b.add_patch(Circle(((pos[2]+pos[3])/2,318),19,fc='none',ec='#ffdc68',lw=1.2))
    else:
        l,g=pos[3]+36,pos[2]-36
        b.plot([l,l,g,g],[344,351,351,344],lw=.92,c='white')
        b.text((l+g)/2,370,'1.91 m',ha='center',va='center',color='white',size=7.4,path_effects=[pe.withStroke(linewidth=1.3,foreground=ink)])
a=fig.add_axes([.686,.195,.299,.634])
for k,c,style,lab in [('noP','#a3421f','--','去 P'),('mean','#006952','-','均值 P')]:
    vals=np.array([t['cmd'][0] for t in logs[k][:86]])*25
    a.step(np.arange(len(vals))*.05,vals,where='post',color=c,lw=1.16,ls=style,label=lab)
a.set(xlim=(-.02,4.28),ylim=(-4,105),xticks=range(5),yticks=[0,25,50,75,100],xlabel='时间 / s',ylabel='自车制动指令 / %')
a.set_title('(c)  制动起始时刻与强度',fontsize=8.2,pad=7)
a.grid(axis='y')
a.legend(loc='lower left',bbox_to_anchor=(.19,.04),handlelength=1.6,borderaxespad=.15,fontsize=7.1)
for ext in ('svg','pdf','png'):fig.savefig(v/'figures'/('carplate21.'+ext),dpi=355)
