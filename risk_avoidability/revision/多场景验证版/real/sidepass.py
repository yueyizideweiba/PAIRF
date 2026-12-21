"""Pairwise fixed-neighbour replay corresponding to Fig. 6, with original tracks shown separately."""
from fig6 import p,h,xy,heading,dims,root,meta,out,outline,gap
from natural import *
from shapely.geometry import Polygon
from shapely.ops import nearest_points
def export():
 bg=np.array(Image.open(root/'78_background.png').convert('RGB'))
 sc=float(meta.orthoPxToMeter)*6
 paths=np.concatenate([p[434][None],np.concatenate([np.tile(p[434][0],(3,1,1)),xy[1]],axis=1)])
 angles=np.concatenate([h[434][None],np.concatenate([np.tile(h[434][0],(3,1)),heading[1]],axis=1)])
 gaps=np.array([gap(X[1:],Y[1:]) for X,Y in zip(paths,angles)])
 first=[np.flatnonzero(q<=0)[0]+1 if min(q)<=0 else 9999 for q in gaps]
 assert first==[9999,53,70,9999]
 W,H=1440,1040
 bw,bh=1090,218;zoom=bw/52
 def frame(k):
  im=Image.new('RGB',(W,H),'#eff3f5');draw=ImageDraw.Draw(im)
  draw.rectangle((0,0,W,78),fill=dark)
  text(draw,(24,39),'制动时的转向幅度如何改变接触结果？',31,'white')
  text(draw,(W-25,40),f'exiD 78  /  1/3 倍速  /  第 {12025+k} 帧   {k/25:.2f} s',24,'#e0f0f7','rm')
  q=p[432][k]
  cx,cy=(q+paths[0,k])/2
  cy-=.32
  sx=sc*zoom
  warp=np.array([[sx,0,bw/2-cx*zoom+sx*.5],[0,sx,bh/2+cy*zoom+sx*.5]])
  base=Image.fromarray(cv2.warpAffine(bg,warp,(bw,bh),flags=cv2.INTER_LINEAR))
  def pix(x,y):return round(bw/2+(x-cx)*zoom),round(bh/2-(y-cy)*zoom)
  for i,(title,sub) in enumerate([('实测轨迹','自车和货车均按原记录行驶'),('仅制动','自车保持原行进方向'),('制动并小幅转向','横向加速度参数 1.8 m/s²'),('制动并大幅转向','横向加速度参数 3.5 m/s²')]):
   row=85+i*223
   hit=k>=first[i]
   color='#a23e20' if hit else [ink,sea,sea,sea][i]
   draw.rectangle((0,row,W,row+bh-1),fill='#f9eae3' if hit else '#ffffff')
   draw.rectangle((0,row,6,row+bh-1),fill=color)
   text(draw,(23,row+36),title,30,color)
   text(draw,(23,row+77),sub,21,slate)
   text(draw,(23,row+126),'投影间隙',21,ink)
   text(draw,(bw*-1+W-28,row+126),f'{gaps[i,k-1]:+.2f} m' if k>0 else '初始位置',25,color,'rm')
   desc=f'{first[i]*.04:.2f} s 首次相交' if hit else '全程分离' if k==75 else '当前分离'
   text(draw,(23,row+175),desc,25,color)
   panel=base.copy();d=ImageDraw.Draw(panel)
   shapes=[]
   for j,(actor,centers,dirs,key,c) in enumerate([(432,p[432],h[432],'truck','#a4f0ff'),(434,paths[i],angles[i],'gold',yellow)]):
    pos,hd=centers[k],dirs[k]
    hist=[pix(*pt) for pt in centers[max(0,k-40):k+1]]
    if len(hist)>1:d.line(hist,fill=dark,width=6);d.line(hist,fill=c,width=3)
    L,w=dims[actor]
    u,v=pix(*pos)
    sprite=scaled(key,round(L*zoom),round(w*zoom)).rotate(np.degrees(hd),expand=True,resample=Image.Resampling.BICUBIC)
    panel.paste(sprite,(u-sprite.width//2,v-sprite.height//2),sprite)
    vertices=outline(pos,hd,L,w)
    shapes.append(Polygon(vertices))
    points=[pix(*pt) for pt in vertices]
    d.line(points,fill=dark,width=5,joint='curve');d.line(points,fill=c,width=3,joint='curve')
    anchor='rm' if j else 'lm'
    x=u-58 if j else min(bw-145,u+215)
    y=int(np.clip(v+(-24 if j else 0),19,bh-20))
    cap='自车 434' if j else '货车 432'
    if not j:
     x=u+38;y=v+9;anchor='mm'
    text(d,(x,y),cap,24,c,anchor,dark)
   assert (not shapes[0].disjoint(shapes[1]))==hit
   if hit:
    intersect=shapes[0].intersection(shapes[1]);d.polygon([pix(*pt) for pt in intersect.exterior.coords],fill='#ff6c38',outline='#7e270a',width=2)
   elif i in (2,3) and k>50:
    a,b=[pix(*r.coords[0]) for r in nearest_points(*shapes)]
    d.line((a,b),fill=dark,width=5);d.line((a,b),fill='white',width=2)
    for x,y in (a,b):d.ellipse((x-3,y-3,x+3,y+3),fill='white',outline=dark)
   d.line((24,bh-25,24+5*zoom,bh-25),fill=dark,width=7)
   d.line((24,bh-25,24+5*zoom,bh-25),fill='white',width=3)
   text(d,(34+5*zoom,bh-25),'5 m',18,'white','lm',dark)
   im.paste(panel,(W-bw,row))
  draw.rectangle((0,978,W,H),fill=dark)
  text(draw,(20,1009),'下三行固定货车实测轨迹，假设自车延迟 1.1 s 后以 6 m/s² 制动。橙色表示车身包络相交，未模拟碰撞后的运动。',22,'white')
  return im
 if '--preview' in sys.argv:
  for k in [0,52,75]:
   frame(k).save('/tmp/plate25/s'+str(k)+'.jpg',quality=93)
  return
 proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1440x1040','-r','25/3','-i','-','-an','-pix_fmt','yuv420p','-threads','1','-crf','16','-movflags','+faststart',str(out/'sidepass.mp4')],stdin=subprocess.PIPE)
 for k in range(76):
  im=frame(k);img=im.tobytes()
  if k==75:im.save(out/'sidepass.png')
  for _ in range(1+(16 if k==75 else 5 if k==0 else 0)):proc.stdin.write(img)
 proc.stdin.close();assert proc.wait()==0
 subprocess.run(['ffmpeg','-loglevel','error','-y','-threads','1','-i',str(out/'sidepass.mp4'),'-filter_complex_threads','1','-filter_threads','1','-vf','scale=1080:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4','-loop','0',str(out/'sidepass.gif')],check=True)
if __name__=='__main__':export()
