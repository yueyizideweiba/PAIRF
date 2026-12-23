from visualize import *
def comparison():
    W,H=786,716
    gap=18
    out=Image.new('RGB',(W*3+gap*2,H+175),'white')
    d=ImageDraw.Draw(out)
    items=[
     (90,(596,365),2.22,'（a）车道内制动','4.50 s','自车 E 制动后仍追尾 X',
        [(0,(158,26)),(1,(-121,0)),(3,(119,45)),(2,(-124,26))]),
     (61,(589,494),2.22,'（b）短时侧向检查','3.05 s','E 向左避让，被后方 Y 追及',
        [(0,(-143,-20)),(1,(0,-110)),(2,(-112,41)),(3,(122,-10))]),
     (75,(594,402),2.22,'（c）多车风险重选','3.75 s','E 制动右移，在 A 后方通过',
        [(0,(151,30)),(1,(-98,54)),(2,(-113,-8)),(3,(121,0))])]
    for i,(t,center,scale,head,stamp,foot,tags) in enumerate(items):
        x=(W+gap)*i
        z,video=load('middle',PROFILES[i]);video.set(1,t);s,img=video.read();assert s
        pic,p=transform(img,project(z),center,scale,W,H)
        q=ImageDraw.Draw(pic)
        trace(q,p,t,[0,1,2,3],scale)
        for index,delta in tags:
            loc=p[t,index]
            print(i,index,loc,loc+delta)
            marker(q,loc,loc+delta,index,40)
        q.rectangle((0,0,W-1,H-1),outline='#BCC6D1',width=2)
        out.paste(pic,(x,84))
        label(d,(x,41),head,48,DARK,'lm',1)
        label(d,(x+W-6,41),stamp,46,DARK,'rm',1)
        label(d,(x+W/2,H+132),foot,44,DARK,'mm',1)
        video.release()
    out.save('comparison.png',dpi=(350,350))
    out.save('comparison.pdf',resolution=350)
    out.thumbnail((1300,600));out.save('mini.png')
if __name__=='__main__':comparison()
