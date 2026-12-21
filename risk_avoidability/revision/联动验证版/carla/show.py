"""Synchronous two-run presentation using unmodified CARLA RGB frames and projected labels."""
from pathlib import Path
import json, numpy as np, sys, gzip, os, math, subprocess
from PIL import Image, ImageFont, ImageDraw
src,dst=map(Path,sys.argv[1:3])
frames={m:np.memmap(src/(m+'.bgra'),dtype=np.uint8,mode='r',shape=(141,640,1280,4)) for m in ('noP','mean')}
runs={m:json.load(gzip.open(src/(m+'.json.gz')))for m in frames}
sensor=runs['noP']['collisions']
assert sensor and set(sensor[0][1:3])==set('RT') and not runs['mean']['collisions']
event=sensor[0][0]-runs['noP']['log'][0]['frame']
font=os.environ.get('SONG','/usr/local/share/fonts/simsun.ttc')
def text(draw,point,label,size,color,anchor='mm'):
    draw.text(point,label,fill=color,font=ImageFont.truetype(font,size),anchor=anchor)
def xpos(xyz):
    x,y,z,yaw=xyz
    yaw=math.radians(-89.841)
    right=-(x-11)*math.sin(yaw)+(y-29.64)*math.cos(yaw)
    forward=(x-11)*math.cos(yaw)+(y-29.64)*math.sin(yaw)
    depth=forward*math.cos(math.radians(80))+(28-z-1.05)*math.sin(math.radians(80))
    return int(640+640/math.tan(math.radians(50.5))*right/depth)
def render(k):
    im=Image.new('RGB',(1280,820),'#f7f8fc')
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,1280,75),fill='#172f43')
    text(draw,(30,38),'制动时机与后车追尾',36,'#ffffff','lm')
    text(draw,(530,40),'CARLA 0.9.15   Town10HD   |   四车跟驰',25,'#b6d8ef','lm')
    text(draw,(1248,38),f'{k*.05:4.2f} s',36,'#ffce68','rm')
    for m,offset in [('noP',76),('mean',418)]:
        row=runs[m]['log'][k];img=frames[m][k]
        data=Image.fromarray(img[190:462,:,2::-1])
        im.paste(data,(0,offset+62))
        shade='#9a3f24' if m=='noP' else '#006554'
        gap=row['x'][2]-row['x'][3]-4.79178
        br=row['cmd'][0]
        title='(a)  去除新增风险项' if m=='noP' else '(b)  PAIRF  计入新增风险'
        text(draw,(28,offset+32),title,28,shade,'lm')
        text(draw,(473,offset+32),'自车制动指令  %4.1f%%'%(br*25),27,'#162f45','lm')
        collision=m=='noP' and k>=event
        if collision:
            text(draw,(1250,offset+32),f'后车追尾    {event*.05:.2f} s',29,'#b22a0a','rm')
        else:
            text(draw,(1250,offset+32),'R–T 净距  %5.2f m'%gap,29,'#1e4352','rm')
        for role,color,xyz in zip(['E 自车','F 前车','R','T'],['#926108','#4a5969','#0755a7','#ae3316'],row['xyz']):
            px=xpos(xyz);dy=offset+62
            bw=51 if len(role)>1 else 23
            draw.line((px,dy+64,px,dy+94),fill='white',width=2)
            draw.rounded_rectangle((px-bw,dy+22,px+bw,dy+66),radius=6,fill=color,outline='white',width=2)
            text(draw,(px,dy+45),role,24,'white')
        x1=xpos(row['xyz'][3]);x2=xpos(row['xyz'][2])
        bar_y=offset+258
        if collision:
            draw.rounded_rectangle((x1-57,offset+156,x2+57,offset+220),radius=13,outline='#ff5c46',width=4)
        else:
            x1+=46; x2-=46
            x2=max(x1,x2)
            draw.line((x1,bar_y,x2,bar_y),fill='#fafffc',width=3)
            for x in (x1,x2):draw.line((x,bar_y-18,x,bar_y+8),fill='#fafffc',width=3)
    if k<37: label='前方 F 静止。上排自车 E 等待 0.60 s，下排自车立即制动。'
    elif k<event:label='后车 R 延迟 0.65 s 跟随自车，尾车 T 再延迟 1.25 s 响应。'
    else:label='两组自车均已停稳。下排 T 与 R 未接触，最小净距 %.2f m。'%min(r['x'][2]-r['x'][3]-4.79178 for r in runs['mean']['log'])
    text(draw,(640,790),label,26,'#283e51')
    return im
if __name__=='__main__':
    dst.mkdir(exist_ok=True)
    render(event).save(dst/'carla.png')
    if len(sys.argv)>3:sys.exit(0)
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x820','-r','20','-i','-','-vcodec','libx264','-threads','2','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dst/'carla.mp4')],stdin=subprocess.PIPE)
    for k in range(141):p.stdin.write(render(k).tobytes())
    p.stdin.close()
    assert p.wait()==0
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(dst/'carla.mp4'),'-filter_complex_threads','2','-filter_complex','fps=10,scale=1024:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle','-loop','0',str(dst/'carla.gif')],check=True)
