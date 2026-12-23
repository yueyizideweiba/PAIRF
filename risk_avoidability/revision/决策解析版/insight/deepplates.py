"""Rebuild the two DeepAccident replay plates with the frozen data and clock.

Usage: python -B insight/deepplates.py /path/to/deepaccident-cache
Cache subdirectories are tracks/ and geo/. Only the six required inputs are
read from the cache. The selection results come from crash/deepaccident.
"""
from pathlib import Path
import argparse
from functools import lru_cache
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Point, Polygon, box, LineString

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SRC = ROOT/'crash'/'deepaccident'
CASES = (('Town04_2_34_a', 5047, 5046, None), ('Town07_1_06_n', 4049, 4044, 4054))
INK = '#202427'
SUB = '#41484e'
RED = '#913322'
@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get('SONGTI', '/usr/local/share/fonts/simsun.ttc'), size)

def verify_cache(cache):
    refs = dict(reversed(line.split()) for line in (ROOT/'audit/carla/deep_source.sha256').read_text().splitlines())
    for uid, *_ in CASES:
        town = uid.split('_')[0]
        for key in ('tracks/'+uid+'.csv.gz', 'geo/'+town+'.npz', 'geo/'+town+'_lines.npz'):
            raw=(cache/key).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=refs[key]:
                raise ValueError('Archived source differs: '+key)

def prepare(r, cache):
    for key in ('tracks', 'geo'):
        (r/key).symlink_to(cache/key, target_is_directory=True)
    for key in ('direction.csv', 'assets'):
        (r/key).symlink_to(SRC/key, target_is_directory=key=='assets')
    os.chdir(r)
    sys.path.insert(0,str(SRC))

def tag(draw, xy, msg, size, fill=INK, anchor='mm', halo=0):
    draw.text(tuple(xy), msg, fill=fill, font=font(size), anchor=anchor,
              stroke_width=halo, stroke_fill='white')

def labels(draw, targets, footprints, w, h, u):
    """Route near-horizontal leaders to the body edge, avoiding other cars."""
    occupied = [poly.buffer(2*u) for poly in footprints.values()]
    for rank, ident, origin, extra in targets:
        msg = ('自车 ' if rank == 0 else '') + str(ident)
        ww = font(23*u).getlength(msg) + 8*u
        hh = 29*u
        priority = 1 if (rank == 0 or rank == 2) else -1
        options = []
        for side in (priority,-priority):
            for offset in (0,-32,32,-54,54,-79,79):
                centre = origin + [side*(ww/2+extra+22*u), offset*u]
                centre = np.clip(centre,[ww/2+4*u,hh/2+4*u],[w-ww/2-4*u,h-hh/2-4*u])
                x,y = centre
                rect = box(x-ww/2,y-hh/2,x+ww/2,y+hh/2)
                delta = centre-origin
                norm = np.linalg.norm(delta)
                if norm < ww/2 + 5*u:continue
                line = LineString((origin,centre)).difference(footprints[ident].buffer(u)).difference(rect)
                outside = sum(q.intersection(rect).area for q in occupied)/(u*u)
                crossing = sum(q.intersection(line).length for q in occupied)/u
                score = outside*10+crossing*4+abs(offset)*.35+17*(side!=priority)+norm/u*.03
                options.append((score, centre, rect, line))
        if not options:raise ValueError(('label outside plate',ident))
        _,pos,rect,leader = min(options, key=lambda x:x[0])
        occupied.append(rect)
        if not leader.is_empty and leader.geom_type=='LineString':
            draw.line(list(leader.coords),fill='white',width=3*u)
            draw.line(list(leader.coords),fill=INK,width=u)
        tag(draw,pos,msg,23*u,halo=2*u)

def plate(c, t, u=2):
    from viewer import art, parts, get_pose, corners, gap
    w,h,gutter,top,bottom=np.array((500,490,11,60,57))*u
    center,rad=c.view(t)
    s=w/rad
    def pt(xy):return (np.asarray(xy)-center)*s+[w/2,h/2]
    def pts(xy):return list(map(tuple,pt(xy)))
    def lw(m):return max(u,int(s*m))
    out=Image.new('RGB',(3*w+2*gutter,h+top+bottom),'white')
    header=ImageDraw.Draw(out)
    base=Image.new('RGB',(w,h),'#e4e9e1')
    d=ImageDraw.Draw(base)
    for poly in parts(c.area):
        d.polygon(pts(poly.exterior.coords),fill='#68747d',outline='#fffdeb',width=lw(.22))
        for hole in poly.interiors:
            if Polygon(hole).area>.55:
                d.polygon(pts(hole.coords),fill='#d2dccd',outline='#fffdeb',width=lw(.18))
    for coords,col,l in c.lines:
        d.line(pts(coords),fill='#e5c776' if col=='Yellow' else '#cdd5d4',width=lw(min(.20,max(.085,l))))
    focus=c.ids
    for j,(path,end,hitid,mingap) in enumerate(c.paths):
        i=min(end,t)
        hit=hitid if t>=end else None
        x0=j*(w+gutter)
        panel=base.copy()
        d=ImageDraw.Draw(panel)
        record=c.bodies[c.bodies.f==c.n0+i]
        for ind,ident in enumerate(focus):
            if ident==c.ego:track=path[:i+1,:2]
            else:track=c.bodies[(c.bodies.id==ident)&(c.bodies.f<=c.n0+i)].sort_values('f')[['x','y']].values
            col=['#ffbf4e','#18689a','#78331f'][ind]
            if len(track)>1:
                d.line(pts(track),fill='#f7eac5' if ind==0 else '#d3ecf9',width=lw(.32))
                d.line(pts(track),fill=col,width=lw(.16))
            for x,y in pt(track[::5]):
                r=lw(.11)
                d.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=col,width=u)
        footprints={}
        names=[]
        def actor(ident,pose,L,M,kind):
            loc=pt(pose[:2])
            x,y=loc
            ang=pose[2]
            if x < -s*L or x > w+s*L or y <-s*L or y>h+s*L:return
            body=corners(pose[:2],ang,L,M)
            footprints[ident]=Polygon(pt(body))
            if kind in ('pedestrian','cyclist'):
                a=max(lw(.2),round(s*M*.5))
                d.ellipse((x-a,y-a,x+a,y+a),fill='#af789c',outline='white',width=u)
                return
            name='gold' if ident==c.ego else ('blue' if ident==c.partner else 'white')
            if kind=='truck':name+='_t'
            icon=art(name,int(L*s),int(M*s)).rotate(-np.rad2deg(ang),resample=Image.Resampling.BICUBIC,expand=True)
            if ident in focus:
                rank=focus.index(ident)
                d.line(pts(np.vstack([body,body[:1]])),fill=['#ffe2a5','#acd9f3','#ffe6ce'][rank],width=max(u,lw(.095)))
                names.append((rank,ident,loc,max(abs(pt(body)[:,0]-x))))
            panel.paste(icon,(int(round(x-icon.width/2)),int(round(y-icon.height/2))),icon)
        for r in record.itertuples():actor(r.id,get_pose(r),r.L,r.W,r.cls)
        actor(c.ego,path[i],c.e.L,c.e.W,c.e.cls)
        if hit:
            shape=footprints[c.ego].intersection(footprints[hit])
            assert not shape.is_empty
            x,y=shape.centroid.coords[0]
            radius=13*u
            for col,wd in [('white',5),(RED,3)]:
                d.ellipse((x-radius,y-radius,x+radius,y+radius),outline=col,width=wd*u)
            for sign in [-1,1]:
                d.line((x-radius*.48,y+sign*radius*.48,x+radius*.48,y-sign*radius*.48),fill=RED,width=3*u)
            footprints[-1]=Point(x,y).buffer(radius+2*u)
        labels(d,sorted(names),footprints,w,h,u)
        out.paste(panel,(x0,top))
        title='（'+'abc'[j]+'）'+('原始轨迹','固定制动 6 m/s²','重选制动 4 m/s²')[j]
        tag(header,(x0,27*u),title,25*u,anchor='lm')
        tag(header,(x0+w-6*u,27*u),'%.1f s'%(i/10),23*u,SUB,'rm')
        header.line((x0,51*u,x0+w,51*u),INK,u)
        if hit:
            foot='与 '+str(hit)+' 车相交'
        elif t>=c.early:foot='最小投影间隙  %.2f m'%mingap
        else:
            near_gap=min([float(gap(*path[i],c.e.L,c.e.W,r.x,r.y,r.yaw,r.L,r.W)) for r in record.itertuples()])
            stage=['预警前','确认风险','制动中'][int(c.start+i>=c.warn)+int(c.start+i>=c.run)]
            if j==0:stage='原轨迹'
            elif c.start+i>=c.run and i>1 and np.linalg.norm(path[i,:2]-path[i-1,:2])<.01:stage='已停车'
            foot=stage+'    投影间隙 %.2f m'%near_gap
        tag(header,(x0+w/2,h+top+26*u),foot,24*u,RED if hit else INK)
    return out

def emit(spec, preview):
    from viewer import Scene
    c=Scene(*spec)
    assert [p[1] for p in c.paths]==([37,38,38] if c.town=='Town04' else [47,41,47])
    assert c.run-c.n0==17
    assert c.head=='重选后制动 4 m/s²'
    dest=OUT/('deep_'+c.uid)
    still=plate(c,c.early)
    still.save(dest.with_suffix('.png'),dpi=(450,450))
    if preview:return
    ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1522x606','-r','5','-i','-','-an','-threads','2','-vcodec','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(dest.with_suffix('.mp4'))],stdin=subprocess.PIPE)
    frames=[]
    for t in range(c.early+1):
        img=plate(c,t).resize((1522,606),Image.Resampling.LANCZOS)
        for _ in range(4 if t==0 else 10 if t==c.early else 1):ff.stdin.write(img.tobytes())
        frames.append(img.resize((1064,424),Image.Resampling.LANCZOS))
    ff.stdin.close()
    assert ff.wait()==0
    frames[0].save(dest.with_suffix('.gif'),save_all=True,append_images=frames[1:],duration=[800]+[200]*(len(frames)-2)+[2000],loop=0,optimize=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    cache=args.cache.resolve()
    verify_cache(cache)
    origin=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            prepare(Path(tmp),cache)
            for spec in CASES:emit(spec,args.preview)
        finally:
            os.chdir(origin)

if __name__=='__main__':main()
