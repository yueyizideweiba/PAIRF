import cv2,sys,numpy as np,os,json,gzip,csv
from pathlib import Path
from PIL import Image
from media import cases
rows=[]
for k,(name,title,methods,split,stop) in cases.items():
 base=Path('media')/k
 assert base.with_suffix('.png').is_file()
 video=cv2.VideoCapture(str(base.with_suffix('.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
 fps=video.get(cv2.CAP_PROP_FPS);n=int(video.get(cv2.CAP_PROP_FRAME_COUNT))
 assert fps==20 and (n==136+26+12*len(stop)+24+16*(k=='01')+20*(k=='07')),(k,fps,n)
 assert sum(video.grab() for i in range(n+1))==n
 video.release()
 with Image.open(base.with_suffix('.gif')) as gif:
  assert gif.n_frames>78 and abs(gif.n_frames-n/2)<=1 and gif.info['loop']==0
  rows.append([k,name,title,split/20,n,n/fps,gif.n_frames])
with open('audit/film.csv','w') as fp:
 writer=csv.writer(fp);writer.writerow(['id','case','title','first_difference_s','mp4_frames','playback_s','gif_frames']);writer.writerows(sorted(rows))
print(rows)
