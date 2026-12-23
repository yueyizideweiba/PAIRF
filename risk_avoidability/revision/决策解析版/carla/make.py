from pathlib import Path
import json
def case(v=14,h=9.5,y=24,vy=20,s0=32.5,at=1,f=12,sp=10.5,law='acc'):
 poses=[['hmid',s0,v],['hmid',s0+h+4.8,v],['hleft',s0-y,vy],['hright',s0+f,sp],['hmid',s0-22,v*.75],['hopp',-93,11.]]
 return dict(town="Town05",camera=[s0+52,203,59,84],poses=poses,targets=[0,-3.5,3.5],cruise=[e[-1] for e in poses],park=[],delay=[0,8,10,12,10,12],steps=135,stimulus=dict(at=at,start=20,length=81),law=law)
def save(name,s):
 Path(name+'.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__':save('first',{'middle':case()})
def junction(kind='oppL',v=12,h=33,left=8,y=18,vy=15,stop=12,lag=13,law='acc'):
 s0=10.7-h
 poses=[['right',s0,v],[kind,left,0.],['left',s0-y,vy],['right',s0-18.,v*.70],['opp',-41,8.],['left',42,10.]]
 return dict(town="Town05",camera=[-196,2,51,90],poses=poses,targets=[0,-3.5],cruise=[v,8.5,vy,v*.7,8.,10.],park=[],delay=[0,lag,10,12,10,12],steps=135,stimulus=dict(type='start',at=1,start=stop,length=42),law=law)
def merge(v=13,d=39,dist=24,speed=9,y=20,vy=17,at=30,law='acc'):
 s0=26-d
 poses=[['hleft',s0,v],['on',28-dist,speed],['hmid',s0-y,vy],['hleft',s0-20,v*.75],['hopp',-72,12.],['hright',4,10.]]
 return dict(town='Town05',camera=[40,201,57,88],poses=poses,targets=[0,3.5],cruise=[e[2] for e in poses],park=[],delay=[0,13,10,11,7,12],steps=135,stimulus=dict(at=1,start=at,length=35),law=law)
def rollcross(kind='oppL',delay=12,speed=7.5,x=1,h=35,ev=12,y=5,vy=9.5,lag=14,law='acc'):
 s=junction(kind=kind,h=h,v=ev,left=x,vy=vy,y=-y,stop=delay,lag=lag,law=law)
 s['poses'][1][2]=speed
 s['cruise'][1]=speed
 s['stimulus']=dict(type='burst',at=1,start=delay,length=21)
 return s
