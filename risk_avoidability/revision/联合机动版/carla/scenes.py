"""Predefined route conflicts in CARLA Town05, SI units."""
import json
from pathlib import Path

def stopped(d=32,speed=14,y=-1,lead=13.5,offset=0):
    # English left = CARLA negative lateral direction. Middle lane has exits on both sides.
    return dict(town='Town05',camera=[54,203,41,83],poses=[
        ['hmid',20-d,speed], ['hmid',20,0.], ['hleft' if y<0 else 'hright',20-d+offset,speed+.35],
        ['hright' if y<0 else 'hleft',20-d+lead,9.0], ['hmid',20-d-23,speed*.85], ['hopp',-19,10.0]],
        targets=[0,-3.5,3.5],cruise=[speed,0.,speed+.35,9.,speed*.85,10.],park=[1],delay=[0,8,10,12,10,12],steps=135)
def crossing(d=24,speed=12,tc=2.0,offset=0,branch='cross'):
    return dict(town='Town05',camera=[-192,3,37,83],poses=[
        ['left',10.7-d,speed],[branch,14.5-8.3*tc,8.3],['right',10.7-d+offset,speed*.99],
        ['left',10.7-d-16,speed*.80], ['opp',-32,9.], ['right',26,8.]],
        targets=[0,3.5],cruise=[speed,8.3,speed*.99,speed*.80,9.,8.],park=[],delay=[0,12,10,9,8,9],steps=125)
def merge(d=30,speed=13,tc=2.4,offset=0):
    return dict(town='Town05',camera=[42,198,41,83],poses=[
        ['hleft',26-d,speed],['on',28-7.5*tc,7.5],['hmid',26-d+offset,speed*.99],
        ['hleft',26-d-20,speed*.83], ['hopp',-37,8.], ['hright',4,9.]],
        targets=[0,3.5],cruise=[speed,7.5,speed*.99,speed*.83,8.,9.],park=[],delay=[0,13,10,11,7,12],steps=140)

if __name__=='__main__':
    cases=dict(disabled=stopped(),junction=crossing(),joining=merge())
    Path('pilot.json').write_text(json.dumps(cases,indent=2))
def cut(d=28,speed=12,tc=2.1,offset=0,branch='cross'):
    s0={'cross':18.,'oppL':17.3}[branch]
    sp={'cross':9.,'oppL':7.}[branch]
    return dict(town='Town05',camera=[-193,4,38,83],poses=[
        ['right',10.7-d,speed],[branch,s0-sp*tc,sp],['left',10.7-d+offset,speed*1.02],
        ['right',10.7-d-18,speed*.70], ['opp',-40,8.], ['left',30,8.]],
        targets=[0,-3.5],cruise=[speed,sp,speed*1.02,speed*.70,8.,8.],park=[],delay=[0,13,10,9,8,9],steps=130)
