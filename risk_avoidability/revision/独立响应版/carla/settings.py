"""Prospective CARLA cases. No post-simulation case selection."""
from pathlib import Path
import json
def prepare(level,base):
    s=base
    shift=[0,-1.9,1.25][level]
    speed=[0,.55,-.35][level]
    return dict(
        left=dict(town='Town01',camera=[318,201,68,81],poses=[
            ['turn',-18,8.0+speed],['go',-35+shift,7.6],['turn',-57,9.0],
            ['south',-12+shift,8.9],['south',-33,8.8],['right',-32,6.7],
            ['west',-44,7.6],['turn',35,6.7]],
            cruise=[7.7,8.8,8.3,8.8,8.3,6.3,7.6,7.7]),
        occluded=dict(town='Town01',camera=[334,208,70,82],poses=[
            ['south',-18,8.6+speed],['south',-31+shift,7.7],['west',-53,8.5],
            ['go',-32,6.3],['go',-50,7.2],['south',16,7.1],['go',21,7.5],
            ['right',2.,0.]],
            cruise=[8.3,7.,7.5,6.4,7.1,7.7,7.5,0.],
            van=7,ped=[329.,201.,1.5+.1*level,0.,.5]),
        merge=dict(town='Town02',camera=[-1,207,63,80],poses=[
            ['join',-17,7.6+speed],['north',-34+shift,7.2],['join',-54,7.5],
            ['down',3+shift,8.3],['down',-97,7.5],['up',-4,7.1],
            ['up',-74,7.8],['down',26,7.3]],
            cruise=[7.4,7.6,8.7,8.5,7.9,7.4,7.9,8.],
            ped=[-13.5,215.,1.55,0.,5.2+.25*level]))
if __name__=='__main__':
 for tag,inds in [('pilot',[0]),('test',[1,2])]:
    specs={}
    for level in inds:
        for label,s in prepare(level,tag).items():
            s.update(steps=360, delay=[[7,12,8,10,6,12,7,8],[9,14,7,9,8,11,9,7],[6,10,9,7,11,9,7,10]][level],law=['acc','idm','safe'][level])
            specs[label+str(level)]=s
    Path(tag+'.json').write_text(json.dumps(specs,indent=2))
