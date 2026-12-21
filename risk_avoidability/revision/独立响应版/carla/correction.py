"""Matched CARLA actuation replay for the historical lane-geometry issue only."""
import carla,os,sys,numpy as np,gzip,json
from layout import axis,coord
from simulate import steer
from math import cos,sin,hypot
p=int(os.environ.get('PORT',26880))
c=carla.Client('127.0.0.1',p);c.set_timeout(90.)
w=c.get_world()
if not w.get_map().name.endswith('Town10HD_Opt'):w=c.load_world('Town10HD_Opt')
initial=w.get_settings()
cfg=w.get_settings()
cfg.synchronous_mode=True;cfg.fixed_delta_seconds=.05;cfg.no_rendering_mode=True;cfg.max_substep_delta_time=.005;cfg.max_substeps=10
w.apply_settings(cfg)
traces=list(json.load(gzip.open('historical.json.gz')).values())
assert all(z['cmd']==traces[0]['cmd'] and z['xyz']==traces[0]['xyz'] for z in traces)
ref=np.load('Town10HD_Opt.npz')['curve']
z=traces[0]
s,v=z['spec']['poses'][0][1:]
x,y,yaw=axis(ref,s-.83*v)
a=w.spawn_actor(w.get_blueprint_library().find('vehicle.tesla.model3'),carla.Transform(carla.Location(x,y,.29),carla.Rotation(yaw=float(np.rad2deg(yaw)))))
try:
    a.apply_control(carla.VehicleControl(brake=1.))
    for _ in range(21):w.tick()
    c.apply_batch_sync([carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(throttle=.05)),carla.command.ApplyTargetVelocity(a.id,carla.Vector3D(cos(yaw)*v*1.31,sin(yaw)*v*1.31,0.))],False)
    logs=[]
    for k in range(-16,len(z['cmd'])):
        actor=w.get_snapshot().find(a.id)
        t=actor.get_transform();q=actor.get_velocity()
        x,y=t.location.x,t.location.y;v=hypot(q.x,q.y)
        s,err=coord(ref,x,y)
        st=steer(ref,s,x,y,np.deg2rad(t.rotation.yaw),v)
        if k>=0:
            logs.append([x,y,t.location.z,t.rotation.yaw,q.x,q.y,t.rotation.pitch,t.rotation.roll])
            dec,acc=z['cmd'][k]
        else:dec,acc=0.,.05
        a.apply_control(carla.VehicleControl(steer=st,brake=min(1.,.25*dec),throttle=acc))
        w.tick()
    np.save('corrected.npy',np.array(logs))
finally:
    a.destroy();w.tick();w.apply_settings(initial)
