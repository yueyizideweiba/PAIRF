"""Execute PAIRF on CARLA 0.9.15. Run in a private, empty Town10HD_Opt instance."""
import carla, json, math, os, time, sys, itertools, gzip
from pathlib import Path
from controller import *

def episode(c,w, spec, mode, out, film):
    approach,g1,g2,d1,d2,v0=spec
    out.mkdir(exist_ok=True,parents=True)
    cars=[]; sensors=[]; events=[]; logs=[]; frames={}; role='EFRT'
    bp=w.get_blueprint_library()
    veh=bp.find("vehicle.tesla.model3")
    # Centerline follows the nearly straight eastbound lane of Town10HD.
    along=math.radians(.32)
    ca,sa=math.cos(along),math.sin(along)
    def pose(s):
        return carla.Transform(carla.Location(5+ca*s,137.38+sa*s,.27),carla.Rotation(yaw=.32))
    warm=16
    positions=[0.,approach+length+.05*warm*v0,-g1-length,-g1-g2-2*length]
    try:
        for p,color in zip(positions,['255,189,2','200,204,210','4,80,230','240,40,15']):
            veh.set_attribute('color',color)
            a=w.spawn_actor(veh,pose(p));cars.append(a)
            a.apply_control(carla.VehicleControl(brake=1.))
        w.tick()
        ids={a.id:role[i] for i,a in enumerate(cars)}
        def detect(evt,k):
            if evt.other_actor.id in ids:
                events.append([evt.frame,role[k],ids[evt.other_actor.id],evt.normal_impulse.length()])
        for k,a in enumerate(cars):
            cb=w.spawn_actor(bp.find('sensor.other.collision'),carla.Transform(),attach_to=a)
            cb.listen(lambda ev,j=k:detect(ev,j));sensors.append(cb)
        if film:
            cam=bp.find('sensor.camera.rgb')
            for k,val in [('image_size_x','1280'),('image_size_y','640'),('fov','70')]:
                cam.set_attribute(k,val)
            view=w.spawn_actor(cam,carla.Transform(carla.Location(24.,144.,29.),carla.Rotation(yaw=-89.68,pitch=-77)))
            view.listen(lambda x:frames.update({x.frame:bytes(x.raw_data)}));sensors.append(view)
        for _ in range(17):w.tick()
        boot=[]
        for i in [0,2,3]:
            boot.append(carla.command.ApplyVehicleControl(cars[i].id,carla.VehicleControl(throttle=.05)))
            boot.append(carla.command.ApplyTargetVelocity(cars[i].id,carla.Vector3D(ca*v0*1.31,sa*v0*1.31,0.)))
        assert not any(r.error for r in c.apply_batch_sync(boot,False))
        for _ in range(warm):w.tick()
        h=[]; info={}; last=0
        for step in range(141):
            snap=w.get_snapshot()
            positions=[]; speeds=[]; raw=[]
            for a in cars:
                item=snap.find(a.id)
                p=item.get_transform();v=item.get_velocity()
                positions.append((p.location.x-5)*ca+(p.location.y-137.38)*sa)
                speeds.append(max(0,v.x*ca+v.y*sa))
                raw.append([p.location.x,p.location.y,p.location.z,p.rotation.yaw])
            x,v=np.array(positions),np.array(speeds)
            b=np.maximum(0,np.minimum(4.,(h[-1][1]-v)/dt)) if h else np.zeros(4)
            h.append(np.array([x,v,b]))
            if step%6==0: last,info=planner(h,[g1,g2],mode)
            # Background traffic has its own delayed response. Only the ego receives last.
            new=[last,4.]
            for j,d in enumerate([d1,d2]):
                f=2+j;e=[0,2][j]
                p,wv,t=h[max(0,step-d)]
                new.append(float(follow(p[e]-p[f]-length,[g1,g2][j],wv[f]-wv[e],t[e])))
            cmds=[carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(brake=min(1.,new[j]*.25))) for j,a in enumerate(cars)]
            assert not any(r.error for r in c.apply_batch_sync(cmds,False))
            logs.append(dict(step=step,frame=snap.frame,x=positions,v=speeds,xyz=raw,cmd=new,info=info if step%6==0 else {}))
            w.tick()
        for _ in range(5):w.tick()
        time.sleep(.08)
        obj=dict(spec=spec,mode=mode,actors=ids,log=logs,collisions=sorted(ev for ev in events if ev[0]<=logs[-1]['frame']))
        assert not events or min(ev[0] for ev in events)>logs[0]['frame']
        with gzip.open(str(out/(mode+'.json.gz')),'wt') as f:json.dump(obj,f)
        if film:
            with open(str(out/(mode+'.bgra')),'wb') as f:
                for row in logs:f.write(frames[row['frame']])
        print(out.name,mode,'initial',np.round(h[0],2)[:2].tolist(),'min',np.round((np.stack(h)[:,0,[1,0,2]]-np.stack(h)[:,0,[0,2,3]]-length).min(0),2),'first',obj['collisions'][:1], 'command', [r['cmd'][0] for r in logs[::6]],flush=True)
    finally:
        for a in sensors:a.stop()
        w.tick()
        for a in sensors+cars:a.destroy()
        w.tick()
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=26770)
    parser.add_argument('--film',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--modes',nargs='+',default=['ego','noP','full'])
    parser.add_argument('--cases',type=Path,required=True)
    args=parser.parse_args()
    c=carla.Client('127.0.0.1',args.port)
    c.set_timeout(20.)
    w=c.get_world()
    assert w.get_map().name.endswith("Town10HD_Opt")
    assert not w.get_actors().filter("vehicle.*")
    original=w.get_settings()
    cfg=w.get_settings()
    cfg.synchronous_mode=True;cfg.fixed_delta_seconds=.05;cfg.no_rendering_mode=not args.film
    cfg.max_substep_delta_time=.005;cfg.max_substeps=10
    w.apply_settings(cfg)
    try:
        for name,spec in json.loads(args.cases.read_text()).items():
            for m in args.modes:episode(c,w,spec,m,args.out/name,args.film)
    finally:w.apply_settings(original)
