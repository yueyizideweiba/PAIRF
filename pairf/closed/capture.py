"""CARLA synchronous sensor capture and physics. Run on an isolated server."""
import carla
from layout import axis,coord
from traffic import driving
from stopping_bridge import Selector
from pathlib import Path
import numpy as np
from math import sin,cos,atan2,hypot
import argparse,json,gzip,time,subprocess
LABELS='EXYABCDR'
COLOR=['255,187,8','218,32,18','20,108,254','4,190,148','244,244,244','68,90,120','150,16,66','229,227,216']
def steer(ref,s,x,y,yaw,v):
    dx,dy=axis(ref,s+max(3.9,v*.60))[:2]-[x,y]
    k=2*(dy*cos(yaw)-dx*sin(yaw))/max(.5,dx*dx+dy*dy)
    return float(np.clip(atan2(2.85*k,1.)/(1.15-.023*min(v,14)),-.77,.77))
def episode(c,w,name,spec,mode,folder,film,town_map):
    folder.mkdir(exist_ok=True,parents=True)
    cars=[];sensors=[];events=[];frames={};logs=[];ped=None;bp=w.get_blueprint_library()
    poses=spec['poses'];park=spec['park']
    ox,oy,z,fov=spec['camera']
    camera=dict(width=920,height=920,x=ox,y=oy,z=z,fov=fov)
    roads=dict(np.load(spec['town']+'.npz'))
    refs=[roads[k] for k,s,v in poses]
    try:
        w.get_spectator().set_transform(carla.Transform(carla.Location(ox,oy,6),carla.Rotation(pitch=-20)))
        for i,(k,s,v) in enumerate(poses):
            veh=bp.find('vehicle.tesla.model3')
            if veh.has_attribute('color'):veh.set_attribute('color',COLOR[i])
            veh.set_attribute('role_name',LABELS[i])
            x,y,a=axis(refs[i],s-.83*v)
            car=w.spawn_actor(veh,carla.Transform(carla.Location(x,y,.32+town_map.get_waypoint(carla.Location(x,y,.5)).transform.location.z),carla.Rotation(yaw=float(np.rad2deg(a)))))
            cars.append(car);car.apply_control(carla.VehicleControl(brake=1.))
        ids={a.id:LABELS[i] for i,a in enumerate(cars)}
        w.tick()
        def detect(e,k):events.append([e.frame,LABELS[k],ids.get(e.other_actor.id,e.other_actor.type_id),e.normal_impulse.length()])
        for k,a in enumerate(cars):
            cb=w.spawn_actor(bp.find("sensor.other.collision"),carla.Transform(),attach_to=a)
            cb.listen(lambda ev,j=k:detect(ev,j));sensors.append(cb)
        if film:
            cam=bp.find('sensor.camera.rgb')
            for k,v in (('image_size_x',camera['width']),('image_size_y',camera['height']),('fov',fov),('motion_blur_intensity',0)):
                cam.set_attribute(k,str(v))
            sensor=w.spawn_actor(cam,carla.Transform(carla.Location(ox,oy,z),carla.Rotation(yaw=0,pitch=-90)))
            def capture(frame):frames.update({frame.frame:bytes(frame.raw_data)})
            sensor.listen(capture);sensors.append(sensor)
        for _ in range(20):w.tick()
        boot=[]
        for i,(veh,(_,s,v)) in enumerate(zip(cars,poses)):
            if i in park:continue
            x,y,yaw=axis(refs[i],s-.83*v)
            boot.extend([carla.command.ApplyVehicleControl(veh.id,carla.VehicleControl(throttle=.05)),carla.command.ApplyTargetVelocity(veh.id,carla.Vector3D(cos(yaw)*v*1.31,sin(yaw)*v*1.31,0.))])
        assert not any(r.error for r in c.apply_batch_sync(boot,False))
        h=[];selector=Selector(refs,mode,spec["targets"],spec["cruise"][0],[k for k,_,_ in poses])
        for step in range(-16,spec['steps']+1):
            snap=w.get_snapshot()
            raw=[];pv=[];st=[]
            for i,car in enumerate(cars):
                obj=snap.find(car.id)
                trans=obj.get_transform();u=obj.get_velocity()
                x,y=trans.location.x,trans.location.y;yaw=trans.rotation.yaw
                raw.append([x,y,trans.location.z,yaw,u.x,u.y,trans.rotation.pitch,trans.rotation.roll])
                s,off=coord(refs[i],x,y);vi=hypot(u.x,u.y)
                pv.append([s,off,vi]);st.append(steer(refs[i],s,x,y,np.deg2rad(yaw),vi))
            pos,err,vel=np.array(pv).T
            xy=np.array(raw)[:,[0,1,3]];xy[:,2]*=np.pi/180
            walk=None
            info={};cmd=[0.]*len(cars);cause=['run']*len(cars)
            h.append((pos,vel,xy,np.array(raw)[:,4:6]))
            if step>=0:
                if step%5==0 and step<spec['steps']:info=selector.decide(h)
                cmd[0],lat,cause[0]=selector.command(h[-1])
                x,y,yaw=xy[0]; dist=max(3.7,vel[0]*.41)
                tx,ty,q=axis(refs[0],pos[0]+dist)
                dx,dy=tx-x-sin(q)*lat,ty-y+cos(q)*lat
                k=2*(dy*cos(yaw)-dx*sin(yaw))/max(.5,dx*dx+dy*dy)
                st[0]=float(np.clip(atan2(2.85*k,1.)/(1.15-.023*min(vel[0],14)),-.65,.65))
                for j in range(1,len(cars)):
                    if j in park:cmd[j],cause[j]=-5.,'park';continue
                    cmd[j],cause[j]=driving(j,refs,h[-1-spec['delay'][j]],h[-1],spec['cruise'][j],spec.get('law','acc'),None)
                stim=spec['stimulus']
                if step<stim['start'] and stim.get('type')=='start':
                    cmd[stim['at']],cause[stim['at']]=-5.,'wait'
                if stim['start'] <= step < stim['start']+stim['length']:
                    j=stim['at']
                    if stim.get('type')=='start':
                        if cmd[j]>-.15 and cause[j]=='free':
                            cmd[j],cause[j]=5.,'start'
                    elif stim.get('type')=='burst':
                        if cause[j]=='free': cmd[j],cause[j]=5.,'burst'
                    else: cmd[j],cause[j]=-6.,'emergency'
                logs.append(dict(step=step,frame=snap.frame,xyz=raw,walk=None if walk is None else walk.tolist(),pos=pos.tolist(),err=err.tolist(),v=vel.tolist(),cmd=cmd,cause=cause,steer=st,lat=lat,info=info,aux=getattr(selector,'aux',{})))
            ctrls=[]
            for j,a in enumerate(cars):
                accel=cmd[j]
                ctrls.append(carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(brake=min(1.,-.19*accel) if accel<0 else 0.,steer=st[j],throttle=(.05 if j not in park else 0.) if step<0 else max(0.,.18*accel),hand_brake=j in park)))
            assert not any(r.error for r in c.apply_batch_sync(ctrls,False))
            w.tick()
            if film:time.sleep(.084)
            if film and step>=6:
                for _ in range(16):
                    if logs[-6]['frame'] in frames:break
                    time.sleep(.01)
        for _ in range(5):w.tick()
        time.sleep(.1)
        obj=dict(spec=spec,mode=mode,actors=ids,camera=camera,log=logs,collisions=sorted(e for e in events if e[0]<=logs[-1]['frame']),boxes=[[a.bounding_box.location.x,a.bounding_box.location.y,a.bounding_box.location.z,a.bounding_box.extent.x,a.bounding_box.extent.y,a.bounding_box.extent.z] for a in cars])
        f=logs[0]['frame']
        assert not events or min(z[0] for z in events)>f,events[:3]
        with gzip.open(str(folder/(mode+'.json.gz')),'wt') as fp:json.dump(obj,fp)
        print(name,mode,[(x[0]-f,*x[1:3]) for x in obj['collisions'][:4]],'err',np.max([np.abs(z['err']) for z in logs],0).round(2),'end',pos.round(1),'speed',vel.round(1),'walk',walk,'br',np.array([z['cmd'][0] for z in logs[::20]]).round(1),flush=True)
        if film:
            for _ in range(100):
                if all(z['frame'] in frames for z in logs):break
                time.sleep(.05)
            with open(str(folder/(mode+'.bgra')),'wb') as fp:
                indices=[]
                for i,z in enumerate(logs):
                    if z['frame'] in frames:
                        fp.write(frames[z['frame']])
                        indices.append(i)
                (folder/(mode+'.frames.json')).write_text(json.dumps(indices))
                print('RGB indices missing:',sorted(set(range(len(logs)))-set(indices)))
    finally:
        for a in sensors:a.stop()
        w.tick()
        for a in sensors+cars+([ped] if ped is not None else []):a.destroy()
        w.tick()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=26938)
    p.add_argument('--film',action='store_true')
    p.add_argument('--cases',type=Path,default=Path('pilot.json'))
    p.add_argument('--names',nargs='+')
    p.add_argument('--modes',nargs='+',default=['joint'])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    c=carla.Client('127.0.0.1',a.port);c.set_timeout(90.)
    specs=json.loads(a.cases.read_text())
    for town in ['Town05']:
        rows={n:s for n,s in specs.items() if s['town']==town and (a.names is None or n in a.names)}
        if not rows:continue
        w=c.get_world()
        if not w.get_map().name.endswith('/'+town):w=c.load_world(town)
        assert not w.get_actors().filter('vehicle.*')
        town_map=w.get_map()
        print(town_map.name,c.get_server_version(),flush=True)
        orig=w.get_settings();cfg=w.get_settings()
        cfg.synchronous_mode=True;cfg.fixed_delta_seconds=.05
        cfg.no_rendering_mode=not a.film;cfg.max_substep_delta_time=.005;cfg.max_substeps=10
        w.apply_settings(cfg)
        lights=w.get_actors().filter('traffic.traffic_light*')
        for lamp in lights:lamp.set_state(carla.TrafficLightState.Off);lamp.freeze(True)
        w.set_weather(carla.WeatherParameters(cloudiness=12.,sun_altitude_angle=67.,sun_azimuth_angle=240.))
        try:
            for name,spec in rows.items():
                for mode in a.modes:
                    if not (a.out/name/(mode+".json.gz")).exists():episode(c,w,name,spec,mode,a.out/name,a.film,town_map)
        finally:
            for lamp in lights:lamp.freeze(False)
            w.apply_settings(orig)
if __name__=='__main__':main()
