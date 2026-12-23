"""CARLA synchronous sensor capture and physics. Run on an isolated server."""
import carla
from agents.navigation.basic_agent import BasicAgent
from agents.navigation.behavior_agent import BehaviorAgent
from agents.navigation.local_planner import RoadOption
from agents.navigation.global_route_planner import GlobalRoutePlanner

class CruiseBehavior(BehaviorAgent):
    # Preserve official detection / braking / following and control logic.
    # Only equalize the nominal speed after updating current observations.
    def _update_information(self):
        super()._update_information()
        self._speed_limit=self.requested+self._behavior.speed_lim_dist
        self._local_planner.set_speed(self._speed_limit)
        self._look_ahead_steps=int(self._speed_limit/10)
        self._incoming_waypoint,self._incoming_direction=self._local_planner.get_incoming_waypoint_and_direction(steps=self._look_ahead_steps)
        if self._incoming_direction is None:self._incoming_direction=RoadOption.LANEFOLLOW

def official(ego,spec,roads,mode,m,grp):
    k,s,_=spec["poses"][0]
    goal=spec['cruise'][0]*3.6
    options=dict(map_inst=m,grp_inst=grp,opt_dict=dict(max_brake=1.) if mode.endswith('eq') else {})
    if mode.startswith('basic'):
        agent=BasicAgent(ego,target_speed=goal,**options)
    elif mode=='behavior':
        agent=BehaviorAgent(ego,behavior='normal',**options)
    else:
        agent=CruiseBehavior(ego,behavior='normal',**options)
        agent.requested=goal
        agent._behavior.max_speed=max(goal,agent._behavior.max_speed)
    path=[];poses=[]
    for d in np.arange(s,min(roads[k+'_range'][1]-1.,s+150.),2.):
        x,y,yaw=axis(roads[k],d)
        wp=m.get_waypoint(carla.Location(x,y,.5))
        # Resolve coincident waypoints at intersections using road tangent.
        if abs(cos(np.deg2rad(wp.transform.rotation.yaw)-yaw)-1.)>.1 and path:
            opts=path[-1][0].next(2.)
            wp=min(opts,key=lambda p:p.transform.location.distance(carla.Location(x,y,.5))+4*(1-cos(np.deg2rad(p.transform.rotation.yaw)-yaw)))
        p=wp.transform.location
        assert hypot(x-p.x,y-p.y)<.8 and abs(cos(np.deg2rad(wp.transform.rotation.yaw)-yaw)-1.)<.1,(k,d,x,y,p)
        poses.append([float(d),p.x,p.y,wp.road_id,wp.lane_id])
        path.append((wp,RoadOption.LANEFOLLOW))
    agent.set_global_plan(path)
    return agent,poses

def movie(filepath,w,h,buffer,logs):
    ff=['ffmpeg','-v','error','-f','rawvideo','-pixel_format','bgra','-video_size',str(w)+'x'+str(h),'-framerate','20','-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(filepath)]
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as enc:
        for z in logs:enc.stdin.write(buffer[z['frame']])
        enc.stdin.close()
        assert enc.wait()==0

from layout import axis,coord
from traffic import driving
from planner import Selector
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
def episode(c,w,name,spec,mode,folder,film,m,grp):
    folder.mkdir(exist_ok=True,parents=True)
    cars=[];sensors=[];events=[];frames={};logs=[];ped=None;bp=w.get_blueprint_library()
    poses=spec['poses'];park=spec['park']
    front={}; calib={}; native=mode.startswith(('basic','behavior')); waypoints=[]
    ox,oy,z,fov=spec['camera']
    camera=dict(width=1136,height=1136,x=ox,y=oy,z=z,fov=fov)
    roads=dict(np.load(spec['town']+'.npz'))
    refs=[roads[k] for k,s,v in poses]
    try:
        w.get_spectator().set_transform(carla.Transform(carla.Location(ox,oy,6),carla.Rotation(pitch=-20)))
        for i,(k,s,v) in enumerate(poses):
            veh=bp.find('vehicle.tesla.model3')
            if veh.has_attribute('color'):veh.set_attribute('color',COLOR[i])
            veh.set_attribute('role_name',LABELS[i])
            x,y,a=axis(refs[i],s-.83*v)
            car=w.spawn_actor(veh,carla.Transform(carla.Location(x,y,.32+m.get_waypoint(carla.Location(x,y,.5)).transform.location.z),carla.Rotation(yaw=float(np.rad2deg(a)))))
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
            for k,v in (('image_size_x',1280),('image_size_y',720),('fov',90),('motion_blur_intensity',0)):
                cam.set_attribute(k,str(v))
            carcam=w.spawn_actor(cam,carla.Transform(carla.Location(x=1.7,z=1.65),carla.Rotation(pitch=-6)),attach_to=cars[0])
            def dash(frame):
                calib[frame.frame]=frame.transform.get_inverse_matrix()
                front[frame.frame]=bytes(frame.raw_data)
            carcam.listen(dash);sensors.append(carcam)
        for _ in range(20):w.tick()
        boot=[]
        for i,(veh,(_,s,v)) in enumerate(zip(cars,poses)):
            if i in park:continue
            x,y,yaw=axis(refs[i],s-.83*v)
            boot.extend([carla.command.ApplyVehicleControl(veh.id,carla.VehicleControl(throttle=.05)),carla.command.ApplyTargetVelocity(veh.id,carla.Vector3D(cos(yaw)*v*1.31,sin(yaw)*v*1.31,0.))])
        assert not any(r.error for r in c.apply_batch_sync(boot,False))
        h=[];selector=None if native else Selector(refs,mode,spec["targets"],spec["cruise"][0])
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
            h.append((pos,vel,xy,walk))
            if step>=0:
                external=None
                if native:
                    if step==0:agent,waypoints=official(cars[0],spec,roads,mode,m,grp)
                    control=agent.run_step()
                    lat=None;st[0]=control.steer;cause[0]=mode
                    cmd[0]=None
                    external=dict(brake=control.brake,throttle=control.throttle,steer=control.steer,max_brake=agent._max_brake,
                                  target_kmh=agent._local_planner._target_speed,posted_kmh=cars[0].get_speed_limit())
                else:
                    if step%5==0:info=selector.decide(h)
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
                logs.append(dict(step=step,frame=snap.frame,xyz=raw,walk=None if walk is None else walk.tolist(),pos=pos.tolist(),err=err.tolist(),v=vel.tolist(),cmd=cmd,cause=cause,steer=st,lat=lat,info=info,external=external))
            ctrls=[]
            for j,a in enumerate(cars):
                if native and step>=0 and j==0:
                    ctrls.append(carla.command.ApplyVehicleControl(a.id,control))
                    continue
                accel=cmd[j]
                ctrls.append(carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(brake=min(1.,-.19*accel) if accel<0 else 0.,steer=st[j],throttle=(.05 if j not in park else 0.) if step<0 else max(0.,.18*accel),hand_brake=j in park)))
            assert not any(r.error for r in c.apply_batch_sync(ctrls,False))
            w.tick()
            if film:time.sleep(.077)
            if film and step>=4:
                for _ in range(90):
                    if logs[-4]['frame'] in frames and logs[-4]['frame'] in front:break
                    time.sleep(.01)
        for _ in range(5):w.tick()
        time.sleep(.1)
        obj=dict(spec=spec,waypoints=waypoints,mode=mode,actors=ids,camera=camera,log=logs,collisions=sorted(e for e in events if e[0]<=logs[-1]['frame']),boxes=[[a.bounding_box.location.x,a.bounding_box.location.y,a.bounding_box.location.z,a.bounding_box.extent.x,a.bounding_box.extent.y,a.bounding_box.extent.z] for a in cars])
        f=logs[0]['frame']
        assert not events or min(z[0] for z in events)>f,events[:3]
        if film:
            for _ in range(120):
                if all(z['frame'] in frames and z['frame'] in front for z in logs):break
                time.sleep(.05)
            print("frames",len(frames),len(front),"missing_front",[t["step"] for t in logs if t["frame"] not in calib],"missing_top",[t["step"] for t in logs if t["frame"] not in frames],flush=True)
            obj.update(front=dict(width=1280,height=720,fov=90,world_to_camera=[calib[t["frame"]] for t in logs]))
            movie(folder/(mode+'_bev.mp4'),1136,1136,frames,logs)
            movie(folder/(mode+'_front.mp4'),1280,720,front,logs)
        with gzip.open(str(folder/(mode+'.json.gz')),'wt') as fp:json.dump(obj,fp)
        print(name,mode,[(x[0]-f,*x[1:3]) for x in obj['collisions'][:4]],'err',np.max([np.abs(z['err']) for z in logs],0).round(2),'end',pos.round(1),'speed',vel.round(1),flush=True)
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
    p.add_argument('--modes',nargs='+',default=['normal','one','full'])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    c=carla.Client('127.0.0.1',a.port);c.set_timeout(90.)
    specs=json.loads(a.cases.read_text())
    for town in ['Town05']:
        rows={n:s for n,s in specs.items() if s['town']==town and (a.names is None or n in a.names)}
        if not rows:continue
        w=c.get_world()
        print(w.get_map().name,flush=True)
        if not w.get_map().name.endswith('/'+town):w=c.load_world(town)
        assert not w.get_actors().filter('vehicle.*')
        print(w.get_map().name,c.get_server_version(),flush=True)
        orig=w.get_settings();cfg=w.get_settings()
        cfg.synchronous_mode=True;cfg.fixed_delta_seconds=.05
        cfg.no_rendering_mode=not a.film;cfg.max_substep_delta_time=.005;cfg.max_substeps=10
        w.apply_settings(cfg)
        lights=w.get_actors().filter('traffic.traffic_light*')
        for lamp in lights:lamp.set_state(carla.TrafficLightState.Off);lamp.freeze(True)
        w.set_weather(carla.WeatherParameters(cloudiness=12.,sun_altitude_angle=67.,sun_azimuth_angle=240.))
        try:
            m=w.get_map();grp=GlobalRoutePlanner(m,2.)
            for name,spec in rows.items():
                for mode in a.modes:
                    if (a.out/name/(mode+".json.gz")).exists():continue
                    episode(c,w,name,spec,mode,a.out/name,a.film,m,grp)
        finally:
            for lamp in lights:lamp.freeze(False)
            w.apply_settings(orig)
if __name__=='__main__':main()
