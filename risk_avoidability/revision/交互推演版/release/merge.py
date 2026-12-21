import carla
from overlap import shared,protect
from permit import can_resume,drive
import time
import gzip
import argparse
import json
from pathlib import Path
from controller import dt, length, follow
from predict27 import choose
from roads27 import coord, axis
import numpy as np
from math import sin, cos, atan2, hypot

role = "ERTABCDFGHJK"
colors = [
    "255,187,1",
    "8,66,226",
    "223,31,16",
    "69,224,94",
    "238,237,226",
    "23,146,159",
    "158,167,186",
    "179,60,169",
    "243,142,94",
    "116,86,60",
    "160,226,32",
    "220,214,199",
]


def steer(ref, s, x, y, yaw, v):
    target = axis(ref, s + max(4.0, v * 0.62))
    dx, dy = target[:2] - [x, y]
    k = 2 * (dy * cos(yaw) - dx * sin(yaw)) / max(0.5, dx * dx + dy * dy)
    return float(
        np.clip(atan2(2.85 * k, 1.0) / (1.15 - 0.023 * min(v, 14)), -0.72, 0.72)
    )


def episode(c, w, spec, mode, out, film, roads):
    out.mkdir(exist_ok=True, parents=True)
    cars = []
    sensors = []
    events = []
    logs = []
    frames = {}
    bp = w.get_blueprint_library()
    poses = spec["poses"]
    refs = [roads[k] for k, s, v in poses]
    lines=shared(refs)
    ox, oy, z, fov = spec["camera"]
    camera = dict(width=1560, height=1232, x=ox, y=oy, z=z, fov=fov)
    try:
        w.get_spectator().set_transform(
            carla.Transform(
                carla.Location(ox, oy, 6), carla.Rotation(yaw=-90, pitch=-20)
            )
        )
        for i, (road, s, v) in enumerate(poses):
            veh = bp.find("vehicle.tesla.model3")
            veh.set_attribute("color", colors[i])
            veh.set_attribute("role_name", role[i])
            x, y, a = axis(refs[i], s - 0.83 * v)
            p = carla.Transform(
                carla.Location(x, y, 0.29), carla.Rotation(yaw=float(np.rad2deg(a)))
            )
            car = w.spawn_actor(veh, p)
            cars.append(car)
            car.apply_control(carla.VehicleControl(brake=1.0))
        w.tick()
        ids = {a.id: role[i] for i, a in enumerate(cars)}

        def detect(evt, k):
            events.append(
                [
                    evt.frame,
                    role[k],
                    ids.get(evt.other_actor.id, evt.other_actor.type_id),
                    evt.normal_impulse.length(),
                ]
            )

        for k, a in enumerate(cars):
            cb = w.spawn_actor(
                bp.find("sensor.other.collision"), carla.Transform(), attach_to=a
            )
            cb.listen(lambda ev, j=k: detect(ev, j))
            sensors.append(cb)
        if film:
            cam = bp.find("sensor.camera.rgb")
            for k, v in [
                ("image_size_x", camera["width"]),
                ("image_size_y", camera["height"]),
                ("fov", fov),
                ("motion_blur_intensity", 0),
            ]:
                cam.set_attribute(k, str(v))
            view = w.spawn_actor(
                cam,
                carla.Transform(
                    carla.Location(ox, oy, z), carla.Rotation(yaw=-90, pitch=-90)
                ),
            )
            view.listen(lambda x: frames.update({x.frame: bytes(x.raw_data)}))
            sensors.append(view)
        for _ in range(20):
            w.tick()
        boot = []
        for i, (veh, (_, s, v)) in enumerate(zip(cars, poses)):
            x, y, a = axis(refs[i], s - 0.83 * v)
            boot.append(
                carla.command.ApplyVehicleControl(
                    veh.id, carla.VehicleControl(throttle=0.05)
                )
            )
            boot.append(
                carla.command.ApplyTargetVelocity(
                    veh.id, carla.Vector3D(cos(a) * v * 1.31, sin(a) * v * 1.31, 0.0)
                )
            )
        assert not any(r.error for r in c.apply_batch_sync(boot, False))
        h = []
        last = 0.0
        for step in range(-16, spec["steps"] + 1):
            if film:
                time.sleep(0.055)
            snap = w.get_snapshot()
            raw = []
            pv = []
            st = []
            for i, car in enumerate(cars):
                obj = snap.find(car.id)
                p = obj.get_transform()
                v = obj.get_velocity()
                x, y = p.location.x, p.location.y
                raw.append([x, y, p.location.z, p.rotation.yaw, v.x, v.y])
                s, off = coord(refs[i], x, y)
                vi = hypot(v.x, v.y)
                pv.append([s, off, vi])
                st.append(steer(refs[i], s, x, y, np.deg2rad(p.rotation.yaw), vi))
            pos, err, vel = np.array(pv).T
            info = {}
            cmd = [0.0] * len(cars)
            gas = [0.] * len(cars)
            if step >= 0:
                ab = (
                    np.clip((h[-1][1] - vel) / dt, 0.0, 4.0)
                    if h
                    else np.zeros_like(vel)
                )
                h.append(np.array([pos, vel, ab]))
                if step % 6 == 0:
                    last, info = choose(h, refs, spec["gaps"], mode)
                limit=protect(lines,pos,vel)
                if limit is not None:
                    last=max(last,limit)
                cmd[0] = last
                if limit is None and last==0 and vel[0]<7.8 and can_resume(refs,pos,vel):
                    gas[0]=float(np.clip(.12*(8.-vel[0]),0.,.34))
                for j, d in enumerate(spec["delay"]):
                    p, u, b = h[max(0, step - d)]
                    accel=drive(p[j]-p[j+1]-length,u[j+1]-u[j],b[j],u[j+1],spec['cruise'],spec['driver'])
                    cmd[j+1]=max(0.,-accel)
                    gas[j+1]=max(0.,accel*.17)
                logs.append(
                    dict(
                        step=step,
                        frame=snap.frame,
                        xyz=raw,
                        pos=pos.tolist(),
                        err=err.tolist(),
                        v=vel.tolist(),
                        cmd=cmd,gas=gas,limit=limit,
                        steer=st,
                        info=info,
                    )
                )
            cmds = [
                carla.command.ApplyVehicleControl(
                    a.id,
                    carla.VehicleControl(
                        brake=min(1.0, 0.25 * cmd[j]),
                        steer=st[j],
                        throttle=0.05 if step < 0 else gas[j],
                    ),
                )
                for j, a in enumerate(cars)
            ]
            assert not any(r.error for r in c.apply_batch_sync(cmds, False))
            w.tick()
        for _ in range(5):
            w.tick()
        time.sleep(0.1)
        if film:
            for _ in range(80):
                if all(r["frame"] in frames for r in logs):
                    break
                time.sleep(0.03)
            assert all(r["frame"] in frames for r in logs), [
                r["frame"] for r in logs if r["frame"] not in frames
            ]
        obj = dict(
            spec=spec,
            mode=mode,
            actors=ids,
            camera=camera,
            log=logs,
            collisions=sorted(e for e in events if e[0] <= logs[-1]["frame"]),
        )
        f0 = logs[0]["frame"]
        assert not events or min(v[0] for v in events) > f0, events[:3]
        with gzip.open(str(out / (mode + ".json.gz")), "wt") as fh:
            json.dump(obj, fh)
        if film:
            with open(str(out / (mode + ".bgra")), "wb") as fh:
                for logrow in logs:
                    fh.write(frames[logrow["frame"]])
        print(
            out.name,
            mode,
            "first",
            [(e[0] - f0, *e[1:3]) for e in obj["collisions"][:2]],
            "err",
            np.round(np.abs([logrow["err"] for logrow in logs]).max(0), 1),
            "end",
            np.round(pos[:3], 1),
            "br",
            "".join(chr(65 + int(2 * logrow["cmd"][0])) for logrow in logs[::6]),
            flush=True,
        )
    finally:
        for a in sensors:
            a.stop()
        w.tick()
        for a in sensors + cars:
            a.destroy()
        w.tick()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=26850)
    p.add_argument("--film", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["noP", "full"])
    a = p.parse_args()
    roads = dict(np.load("town27.npz"))
    c = carla.Client("127.0.0.1", a.port)
    c.set_timeout(45.0)
    w = c.get_world()
    assert w.get_map().name.endswith("Town10HD_Opt") and not w.get_actors().filter(
        "vehicle.*"
    )
    print(c.get_server_version(), w.get_map().name, flush=True)
    orig = w.get_settings()
    cfg = w.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = 0.05
    cfg.no_rendering_mode = not a.film
    cfg.max_substep_delta_time = 0.005
    cfg.max_substeps = 10
    w.apply_settings(cfg)
    lights = w.get_actors().filter("traffic.traffic_light*")
    for signal in lights:
        signal.set_state(carla.TrafficLightState.Off)
        signal.freeze(True)
    w.set_weather(
        carla.WeatherParameters(
            cloudiness=8.0, sun_altitude_angle=78.0, sun_azimuth_angle=200.0
        )
    )
    try:
        for name, spec in json.loads(a.cases.read_text()).items():
            for mode in a.modes:
                episode(c, w, spec, mode, a.out / name, a.film, roads)
    finally:
        for signal in lights:
            signal.freeze(False)
        w.apply_settings(orig)
