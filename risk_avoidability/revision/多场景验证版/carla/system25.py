import carla, json, time, gzip, argparse
from pathlib import Path
from plan25 import decide
from controller import dt, length, follow
import numpy as np
from math import sin, cos, radians


def episode(c, w, spec, mode, out, film):
    which = spec["case"]
    out.mkdir(exist_ok=True, parents=True)
    cars = []
    sensors = []
    events = []
    logs = []
    frames = {}
    role = "EFRTAB"
    bp = w.get_blueprint_library()
    # xy, heading of local frame, line of sight of camera
    ox, oy, yaw = {
        "queue": (-23.0, 24.620, 0.159),
        "merge": (-15.0, -60.95, 0.18),
        "cross": (-45.14, 24.55 + spec["front"] + 4.8, -90.16),
    }[which]
    ca, sa = cos(radians(yaw)), sin(radians(yaw))

    def pose(x, y, dirn):
        return carla.Transform(
            carla.Location(ox + x * ca - y * sa, oy + x * sa + y * ca, 0.29),
            carla.Rotation(yaw=yaw + dirn),
        )

    L = length
    g1, g2 = spec["g1"], spec["g2"]
    warm = 16
    front = spec["front"] + L
    v0 = spec["v"]
    vf = spec["vf"]
    poses = [
        (0, 0, 0, v0),
        (front, 0, 0, vf),
        (-g1 - L, 0, 0, v0),
        (-g1 - g2 - 2 * L, 0, 0, v0),
    ]
    if which == "merge":
        poses[1] = (front, 3.5, 0, vf)
        poses += [(66, 3.5, 0, 0), (-27, 3.5, 0, 4)]
    if which == "queue":
        poses += [(23, 3.5, 0, 5), (-26, 3.5, 0, 8)]
    if which == "cross":
        poses[1] = (front, -spec["side"], 90, vf)
        poses += [
            (front - 3.5, -spec["side"] + 15, 90, vf),
            (front + 7.9, 19, -90, vf + 1),
        ]
    try:
        for i, (s, t, dy, v) in enumerate(poses):
            veh = bp.find(
                (
                    "vehicle.tesla.model3"
                    if i < 4
                    else ["vehicle.mercedes.sprinter", "vehicle.audi.tt"][i - 4]
                )
            )
            if veh.has_attribute("color"):
                veh.set_attribute(
                    "color",
                    [
                        "255,187,1",
                        "99,235,91",
                        "4,80,230",
                        "236,50,28",
                        "190,194,208",
                        "244,244,244",
                    ][i],
                )
            p = pose(
                s - 0.83 * v * cos(radians(dy)), t - 0.83 * v * sin(radians(dy)), dy
            )
            a = w.spawn_actor(veh, p)
            cars.append(a)
            a.apply_control(carla.VehicleControl(brake=1.0))
        w.tick()
        ids = {a.id: role[i] for i, a in enumerate(cars)}

        def detect(evt, k):
            oid = evt.other_actor.id
            events.append(
                [
                    evt.frame,
                    role[k],
                    ids.get(oid, evt.other_actor.type_id),
                    evt.normal_impulse.length(),
                ]
            )

        for k, a in enumerate(cars):
            cb = w.spawn_actor(
                bp.find("sensor.other.collision"), carla.Transform(), attach_to=a
            )
            cb.listen(lambda ev, j=k: detect(ev, j))
            sensors.append(cb)
        camera = dict(width=1320, height=650, x=8, y=0, z=42, fov=94)
        if which == "cross":
            camera.update(height=960, x=16, z=48)
        if which == "merge":
            camera.update(x=17, z=47)
        if film:
            cam = bp.find("sensor.camera.rgb")
            for k, val in [
                ("image_size_x", str(camera["width"])),
                ("image_size_y", str(camera["height"])),
                ("fov", str(camera["fov"])),
                ("motion_blur_intensity", "0"),
            ]:
                cam.set_attribute(k, val)
            view = w.spawn_actor(
                cam,
                carla.Transform(
                    carla.Location(
                        ox + camera["x"] * ca, oy + camera["x"] * sa, camera["z"]
                    ),
                    carla.Rotation(yaw=yaw - 90, pitch=-90),
                ),
            )
            view.listen(lambda x: frames.update({x.frame: bytes(x.raw_data)}))
            sensors.append(view)
        for _ in range(20):
            w.tick()
        boot = []
        for a, (_, _, dy, v) in zip(cars, poses):
            if v == 0:
                continue
            boot.append(
                carla.command.ApplyVehicleControl(
                    a.id, carla.VehicleControl(throttle=0.05)
                )
            )
            boot.append(
                carla.command.ApplyTargetVelocity(
                    a.id,
                    carla.Vector3D(
                        cos(radians(yaw + dy)) * v * 1.31,
                        sin(radians(yaw + dy)) * v * 1.31,
                        0.0,
                    ),
                )
            )
        assert not any(r.error for r in c.apply_batch_sync(boot, False))
        for _ in range(warm):
            w.tick()
        h = []
        last = 0
        for step in range(spec.get("steps", 200) + 1):
            if film:
                time.sleep(0.050)
            snap = w.get_snapshot()
            raw = []
            for a in cars:
                item = snap.find(a.id)
                p = item.get_transform()
                v = item.get_velocity()
                raw.append(
                    [p.location.x, p.location.y, p.location.z, p.rotation.yaw, v.x, v.y]
                )
            pos = np.array(raw)
            U = np.array([[ca, -sa], [sa, ca]])
            x, y = ((pos[:, :2] - [ox, oy]) @ U).T
            v, vy = (pos[:, 4:6] @ U).T
            ab = (
                np.maximum(0, np.minimum(4.0, (h[-1][1] - v[:4]) / dt))
                if h
                else np.zeros(4)
            )
            h.append(np.array([x[:4], v[:4], ab]))
            if step % 6 == 0:
                if mode == "coast":
                    last, info = 0.0, {}
                else:
                    last, info = decide(h, [g1, g2], mode, (y[1], vy[1]))
            new = [last, 4.0 * (step >= spec["fb"] and which != "cross")]
            for j, d in enumerate([spec["d1"], spec["d2"]]):
                f = 2 + j
                e = [0, 2][j]
                p, wv, t = h[max(0, step - d)]
                new.append(
                    float(
                        follow(p[e] - p[f] - length, [g1, g2][j], wv[f] - wv[e], t[e])
                    )
                )
            new.extend([4.0 * (poses[i][3] == 0) for i in (4, 5)])
            steer = 0.0
            if which == "merge":
                a = np.clip((step - 10) / 48.0, 0, 1)
                target = 3.5 * (1 - 3 * a * a + 2 * a * a * a)
                dydt = 3.5 * (-6 * a + 6 * a * a) / 2.4
                steer = float(
                    np.clip(
                        0.16 * (target - y[1]) + 0.124 * (dydt - vy[1]), -0.30, 0.30
                    )
                )
            cmds = [
                carla.command.ApplyVehicleControl(
                    a.id,
                    carla.VehicleControl(
                        brake=min(1.0, new[j] * 0.25), steer=(steer if j == 1 else 0.0)
                    ),
                )
                for j, a in enumerate(cars)
            ]
            assert not any(r.error for r in c.apply_batch_sync(cmds, False))
            logs.append(
                dict(
                    step=step,
                    frame=snap.frame,
                    x=x.tolist(),
                    y=y.tolist(),
                    v=v.tolist(),
                    vy=vy.tolist(),
                    xyz=raw,
                    steer1=steer,
                    cmd=new,
                    info=info if step % 6 == 0 else {},
                )
            )
            w.tick()
        for _ in range(6):
            w.tick()
        time.sleep(0.07)
        if film:
            for _ in range(80):
                if all(row["frame"] in frames for row in logs):
                    break
                time.sleep(0.025)
            absent = [row["frame"] for row in logs if row["frame"] not in frames]
            if absent:
                raise RuntimeError(
                    "missing CARLA RGB frames, rerun this episode: " + str(absent)
                )
        obj = dict(
            spec=spec,
            mode=mode,
            camera=camera,
            origin=[ox, oy, yaw],
            actors=ids,
            log=logs,
            collisions=sorted(ev for ev in events if ev[0] <= logs[-1]["frame"]),
        )
        assert not events or min(ev[0] for ev in events) > logs[0]["frame"], events[:3]
        with gzip.open(str(out / (mode + ".json.gz")), "wt") as fh:
            json.dump(obj, fh)
        if film:
            with open(str(out / (mode + ".bgra")), "wb") as fh:
                for row in logs:
                    fh.write(frames[row["frame"]])
        print(
            out.name,
            mode,
            "minRT",
            round(min(l["x"][2] - l["x"][3] - L for l in logs), 2),
            "first",
            [(v[0] - logs[0]["frame"], *v[1:3]) for v in obj["collisions"][:2]],
            "F",
            np.round([x[1], y[1]], 2),
            "E",
            round(x[0], 2),
            "ctrl",
            "".join(chr(65 + int(2 * r["cmd"][0])) for r in logs[::6]),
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
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["ego", "coast", "mean", "direct", "noP"],
        default=["noP", "mean"],
    )
    args = p.parse_args()
    c = carla.Client("127.0.0.1", args.port)
    c.set_timeout(50.0)
    print("server", c.get_server_version())
    w = c.get_world()
    assert w.get_map().name.endswith("Town10HD_Opt")
    assert not w.get_actors().filter("vehicle.*")
    original = w.get_settings()
    cfg = w.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = 0.05
    cfg.no_rendering_mode = not args.film
    cfg.max_substep_delta_time = 0.005
    cfg.max_substeps = 10
    w.apply_settings(cfg)
    lights = w.get_actors().filter("traffic.traffic_light*")
    for a in lights:
        a.set_state(carla.TrafficLightState.Off)
        a.freeze(True)
    w.set_weather(
        carla.WeatherParameters(
            cloudiness=8.0, sun_altitude_angle=83.0, sun_azimuth_angle=270.0
        )
    )
    try:
        for name, spec in json.loads(args.cases.read_text()).items():
            for m in args.modes:
                episode(c, w, spec, m, args.out / name, args.film)
    finally:
        for a in lights:
            a.freeze(False)
        w.apply_settings(original)
