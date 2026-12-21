"""RGB readout pacing and camera pose for display; controls unchanged."""
from pathlib import Path
p=Path(__file__).with_name('carla21.py')
s=p.read_text().replace('24.,144.,29.','11.,29.64,28.').replace('pitch=-77','pitch=-80')
s=s.replace('137.38','24.7').replace('math.radians(.32)','math.radians(.159)').replace('yaw=.32','yaw=.159').replace('yaw=-89.68','yaw=-89.841')
s=s.replace('            snap=w.get_snapshot()', '            time.sleep(.04)\n            snap=w.get_snapshot()')
s=s.replace('            with open(str(out/(mode+', '            print("camera",len(frames),"missing", [r["step"] for r in logs if r["frame"] not in frames])\n            with open(str(out/(mode+')
s=s.replace("'fov','70'","'fov','101'").replace('    original=w.get_settings()', '    w.get_spectator().set_transform(carla.Transform(carla.Location(11.,24.7,8.)));w.set_weather(carla.WeatherParameters(cloudiness=10.,sun_altitude_angle=70.,sun_azimuth_angle=270.))\n    original=w.get_settings()')
exec(compile(s,str(p),'exec'))
