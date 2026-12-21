import carla,sys
c=carla.Client('127.0.0.1',26880);c.set_timeout(100)
w=c.get_world();print(c.get_available_maps(),flush=True)
if len(sys.argv)>1:w=c.load_world(sys.argv[1])
print(w.get_map().name,w.get_map().get_spawn_points()[:2])
