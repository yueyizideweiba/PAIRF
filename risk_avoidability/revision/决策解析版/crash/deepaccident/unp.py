import pickle,io,numpy as np
class Plain(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={("numpy.core.multiarray","_reconstruct"):np._core.multiarray._reconstruct, ("numpy","ndarray"):np.ndarray, ("numpy","dtype"):np.dtype}
  return allowed[module,name]
def read(path):
 with open(path,'rb') as f:return Plain(f).load()
if __name__=='__main__':
 import glob
 d=read(glob.glob("raw/*/*/calib/*/*.pkl")[0]);print(d.keys())
 for k in d.keys():
  if k in ('ego_to_world','lidar_to_ego','ego2world','lidar2ego'):print(k,d[k])
