from road_data import *
if __name__=='__main__':
    train=[(ds,r+int(ds=='highD'),part) for part,indices in [('train',range(6)),('val',range(6,8)),('cal',range(8,10))] for r in indices for ds in DOM if not (ds=="rounD" and r<2)]
    assert root.parent==Path(__file__).parent,root
    with Pool(5) as pool:pool.map(build,train,chunksize=1)
