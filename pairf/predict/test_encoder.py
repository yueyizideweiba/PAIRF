"""Unit checks for history masking, invariance to neighbour order and undirected lane hints."""
import torch
import numpy as np
import shapely as sh
from evaluate import model
from prepare import lane
import prepare

@torch.inference_mode()
def checks():
    torch.manual_seed(378)
    net=model('axis',37)
    assert sum(p.numel() for p in net.parameters())==285561
    x=torch.randn(8,151)
    soc=torch.randn(8,4,5,7)
    soc[...,6]=1
    soc[:4,1:]=0
    hints=torch.randn(8,36)
    m=torch.randn(8,120);v=torch.arange(8,dtype=torch.float32)
    def infer(s,a=hints):
        ret=net(torch.cat([x,s.flatten(1),a],1),m,v)
        assert all(torch.isfinite(t).all() for t in ret)
        assert (ret[1]>0).all()
        return torch.cat([t.reshape(8,-1) for t in ret],1)
    torch.testing.assert_close(infer(soc),infer(soc[:,[1,3,0,2]]),rtol=2e-5,atol=1e-5)
    blank=soc*0
    masked=soc.clone()
    masked[...,6]=0
    torch.testing.assert_close(infer(blank),infer(masked))
    # Four historical frames in the single-frame control must not affect the decoder.
    net=model('current_axis',37)
    past=soc.clone();past[:,:,:-1]=0
    torch.testing.assert_close(infer(past),infer(soc))
    net=model('history',37)
    torch.testing.assert_close(infer(soc,hints*0),infer(soc))
    axis=[(np.array([[0.,1.8],[21.,1.8]]),np.array([[0.,-1.8],[21.,-1.8]]))]
    pts=np.array([[1.,.25],[101.,.25]])
    R=np.tile(np.eye(2),(2,1,1));vel=np.array([3.1,3.1])
    z=lane(axis,pts,R,vel)
    assert not lane(None,pts,R,vel).any() and not z[1].any()
    np.testing.assert_allclose(z,lane([(l[::-1],r[::-1]) for l,r in axis],pts,R,vel),atol=1e-6)
    # Place two observations close together. Neither negative indices nor later rows may alter inputs.
    prepare.geometry=lambda *_:(sh.box(-200,-200,200,200),axis)
    ids=np.repeat([5,8],60); frames=np.tile(np.arange(60),2)
    a=np.array([[0.,0.,np.pi/2,2.,4.,4.,0.]]*120)
    a[:,0]=.16*frames;a[ids==8,1]=3.
    ix=np.array([0,1,19,20])
    ref=prepare.encode('inD',0,a,ids,frames,ix)
    a[frames>20,:2]=95.
    later=prepare.encode('inD',0,a,ids,frames,ix)
    for u,w in zip(ref,later):
        assert np.isfinite(u).all()
        np.testing.assert_array_equal(u,w)
    assert ref[5][0,:,:-1].sum()==0 and ref[5][0,:,-1,-1].sum()==1
    print('PASS: 285561 parameters, positive scales, neighbour permutation, empty and early history, future invariance, ablation masking, lane reversal and absent map.')
if __name__=='__main__':checks()
