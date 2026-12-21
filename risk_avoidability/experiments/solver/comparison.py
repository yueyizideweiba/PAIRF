"""Shared-input risk readouts for controlled comparisons, not original pipelines.

Fan et al. (2026), doi:10.1109/ACCESS.2026.3747316 Eq. 21.
Weiss & Behl (2025), arXiv:2507.18819 Eqs. 16-22. The 'fixed' option
uses the spatial order in Table I. 'conditional' evaluates the same spatial
integral in standardized coordinates to resolve very narrow Gaussians.
All outputs are rankings/scores. A unit interval does not imply calibration.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from .path_contact import inputs, T, longitudinal


@lru_cache(None)
def _library(device):
    source = Path(__file__).with_suffix('.cu')
    dest = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'qtp_contact'
    dest.mkdir(parents=True, exist_ok=True)
    arch = ''.join(map(str, torch.cuda.get_device_capability())) if device == 'cuda' else 'cpu'
    cmd = ['nvcc', '-arch=sm_'+arch, '-Xcompiler', '-fPIC'] if device == 'cuda' else ['g++', '-x', 'c++', '-fPIC']
    lib = dest / ('comparison_'+arch+'_'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            obj = Path(tmp)/'score.so'
            subprocess.run(cmd+['-shared', '-O3', str(source), '-o', str(obj)], check=True)
            obj.replace(lib)
    fn = ctypes.CDLL(str(lib)).compute
    fn.argtypes = [ctypes.c_void_p]*6+[ctypes.c_int]*7+[ctypes.c_void_p]
    return fn


def prepare(es, targets, predictions, times, hold):
    s, R = inputs(es, targets, predictions, steps=15)
    s = s[:, 0].astype(float)
    B = len(es)
    v = np.linalg.norm([e.velocity for e in es], axis=1)
    d = longitudinal(v, times).reshape(B, 8, -1)[:, [0] if hold else [0,1,2,3,5,6,7]]
    # Restore absolute longitudinal displacement before interpolation.
    s[..., 0] += v[:, None, None]*T
    o = np.array([t.position for t in targets])-np.array([e.position for e in es])
    init = np.zeros_like(s[:, :, :1])
    init[:, :, 0, :2] = np.einsum('bi,bij->bj', o, R)[:, None]
    idx = np.searchsorted(T, times)
    u = ((times-idx*.2)*5)[None, None, :, None]
    prev = np.concatenate([init, s], axis=2)[:, :, idx]
    cur = s[:, :, idx]
    x, y, a, b, _, _, c = np.moveaxis((prev*(1-u)+cur*u)[..., :7], -1, 0)
    si, co, p = [cur[..., j] for j in (4, 5, 11)]
    sx = np.hypot(a, b)
    cy = (a*c-b*b)/sx
    if (cy <= 0).any():
        raise ValueError("Nonpositive conditional scale")
    ew, _, el = np.array([e.dimensions for e in es]).T[:, :, None, None]/2
    ow, _, ol = np.array([e.dimensions for e in targets]).T[:, :, None, None]/2
    packed = [x,y,sx,b*(a+c)/sx,cy,np.hypot(b,c),p,el,ew,ol*co,ol*si,-ow*si,ow*co]
    return np.stack(np.broadcast_arrays(*packed), axis=-1), d, R


def scores(es, targets, predictions, method, grid=((0., 0.),), *, hold=False,
           order=None, time_order=24, device=None, diagnostics=False):
    """Return (actor, 7 actions or hold only, origin). Grid offsets are ego-local."""
    code = {'ru':0, 'ru5':0, 'fixed':1, 'conditional':2}[method]
    if order is None:
        order = 12 if code == 1 else 32
    if not 1 <= order <= 256 or not 1 <= time_order <= 256:
        raise ValueError('Invalid quadrature order')
    grid = np.asarray(grid, float)
    if grid.ndim != 2 or grid.shape[1] != 2 or not len(grid) or not np.isfinite(grid).all():
        raise ValueError("Expected finite origin offsets")
    t, weights = leggauss(time_order)
    times = 1.5*(t+1) if code else (T if method=="ru5" else np.arange(1,76)/25)
    weights = 1.5*weights if code else np.exp(-.1*times)
    p, d, _ = prepare(es, targets, predictions, times, hold)
    B, A, L = d.shape
    K, G = p.shape[1], len(grid)
    if B*A*G >= 2**29 or p.size >= 2**31:
        raise ValueError("Split batch")
    device = device or ('cuda' if torch.cuda.is_available() and shutil.which('nvcc') else 'cpu')
    if device not in ('cuda','cpu'):
        raise ValueError(device)
    args = [torch.as_tensor(np.ascontiguousarray(r), dtype=torch.float64, device=device)
            for r in (p, grid, d, np.stack(leggauss(order), -1), weights)]
    out = torch.empty((B,A,G,2), dtype=torch.float64, device=device)
    stream = torch.cuda.current_stream().cuda_stream if device == 'cuda' else None
    rc = _library(device)(*[r.data_ptr() for r in args], out.data_ptr(), B,G,A,K,L,order,code,stream)
    if rc:
        raise RuntimeError(rc)
    values, over = np.moveaxis(out.cpu().numpy(), -1, 0)
    if not np.isfinite(values).all():
        raise ArithmeticError('Invalid score')
    return (values, over) if diagnostics else values


def centers(s):
    """Deterministic-path ablation. Same OBB, weights and 75 samples as the main method."""
    a, b, si, co = [s[...,j] for j in (0,1,4,5)]
    hit = ((abs(a)<=s[...,7]) & (abs(b)<=s[...,8]) &
           (abs(a*co+b*si)<=s[...,9]) & (abs(a*si-b*co)<=s[...,10]))
    return (hit.any(-1)*s[...,0,11]).sum(2).clip(0,1)
