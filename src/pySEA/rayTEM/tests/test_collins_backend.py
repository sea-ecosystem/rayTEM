"""Tensor wave transport agrees with the established NumPy Collins implementation."""
import numpy as np
import pytest
from pySEA.rayTEM.waveoptics import CollinsPlan,collins_intensity_on_grid
from pySEA.rayTEM.collins import CollinsTransfer
from pySEA.rayTEM import Drift,Lens
from pySEA.rayTEM.seashells import make_wavefield_signal,read_collins_wavefield


def test_tensor_collins_near_far_and_detector_sampling():
    torch=pytest.importorskip('torch')
    n=32;dx=2e-10;lam=2.5e-12
    x=(np.arange(n)-n//2)*dx;X,Y=np.meshgrid(x,x)
    field=np.exp(-(X**2+Y**2)/(1e-9)**2).astype(complex)
    for distance in (1e-7,1e-3):
        matrix=np.eye(4);matrix[0,1]=matrix[2,3]=distance
        plan=CollinsPlan(field.shape,np.eye(2)*dx,np.zeros((2,2)),lam,matrix)
        cpu=plan.apply(field);tensor=plan.apply(torch.tensor(field))
        assert isinstance(tensor,torch.Tensor)
        assert np.allclose(tensor.numpy(),cpu,rtol=1e-11,atol=1e-12)
        for pitch in (abs(plan.lattice_out[0,0])*2,abs(plan.lattice_out[0,0])/2):
            a=collins_intensity_on_grid(cpu,plan.lattice_out,[0.,0.],(n,n),pitch,pitch)
            bb=collins_intensity_on_grid(tensor,plan.lattice_out,[0.,0.],(n,n),pitch,pitch)
            assert isinstance(bb,torch.Tensor)
            assert np.allclose(bb.numpy(),a,rtol=1e-10,atol=1e-30)


def test_signal_handoff_keeps_tensor_wave():
    torch=pytest.importorskip('torch')
    field=torch.ones((16,16),dtype=torch.complex128)
    wave=make_wavefield_signal(field,2e-10,2e-10,2.5e-12)
    out=CollinsTransfer([Drift(length=1e-7),Lens(focal_length=1e-3)]).apply(wave)
    data,*_=read_collins_wavefield(out)
    from pySEA.rayTEM.seashells import wave_array
    assert isinstance(wave_array(data),torch.Tensor)
