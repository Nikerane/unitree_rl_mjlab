import math
from types import SimpleNamespace
import pytest
import torch

from scripts.u20_relative_actions import RelativeTargets


@pytest.mark.parametrize("deg", (3.6,7.2))
def test_targets_respect_sign_scale_and_both_limits(deg):
    scale=torch.tensor([1.,2.,3.,1.,2.,3.])
    offset=torch.tensor([0.,.5,2.,-.3,0.,-.5])
    bounds=torch.stack((offset-scale, offset+scale), dim=1)
    mapping=SimpleNamespace(scale_rad=scale,offset_rad=offset,command_bounds_rad=bounds)
    rel=RelativeTargets(mapping,deg,"cpu")
    angle=math.radians(deg)
    q=offset.expand(5,6).clone()
    q[2]=bounds[:,1]-.02
    q[3]=bounds[:,0]+.02
    q[4]=bounds[:,1]+2*angle
    raw=torch.stack([torch.zeros(6),torch.tensor([.5,-.5,2.,-3.,1.,-1.]),
                     torch.ones(6),-torch.ones(6),torch.ones(6)])
    motor, target, ideal=rel.convert(q,raw)
    torch.testing.assert_close(ideal,q+angle*raw.clamp(-1,1))
    torch.testing.assert_close(target[0],q[0])
    torch.testing.assert_close(target[2],bounds[:,1])
    torch.testing.assert_close(target[3],bounds[:,0])
    torch.testing.assert_close(target[4],bounds[:,1])
    torch.testing.assert_close(offset+motor*scale,target)
    assert ((target[:4]-q[:4]).abs() <= angle+1e-6).all()
