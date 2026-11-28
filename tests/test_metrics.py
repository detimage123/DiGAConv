import numpy as np
import pytest
from digaconv.metrics import evaluate_image,q2n,sam,ergas,scc


@pytest.mark.parametrize('bands',[4,8])
def test_identity_and_gain(bands):
    x=np.random.default_rng(7).uniform(60,500,(64,64,bands))
    metrics=evaluate_image(x,x,radiometric_max=1023)
    assert metrics['SAM'] < 1e-5
    assert metrics['ERGAS'] == 0
    assert abs(metrics['Q2n']-1) < 1e-10
    assert abs(metrics['SCC']-1) < 1e-12
    y=x*1.1
    assert sam(x,y) < 1e-5
    assert ergas(x,y) > 0
    assert q2n(x,y) < 1
    assert abs(scc(x,y)-1)<1e-12


def test_distortion_and_power_of_two_padding():
    x=np.random.default_rng(8).uniform(30,800,(47,51,4))
    y=np.roll(x,3,axis=0)
    assert q2n(x,y)<q2n(x,x)
    assert scc(x,y)<scc(x,x)
    assert np.isfinite(q2n(x[...,:3],x[...,:3]))


def test_float_metric_scale_invariance():
    rng=np.random.default_rng(3)
    x=rng.uniform(70,600,(64,64,4))
    y=x+rng.normal(0,2,x.shape)
    for fn in [sam,ergas,scc]:
        assert np.isclose(fn(x,y),fn(x/1023,y/1023),atol=1e-10)
    assert np.isclose(q2n(x,y,quantize=False),q2n(x/1023,y/1023,quantize=False),atol=1e-10)
