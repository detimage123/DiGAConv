import numpy as np
from digaconv.full_metrics import matlab_bicubic_resize,interp23tap,block_uqi,evaluate_full


def test_resize_constant_and_identity():
    constant=np.full((64,64),37.)
    np.testing.assert_allclose(matlab_bicubic_resize(constant,.25),37,rtol=0,atol=1e-12)
    np.testing.assert_allclose(matlab_bicubic_resize(constant,1),constant,rtol=0,atol=1e-12)
    np.testing.assert_allclose(interp23tap(np.ones((16,16)),4),1,rtol=0,atol=1e-8)


def test_block_uqi_and_qnr_components():
    rng=np.random.default_rng(33)
    x=rng.uniform(100,700,(64,64))
    assert np.isclose(block_uqi(x,x),1)
    assert block_uqi(x,x*1.2)<1
    lms=np.stack([x,x*.7+30,x*.8+20,x*.9+10],axis=-1)
    ms=lms[::4,::4]
    metrics=evaluate_full(lms,lms,ms,x)
    assert abs(metrics['D_lambda'])<1e-12
    assert np.isclose(metrics['QNR'],1-metrics['D_s'])
