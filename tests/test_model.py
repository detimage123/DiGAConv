import torch
from digaconv.model import DiGAConv, DiGAConvSystem


def test_dynamic_conv_matches_individual_convolutions():
    torch.manual_seed(13)
    layer=DiGAConv(4,3,'raw')
    x,g=torch.randn(3,4,11,11),torch.randn(3,36)
    expected=torch.cat([torch.nn.functional.conv2d(x[i:i+1],layer.weight*g[i].reshape(1,4,3,3),layer.bias,padding=1) for i in range(3)])
    torch.testing.assert_close(layer(x,g),expected)


def test_stages_and_no_gt_inference():
    torch.manual_seed(3)
    model=DiGAConvSystem(width=4,blocks=2)
    lms,pan,gt=torch.rand(2,4,32,32),torch.rand(2,1,32,32),torch.rand(2,4,32,32)
    for stage,trainable in [('s1',{'ssfe','dgnet'}),('s2',{'cgfe','diffusion'}),('s3',{'dgnet'})]:
        model.configure_stage(stage).train()
        model.zero_grad(set_to_none=True)
        result=model(lms,pan,gt)
        loss=result if stage=='s2' else (result-gt).abs().mean()
        loss.backward()
        for name in ['ssfe','cgfe','diffusion','dgnet']:
            module=getattr(model,name)
            assert all(p.requires_grad == (name in trainable) for p in module.parameters())
            if name not in trainable:
                assert all(p.grad is None for p in module.parameters())
    model.eval()
    noise=torch.randn(2,model.guidance_dim)
    with torch.no_grad():
        a=model(lms,pan,gt,noise=noise)
        b=model(lms,pan,1-gt,noise=noise)
    torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_diffusion_final_step_coefficient():
    model=DiGAConvSystem(width=4,blocks=1)
    torch.testing.assert_close(model.diffusion.coefficient_x0[0],torch.tensor(1.),rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(model.diffusion.coefficient_xt[0],torch.tensor(0.))
