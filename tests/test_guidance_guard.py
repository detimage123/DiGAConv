import torch

from digaconv.model import DGNet, DiGAConvSystem


def test_guard_leaves_in_range_checkpoint_predictions_unchanged():
    original = DiGAConvSystem(width=4, blocks=2)
    guarded = DiGAConvSystem(width=4, blocks=2, guidance_rms_limits=[100, 100])
    guarded.load_state_dict(original.state_dict(), strict=True)
    with torch.no_grad():
        original.dgnet.tail.weight.normal_(0, 0.01)
        guarded.load_state_dict(original.state_dict())
    lms, pan = torch.rand(1, 4, 32, 32), torch.rand(1, 1, 32, 32)
    noise = torch.randn(1, original.guidance_dim)
    torch.testing.assert_close(original.predict(lms, pan, noise=noise),
                               guarded.predict(lms, pan, noise=noise), rtol=0, atol=0)


def test_guard_bounds_every_dynamic_block_and_handles_zero_guidance_gradients():
    network = DGNet(width=4, blocks=2, guidance_rms_limits=[0.8, 0.9])
    seen = []
    for block in network.blocks:
        block.register_forward_pre_hook(lambda module, args: seen.append(args[1].detach()))
    lms, pan = torch.rand(2, 4, 16, 16), torch.rand(2, 1, 16, 16)
    guidance = (100 * torch.randn(2, 36)).requires_grad_()
    network(lms, pan, guidance).sum().backward()
    for value, limit in zip(seen, [0.8, 0.9]):
        assert value.square().mean(-1).sqrt().max() <= limit + 1e-6
    assert torch.isfinite(guidance.grad).all()
    zero = torch.zeros(2, 36, requires_grad=True)
    network(lms, pan, zero).sum().backward()
    assert torch.isfinite(zero.grad).all()
