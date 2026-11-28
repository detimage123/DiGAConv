import torch

from digaconv.model import DiGAConvSystem


def test_average_condition_encoder_warm_starts_and_trains_without_changing_teacher():
    original = DiGAConvSystem(width=4, blocks=2)
    repaired = DiGAConvSystem(width=4, blocks=2, condition_pool='avg')
    repaired.load_state_dict(original.state_dict(), strict=True)
    lms, pan, gt = torch.rand(2, 4, 32, 32), torch.rand(2, 1, 32, 32), torch.rand(2, 4, 32, 32)
    torch.testing.assert_close(repaired.encode_guidance(lms, pan, gt), original.encode_guidance(lms, pan, gt))
    repaired.configure_stage('s2').train()
    loss = repaired.diffusion_loss(lms, pan, gt)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in repaired.cgfe.parameters())
    assert all(p.grad is None for p in repaired.dgnet.parameters())


def test_average_condition_pool_does_not_select_one_extreme_pixel():
    model = DiGAConvSystem(width=4, blocks=2, condition_pool='avg')
    ordinary = torch.ones(1, 8, 16, 16)
    extreme = ordinary.clone();extreme[..., 0, 0] = 101
    change = model.cgfe.pool(extreme) - model.cgfe.pool(ordinary)
    torch.testing.assert_close(change, torch.full_like(change, 100 / 256))
