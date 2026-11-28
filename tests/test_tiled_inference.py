import pytest
import torch

from digaconv.inference import predict_tiled
from digaconv.evaluate import predict_tta


class PointwiseModel:
    guidance_dim = 4

    def predict(self, lms, pan, noise=None):
        return lms + 0.125 * pan + noise[:, :1, None, None]


@pytest.mark.parametrize('shape', [(128, 128), (79, 105), (9, 13)])
def test_overlap_preserves_pointwise_prediction_and_image_boundaries(shape):
    lms = torch.rand(1, 4, *shape)
    pan = torch.rand(1, 1, *shape)
    seed = 75
    noise = torch.randn(1, 4, generator=torch.Generator().manual_seed(seed))
    expected = lms + 0.125 * pan + noise[:, :1, None, None]
    actual = predict_tiled(PointwiseModel(), lms, pan,
                           torch.Generator().manual_seed(seed), batch_size=7)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_local_guidance_noise_is_independent_of_tile_batch_size():
    lms, pan = torch.rand(1, 4, 93, 113), torch.rand(1, 1, 93, 113)
    outputs = [predict_tiled(PointwiseModel(), lms, pan,
               torch.Generator().manual_seed(81), batch_size=batch) for batch in (1, 17)]
    torch.testing.assert_close(*outputs, rtol=0, atol=0)


def test_tiled_tta_restores_orientation_and_retains_fixed_noise():
    lms, pan = torch.rand(1, 4, 79, 105), torch.rand(1, 1, 79, 105)
    expected = predict_tta(PointwiseModel(), lms, pan, 88, tile_size=64)
    actual = predict_tta(PointwiseModel(), lms, pan, 88, tta='x8', tile_size=64)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
