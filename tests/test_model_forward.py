import torch

from anima_weimaraner.models import CAWMMambaBackbone


def test_cawm_forward_shapes():
    model = CAWMMambaBackbone(channels=32, weather_dim=48, wssb_blocks=2)
    vis = torch.rand(2, 3, 128, 128)
    ir = torch.rand(2, 3, 128, 128)

    out = model(vis, ir)
    assert out.fused_image.shape == vis.shape
    assert out.weather_embedding.shape == (2, 48)
