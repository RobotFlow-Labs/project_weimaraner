import torch

from anima_weimaraner.models import CAWMMambaBackbone
from anima_weimaraner.train import synthetic_batch, train_one_step


def test_train_step_runs():
    model = CAWMMambaBackbone(channels=16, weather_dim=48, wssb_blocks=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    vis, ir, gt = synthetic_batch(batch_size=1, image_size=64)

    result = train_one_step(model, optimizer, vis, ir, gt)
    assert result.loss >= 0.0
