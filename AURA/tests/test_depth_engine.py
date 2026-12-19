"""Depth tuning: configurable resolution, real timings and display smoothing."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from config.settings import DepthSettings
from src.perception.depth_engine import DepthEngine


@pytest.fixture
def engine():
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.prediction = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)

        def forward(self, pixel):
            time.sleep(0.015)
            return SimpleNamespace(predicted_depth=self.prediction)

    result = DepthEngine(DepthSettings(device="cpu", smoothing=True,
        smoothing_alpha=0.5, warmup_iters=0))
    result._model = Model()
    result._processor = lambda **kwargs: {"pixel_values": torch.ones(1, 3, 4, 4)}
    return result


def test_forward_pass_included_in_reported_time(engine):
    result = engine.infer(np.zeros((8, 8, 3), np.uint8))
    assert result.inference_ms >= 14


def test_smoothing_affects_preview_and_preserves_raw_depth(engine):
    import torch
    from src.perception.depth_engine import colorize_depth

    image = np.zeros((8, 8, 3), np.uint8)
    first = engine.infer(image, timestamp=10)
    engine._model.prediction = torch.flip(engine._model.prediction, dims=[2])
    second = engine.infer(image, timestamp=10.03)
    unsmoothed = colorize_depth(second.depth)
    assert not np.array_equal(second.viz, unsmoothed)
    assert np.allclose(second.depth, np.fliplr(first.depth))
    # A discontinuity starts a new preview, without blending an old scene.
    third = engine.infer(image, timestamp=12)
    assert np.array_equal(third.viz, colorize_depth(third.depth))


def test_configured_size_is_passed_to_processor(monkeypatch):
    import transformers
    import torch

    received = {}

    def processor(model_id, **kwargs):
        received.update(kwargs)
        return object()

    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", processor)
    monkeypatch.setattr(transformers.AutoModelForDepthEstimation, "from_pretrained",
        lambda *args, **kwargs: torch.nn.Linear(1, 1))
    engine = DepthEngine(DepthSettings(device="cpu", input_size=280, warmup_iters=0))
    engine.load()
    assert received["size"] == {"height": 280, "width": 280}
