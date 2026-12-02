from types import SimpleNamespace

import numpy as np
import pytest

from fovea.replay import verify_replay


class RecordingModel:
    frame = SimpleNamespace(scene=512)

    def __init__(self, drop_state=False):
        self.drop_state = drop_state
        self.calls = []

    def run(self, scene, fixations, *, boxes, canvas=None, **options):
        self.calls.append((len(fixations), canvas))
        state = 0 if canvas is None or self.drop_state else canvas
        steps = []
        counts = []
        for point, (layout,) in zip(fixations, boxes, strict=True):
            state += int(point.sum())
            counts.append(len(layout))
            steps.append(np.full((32, 32, 1), state, dtype=np.float32))
        return dict(features=np.array([steps]), tokens=np.array([counts]), last=state)


def test_replay_uses_canvas_and_observed_counts():
    model = RecordingModel()
    result = verify_replay(model, None, budget=126)
    assert model.calls == [(2, None), (1, None), (1, 512)]
    assert result["tokens"] == [124, 124]
    assert result["max_abs_error"] == [0, 0]


def test_replay_detects_lost_memory():
    with pytest.raises(AssertionError):
        verify_replay(RecordingModel(drop_state=True), None)


def test_out_of_frame_fixation():
    with pytest.raises(ValueError, match="inside the frame"):
        verify_replay(RecordingModel(), None, second=(512, 10))
