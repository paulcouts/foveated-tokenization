import pytest

torch = pytest.importorskip("torch")
from fovea.learning import objective, probe_and_policy
from fovea.evaluation import predict
from fovea.episode import action_points
import numpy as np


def test_training_gradients_and_live_stop():
    probe, policy = probe_and_policy(4, 3, 4, "cpu")
    batch = dict(first=torch.randn(3,4), second=torch.randn(3,5,4),
                 label=torch.tensor([0,1,2]), spatial=torch.randn(3,16,16,4),
                 actions=torch.stack([torch.randperm(16)[:5] for _ in range(3)]))
    for stage, model in [("probe",probe), ("policy",policy)]:
        loss, score = objective(stage,batch,probe,policy)
        loss.backward()
        assert torch.isfinite(score) and any(p.grad.abs().sum() > 0 for p in model.parameters())
    class Observer:
        calls = 0
        def glimpse(self, scene, point, budget, state=None):
            self.calls += 1
            return np.ones((32,32,4),np.float32), self.calls, budget
    observer = Observer()
    config = dict(budget=127, grid=4, seed=42)
    row, _, _ = predict(observer,None,probe,policy,"adaptive",config,"cpu",1,threshold=0)
    assert row["steps"] == observer.calls == 1
    row, _, _ = predict(observer,None,probe,policy,"learned",config,"cpu",1)
    assert row["tokens"] == 254 and row["fixations"][1] in action_points(4).tolist()
