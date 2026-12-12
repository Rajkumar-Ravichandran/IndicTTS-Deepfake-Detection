import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    torch = None
    nn = None
else:
    import torch
    import torch.nn as nn

    from model_architecture import LightDeepfakeDetectionModel


@unittest.skipUnless(
    torch is not None, "PyTorch is not installed in this test environment"
)
class ModelLogitTests(unittest.TestCase):
    def test_confident_wrong_prediction_keeps_corrective_gradient(self):
        model = LightDeepfakeDetectionModel().eval()
        with torch.no_grad():
            model.fc2.weight.zero_()
            model.fc2.bias.fill_(-100.0)

        logits = model(
            torch.zeros(1, 1, 64, 8),
            torch.zeros(1, 1, 20, 8),
            torch.zeros(1, 1),
        )
        loss = nn.BCEWithLogitsLoss()(logits, torch.ones_like(logits))
        loss.backward()

        self.assertAlmostEqual(loss.item(), 100.0)
        self.assertLess(model.fc2.bias.grad.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
