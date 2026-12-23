import unittest

import torch

from module import WEMReg
from mulo import MuLO


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MuLO(16, 10, rank=4, heads=2)
        # Avoid trivial identity predictions from the initial zero mixer.
        torch.nn.init.normal_(self.model.action_encoder[-1].weight, std=.2)
        self.z = torch.randn(3, 4, 16)
        self.a = torch.randn(3, 3, 10)

    def test_causal_history(self):
        pred = self.model(self.z[:, :3], self.a)
        for t in range(1, 4):
            short = self.model(self.z[:, :t], self.a[:, :t])
            torch.testing.assert_close(short, pred[:, :t])

    def test_rollout_matches_parallel_updates_on_same_history(self):
        seq = self.model.rollout_features(self.z[:, 0], self.a)
        inputs = torch.cat([self.z[:, :1], seq[:, :-1]], dim=1)
        torch.testing.assert_close(self.model(inputs, self.a), seq)
        end = self.model.rollout_features(self.z[:, 0], self.a, terminal_only=True)
        torch.testing.assert_close(end, seq[:, -1])

    def test_prediction_and_regularization(self):
        z = self.z.requires_grad_()
        pred = self.model(z[:, :-1], self.a)
        loss = (pred - z[:, 1:]).square().mean() + 3 * WEMReg(32)(z.transpose(0, 1))
        loss.backward()
        for param in [z, *self.model.parameters()]:
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm(), 0)
