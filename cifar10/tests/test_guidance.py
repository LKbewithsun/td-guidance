"""CPU checks for the TD objective and the sampler update."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guided_sampler import sample_batch
from td_objectives import semi_gradient_forward_kl


class GuidanceTests(unittest.TestCase):
    def test_forward_kl_has_only_online_gradient(self):
        online = torch.tensor([[0.2, -0.3, 1.0]], requires_grad=True)
        cleaner = torch.tensor([[1.1, 0.3, -0.4]], requires_grad=True)
        semi_gradient_forward_kl(online, cleaner).loss.backward()
        torch.testing.assert_close(online.grad, online.softmax(-1) - cleaner.softmax(-1))
        self.assertIsNone(cleaner.grad)

    def test_sampling_guidance_sign_and_zero_scale(self):
        labels = torch.tensor([0])
        schedule = SimpleNamespace(
            timesteps=[torch.tensor(0)],
            alphas_cumprod=torch.tensor([0.75]),
            step=lambda eps, *_a, **_kw: SimpleNamespace(prev_sample=eps),
        )

        def unet(images, _time):
            return SimpleNamespace(sample=torch.zeros_like(images))

        def classifier(images, _time):
            pixel = images[:, 0, 0, 0]
            return torch.stack([pixel, torch.zeros_like(pixel)], dim=-1)

        draw = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(3))
        guided = sample_batch(unet, schedule, classifier, labels, 1, 1,
                              torch.Generator().manual_seed(3))
        expected = torch.zeros_like(draw)
        expected[:, 0, 0, 0] = -0.5 * (1 - draw[:, 0, 0, 0].sigmoid())
        torch.testing.assert_close(guided, expected)

        def unused_classifier(*_a):
            self.fail("sampling at scale zero evaluated the classifier")

        unguided = sample_batch(unet, schedule, unused_classifier, labels, 0, 1,
                                torch.Generator().manual_seed(3))
        torch.testing.assert_close(unguided, torch.zeros_like(draw))


if __name__ == "__main__":
    unittest.main()
