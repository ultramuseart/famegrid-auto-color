import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from node import FameGridAutoColorCorrector


class FameGridAutoColorCorrectorTests(unittest.TestCase):
    def setUp(self):
        self.node = FameGridAutoColorCorrector()

    def test_published_defaults(self):
        inputs = self.node.INPUT_TYPES()["required"]
        expected = {
            "white_balance_power": 9,
            "auto_color_strength": 1.1,
            "contrast_clip_percent": 8.0,
            "saturation_strength": 0.25,
            "brightness": 0.1,
            "shadows": -0.15,
            "highlights": -0.2,
            "saturation": 0.05,
            "vibrance": 0.25,
        }
        for name, value in expected.items():
            self.assertEqual(inputs[name][1]["default"], value)

    def test_output_shape_dtype_and_range(self):
        image = torch.rand(2, 48, 64, 3, dtype=torch.float32)
        output, = self.node.correct(image)
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, image.dtype)
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_batch_items_are_analyzed_independently(self):
        first = torch.rand(1, 48, 64, 3)
        second = torch.zeros_like(first) + torch.tensor([0.1, 0.8, 0.2])
        first_output, = self.node.correct(first)
        batch_output, = self.node.correct(torch.cat((first, second), dim=0))
        self.assertTrue(torch.equal(first_output[0], batch_output[0]))

    def test_alpha_is_preserved(self):
        rgb = torch.rand(1, 32, 32, 3)
        alpha = torch.full((1, 32, 32, 1), 0.37)
        output, = self.node.correct(torch.cat((rgb, alpha), dim=-1))
        self.assertTrue(torch.equal(output[..., 3:], alpha))

    def test_manual_controls_are_bounded(self):
        image = torch.rand(1, 48, 64, 3)
        output, = self.node.correct(
            image,
            brightness=1.0,
            shadows=-1.0,
            highlights=1.0,
            saturation=1.0,
            vibrance=1.0,
        )
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_auto_curve_does_not_create_new_endpoint_clipping(self):
        ramp = torch.linspace(0.0, 1.0, 4096).reshape(1, 64, 64, 1)
        image = torch.cat(
            (
                ramp,
                torch.sqrt(ramp),
                ramp.square(),
            ),
            dim=-1,
        )
        output, = self.node.correct(
            image,
            normalize_saturation=False,
            brightness=0.0,
            shadows=0.0,
            highlights=0.0,
            saturation=0.0,
            vibrance=0.0,
        )
        self.assertLessEqual(int((output == 0.0).sum()), int((image == 0.0).sum()))
        self.assertLessEqual(int((output == 1.0).sum()), int((image == 1.0).sum()))

    def test_strength_above_one_does_not_extrapolate_technical_curve(self):
        ramp = torch.linspace(0.05, 0.95, 48 * 64).reshape(1, 48, 64, 1)
        image = torch.cat((ramp * 0.55, ramp * 0.75, ramp), dim=-1)
        common = dict(
            normalize_saturation=False,
            brightness=0.0,
            shadows=0.0,
            highlights=0.0,
            saturation=0.0,
            vibrance=0.0,
        )
        at_one, = self.node.correct(image, auto_color_strength=1.0, **common)
        above_one, = self.node.correct(image, auto_color_strength=1.1, **common)
        self.assertTrue(torch.equal(at_one, above_one))

    def test_small_cast_is_inside_the_adaptive_dead_zone(self):
        ramp = torch.linspace(0.05, 0.95, 48 * 64).reshape(1, 48, 64, 1)
        image = torch.cat((ramp, ramp * 0.98, ramp * 0.965), dim=-1)
        output, = self.node.correct(
            image,
            normalize_saturation=False,
            brightness=0.0,
            shadows=0.0,
            highlights=0.0,
            saturation=0.0,
            vibrance=0.0,
        )
        self.assertLess(float((output - image).abs().mean()), 0.001)

    def test_major_cast_still_receives_strong_correction(self):
        ramp = torch.linspace(0.05, 0.95, 48 * 64).reshape(1, 48, 64, 1)
        image = torch.cat((ramp * 0.55, ramp * 0.75, ramp), dim=-1)
        output, = self.node.correct(
            image,
            normalize_saturation=False,
            brightness=0.0,
            shadows=0.0,
            highlights=0.0,
            saturation=0.0,
            vibrance=0.0,
        )
        before_spread = (image.max(dim=-1).values - image.min(dim=-1).values).mean()
        after_spread = (output.max(dim=-1).values - output.min(dim=-1).values).mean()
        self.assertLess(float(after_spread), float(before_spread) * 0.65)

    def test_skin_dominant_scene_is_not_used_as_a_neutral_reference(self):
        exposure = torch.linspace(0.65, 1.0, 48 * 64).reshape(1, 48, 64, 1)
        complexion = torch.tensor([0.82, 0.58, 0.42]).reshape(1, 1, 1, 3)
        image = exposure * complexion
        output, = self.node.correct(
            image,
            normalize_saturation=False,
            brightness=0.0,
            shadows=0.0,
            highlights=0.0,
            saturation=0.0,
            vibrance=0.0,
            protect_skin=True,
        )
        self.assertTrue(torch.equal(output, image))


if __name__ == "__main__":
    unittest.main()
