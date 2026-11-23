import unittest

import cv2
import numpy as np

from src.utils.crack_mechanics_validator import ConcreteCrackMechanicsValidator


class ConcreteCrackMechanicsValidatorTests(unittest.TestCase):
    def setUp(self):
        self.validator = ConcreteCrackMechanicsValidator()

    def test_evaluate_returns_explainable_metrics(self):
        crop = np.full((64, 64), 150, dtype=np.uint8)
        cv2.line(crop, (12, 32), (52, 32), 30, 2)
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(mask, (12, 32), (52, 32), 255, 2)

        result = self.validator.evaluate(crop, mask)

        self.assertIn('verified', result)
        self.assertIn('mechanics_confidence', result)
        self.assertEqual(
            set(result['metrics']),
            {'tortuosity', 'texture', 'intensity_profile'},
        )
        self.assertGreaterEqual(result['mechanics_confidence'], 0.0)
        self.assertLessEqual(result['mechanics_confidence'], 1.0)

    def test_empty_mask_is_rejected(self):
        mask = np.zeros((32, 32), dtype=np.uint8)

        result = self.validator.validate_tortuosity(mask)

        self.assertFalse(result['passed'])
        self.assertEqual(result['tortuosity'], 0.0)

    def test_mismatched_crop_and_mask_are_rejected(self):
        crop = np.zeros((32, 32), dtype=np.uint8)
        mask = np.zeros((16, 16), dtype=np.uint8)

        with self.assertRaises(ValueError):
            self.validator.evaluate(crop, mask)


class GeometryAnalysisTests(unittest.TestCase):
    """Tests for ConcreteCrackMechanicsValidator.analyze_geometry."""

    def setUp(self):
        self.validator = ConcreteCrackMechanicsValidator()

    def test_empty_mask_returns_zeros(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        result = self.validator.analyze_geometry(mask)

        self.assertEqual(result['pixel_count'], 0)
        self.assertEqual(result['bounding_box'], (0, 0, 0, 0))
        self.assertEqual(result['average_width'], 0.0)
        self.assertEqual(result['compactness'], 0.0)

    def test_line_geometry(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(mask, (10, 32), (54, 32), 255, 3)

        result = self.validator.analyze_geometry(mask)

        self.assertGreater(result['pixel_count'], 0)
        self.assertGreater(result['bounding_box'][2], 0)  # width
        self.assertGreater(result['bounding_box'][3], 0)  # height
        self.assertGreater(result['perimeter'], 0)
        self.assertGreaterEqual(result['compactness'], 0.0)
        self.assertLessEqual(result['compactness'], 1.0)

    def test_circle_geometry(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 20, 255, -1)

        result = self.validator.analyze_geometry(mask)

        # Circle area = pi * r^2 = pi * 400 ≈ 1256
        self.assertGreater(result['pixel_count'], 1000)
        self.assertGreater(result['compactness'], 0.6)  # circle is compact
        self.assertEqual(len(result['bounding_box']), 4)

    def test_aspect_ratio_square(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:54, 10:54] = 255

        result = self.validator.analyze_geometry(mask)

        self.assertAlmostEqual(result['aspect_ratio'], 1.0, delta=0.1)


if __name__ == '__main__':
    unittest.main()
