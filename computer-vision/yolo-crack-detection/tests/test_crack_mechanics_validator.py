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
            {'tortuosity', 'texture', 'intensity_profile', 'substrate_texture'},
        )
        self.assertIn(
            result['material_verdict'],
            {'concrete_like', 'non_concrete_like', 'uncertain'},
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

    def test_empty_mask_is_never_verified_even_at_zero_threshold(self):
        validator = ConcreteCrackMechanicsValidator(acceptance_threshold=0.0)
        crop = np.full((32, 32), 128, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)

        result = validator.evaluate(crop, mask)

        self.assertFalse(result['verified'])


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

    def test_substrate_texture_distinguishes_isotropic_rough_surface_from_wood_grain(self):
        size = 128
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.line(mask, (16, 64), (112, 64), 255, 3)
        rng = np.random.default_rng(42)
        y, _ = np.indices((size, size))
        concrete_like = np.clip(
            128 + rng.normal(0, 25, (size, size)), 0, 255
        ).astype(np.uint8)
        wood_grain = np.clip(
            128 + 35 * np.sin(y * 0.7) + rng.normal(0, 4, (size, size)),
            0,
            255,
        ).astype(np.uint8)

        concrete_result = self.validator.analyze_substrate_texture(concrete_like, mask)
        wood_result = self.validator.analyze_substrate_texture(wood_grain, mask)

        self.assertEqual(concrete_result['verdict'], 'concrete_like')
        self.assertEqual(wood_result['verdict'], 'non_concrete_like')
        self.assertGreater(
            wood_result['gabor']['directional_anisotropy'],
            concrete_result['gabor']['directional_anisotropy'],
        )

    def test_smooth_substrate_returns_uncertain(self):
        image = np.full((64, 64), 128, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(mask, (8, 32), (56, 32), 255, 3)

        result = self.validator.analyze_substrate_texture(image, mask)

        self.assertEqual(result['verdict'], 'uncertain')

    def test_directional_wood_texture_is_rejected_even_with_low_entropy(self):
        size = 128
        y, _ = np.indices((size, size))
        image = np.where((y // 4) % 2, 170, 70).astype(np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.line(mask, (16, 64), (112, 64), 255, 3)

        result = self.validator.analyze_substrate_texture(image, mask)

        self.assertLess(result['glcm']['entropy'], self.validator.min_substrate_entropy)
        self.assertEqual(result['verdict'], 'non_concrete_like')

    def test_non_concrete_texture_blocks_final_crack_verdict(self):
        size = 128
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.line(mask, (16, 64), (112, 64), 255, 3)
        rng = np.random.default_rng(42)
        y, _ = np.indices((size, size))
        wood_grain = np.clip(
            128 + 35 * np.sin(y * 0.7) + rng.normal(0, 4, (size, size)),
            0,
            255,
        ).astype(np.uint8)
        validator = ConcreteCrackMechanicsValidator(acceptance_threshold=0.0)

        result = validator.evaluate(wood_grain, mask)

        self.assertTrue(result['crack_plausible'])
        self.assertEqual(result['material_verdict'], 'non_concrete_like')
        self.assertFalse(result['verified'])

    def test_candidate_mask_extracts_dark_line_without_marking_full_frame(self):
        image = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.line(image, (8, 32), (56, 32), (25, 25, 25), 3)

        mask = self.validator.extract_candidate_mask(image)

        self.assertEqual(mask.shape, image.shape[:2])
        self.assertGreater(cv2.countNonZero(mask), 0)
        self.assertLess(cv2.countNonZero(mask), mask.size // 4)

    def test_candidate_mask_is_empty_for_uniform_surface(self):
        image = np.full((64, 64, 3), 180, dtype=np.uint8)

        mask = self.validator.extract_candidate_mask(image)

        self.assertEqual(cv2.countNonZero(mask), 0)


if __name__ == '__main__':
    unittest.main()
