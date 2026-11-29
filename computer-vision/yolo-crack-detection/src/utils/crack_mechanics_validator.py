"""Deterministic physical plausibility checks for candidate concrete cracks."""

import logging
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from src.utils.logging_setup import get_logger
except ImportError as exc:
    logger.error('Failed to import project logging setup: %s', exc)
    raise
else:
    logger = get_logger(__name__)


class ConcreteCrackMechanicsValidator:
    """Validate whether an image candidate has geometry and texture of a crack.

    The checks are deliberately conservative heuristics. They do not prove that
    a candidate is concrete; they provide a deterministic second-stage score
    that can reject geometrically or photometrically implausible detections.
    """

    def __init__(
        self,
        tortuosity_range: Tuple[float, float] = (1.05, 2.5),
        min_texture_variance: float = 10.0,
        min_profile_score: float = 0.15,
        acceptance_threshold: float = 0.6,
        min_substrate_entropy: float = 3.0,
        min_gabor_energy: float = 0.005,
        max_directional_anisotropy: float = 0.3,
    ):
        if tortuosity_range[0] <= 0 or tortuosity_range[1] < tortuosity_range[0]:
            raise ValueError('tortuosity_range must be a positive ascending range')
        if min_texture_variance < 0:
            raise ValueError('min_texture_variance must be non-negative')
        if not 0 <= min_profile_score <= 1:
            raise ValueError('min_profile_score must be between 0 and 1')
        if not 0 <= acceptance_threshold <= 1:
            raise ValueError('acceptance_threshold must be between 0 and 1')
        if min_substrate_entropy < 0:
            raise ValueError('min_substrate_entropy must be non-negative')
        if min_gabor_energy < 0:
            raise ValueError('min_gabor_energy must be non-negative')
        if not 0 <= max_directional_anisotropy <= 1:
            raise ValueError('max_directional_anisotropy must be between 0 and 1')

        self.tortuosity_range = tortuosity_range
        self.min_texture_variance = float(min_texture_variance)
        self.min_profile_score = float(min_profile_score)
        self.acceptance_threshold = float(acceptance_threshold)
        self.min_substrate_entropy = float(min_substrate_entropy)
        self.min_gabor_energy = float(min_gabor_energy)
        self.max_directional_anisotropy = float(max_directional_anisotropy)

    @staticmethod
    def _as_binary_mask(roi_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(roi_mask)
        if mask.ndim != 2 or mask.size == 0:
            raise ValueError('roi_mask must be a non-empty two-dimensional array')
        if mask.dtype != np.uint8:
            mask = mask.astype(np.float32)
            mask = (mask > 0).astype(np.uint8) * 255
        else:
            mask = (mask > 0).astype(np.uint8) * 255
        return mask

    @staticmethod
    def _skeletonize(mask: np.ndarray) -> np.ndarray:
        """Return a one-pixel skeleton using morphological erosion/opening."""
        skeleton = np.zeros_like(mask)
        work = mask.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while cv2.countNonZero(work):
            eroded = cv2.erode(work, kernel)
            opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, kernel)
            skeleton = cv2.bitwise_or(skeleton, cv2.subtract(eroded, opened))
            work = eroded
        return skeleton

    def extract_candidate_mask(self, image: np.ndarray) -> np.ndarray:
        """Extract the dominant dark, elongated candidate from a positive frame."""
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image.astype(np.uint8)
        else:
            raise ValueError('image must be a non-empty grayscale or BGR image')
        if gray.size == 0:
            raise ValueError('image must be a non-empty grayscale or BGR image')

        height, width = gray.shape
        min_dimension = min(height, width)
        block_size = min(31, min_dimension if min_dimension % 2 else min_dimension - 1)
        if block_size < 3:
            return np.zeros(gray.shape, dtype=np.uint8)

        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        candidates = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            5,
        )
        candidates = cv2.morphologyEx(
            candidates,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidates,
            connectivity=8,
        )
        min_area = max(3, int(min_dimension * 0.04))
        max_area = gray.size * 0.08
        valid_components = []
        for component_id in range(1, component_count):
            _, _, component_width, component_height, area = stats[component_id]
            if area < min_area or area > max_area:
                continue
            aspect_ratio = max(
                component_width / component_height,
                component_height / component_width,
            )
            density = area / (component_width * component_height)
            if aspect_ratio < 1.5 and density > 0.2:
                continue
            valid_components.append((area, component_id))

        if not valid_components:
            return np.zeros(gray.shape, dtype=np.uint8)

        _, dominant_component = max(valid_components)
        return (labels == dominant_component).astype(np.uint8) * 255

    def validate_tortuosity(self, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Measure crack path length divided by its endpoint distance.

        A concrete crack normally has a connected, slightly meandering path.
        The returned ``tortuosity`` is therefore expected in
        ``tortuosity_range``; isolated blobs and nearly straight marks fail.
        """
        mask = self._as_binary_mask(roi_mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return {
                'tortuosity': 0.0,
                'path_length': 0.0,
                'euclidean_distance': 0.0,
                'passed': False,
            }

        contour = max(contours, key=cv2.contourArea)
        skeleton = self._skeletonize(mask)
        points = np.column_stack(np.where(skeleton > 0))
        if len(points) < 2:
            return {
                'tortuosity': 0.0,
                'path_length': 0.0,
                'euclidean_distance': 0.0,
                'passed': False,
            }

        # Ordering by principal-axis projection gives a stable approximation
        # of the path for the thin crack masks produced by segmentation.
        centered = points - points.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        order = np.argsort(centered @ vh[0])
        ordered = points[order].astype(np.float32)
        path_length = float(np.linalg.norm(np.diff(ordered, axis=0), axis=1).sum())
        euclidean_distance = float(np.linalg.norm(ordered[-1] - ordered[0]))
        tortuosity = path_length / euclidean_distance if euclidean_distance > 1e-6 else 0.0
        lower, upper = self.tortuosity_range
        passed = lower <= tortuosity <= upper

        return {
            'tortuosity': tortuosity,
            'path_length': path_length,
            'euclidean_distance': euclidean_distance,
            'contour_area': float(cv2.contourArea(contour)),
            'passed': passed,
        }

    def validate_texture(
        self,
        roi_gray: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Estimate concrete roughness from peripheral Laplacian variance.

        The center of a crack can be dark and smooth, so the Laplacian is
        measured on a one-pixel morphological ring around the candidate.
        Higher variance indicates aggregate-scale texture rather than a smooth
        plastic, metal, or gel surface.
        """
        gray = np.asarray(roi_gray)
        if gray.ndim != 2 or gray.size == 0:
            raise ValueError('roi_gray must be a non-empty two-dimensional array')
        gray = cv2.normalize(gray.astype(np.uint8), None, 0, 255, cv2.NORM_MINMAX)
        if roi_mask is None:
            edges = cv2.Canny(gray, 50, 150)
            ring = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
        else:
            mask = self._as_binary_mask(roi_mask)
            if mask.shape != gray.shape:
                raise ValueError('roi_gray and roi_mask must have identical dimensions')
            expanded = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
            ring = cv2.subtract(expanded, mask)
        values = cv2.Laplacian(gray, cv2.CV_64F)[ring > 0]
        variance = float(np.var(values)) if values.size else 0.0
        return {
            'laplacian_variance': variance,
            'sample_count': int(values.size),
            'passed': variance >= self.min_texture_variance,
        }

    def validate_intensity_profile(
        self,
        roi_gray: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Score a dark V/U-shaped cross-section characteristic of a crack.

        The profile is sampled through the darkest local region. A valid
        profile has a center darker than both sides and a positive recovery
        toward the outer samples, which approximates shadowing inside a crack.
        """
        gray = np.asarray(roi_gray)
        if gray.ndim != 2 or gray.size == 0:
            raise ValueError('roi_gray must be a non-empty two-dimensional array')
        gray = gray.astype(np.float32)
        blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)

        if roi_mask is None:
            row, col = np.unravel_index(np.argmin(blurred), blurred.shape)
            half_width = max(2, min(gray.shape) // 8)
            x0 = max(0, col - half_width)
            x1 = min(gray.shape[1], col + half_width + 1)
            profile = blurred[row, x0:x1]
        else:
            mask = self._as_binary_mask(roi_mask)
            if mask.shape != gray.shape:
                raise ValueError('roi_gray and roi_mask must have identical dimensions')
            points_yx = np.column_stack(np.where(mask > 0))
            if not len(points_yx):
                return {
                    'profile_score': 0.0,
                    'center_intensity': 0.0,
                    'side_intensity': 0.0,
                    'contrast': 0.0,
                    'passed': False,
                }

            point_values = blurred[mask > 0]
            center_y, center_x = points_yx[int(np.argmin(point_values))]
            points_xy = points_yx[:, ::-1].astype(np.float32)
            centered_points = points_xy - points_xy.mean(axis=0)
            if len(points_xy) > 1 and np.any(centered_points):
                _, _, vectors = np.linalg.svd(centered_points, full_matrices=False)
                direction = vectors[0]
            else:
                direction = np.array([1.0, 0.0])
            normal = np.array([-direction[1], direction[0]])
            half_width = max(2, min(gray.shape) // 8)
            offsets = np.arange(-half_width, half_width + 1)
            sample_x = np.rint(center_x + normal[0] * offsets).astype(int)
            sample_y = np.rint(center_y + normal[1] * offsets).astype(int)
            in_bounds = (
                (sample_x >= 0)
                & (sample_x < gray.shape[1])
                & (sample_y >= 0)
                & (sample_y < gray.shape[0])
            )
            profile = blurred[sample_y[in_bounds], sample_x[in_bounds]]
            if len(profile) < 3:
                return {
                    'profile_score': 0.0,
                    'center_intensity': float(blurred[center_y, center_x]),
                    'side_intensity': 0.0,
                    'contrast': 0.0,
                    'passed': False,
                }

        center = float(profile[len(profile) // 2])
        side_width = max(1, len(profile) // 4)
        side_mean = float(np.mean(np.r_[profile[:side_width], profile[-side_width:]]))
        contrast = max(0.0, side_mean - center)
        scale = max(float(np.std(profile)), 1.0)
        score = float(np.clip(contrast / (3.0 * scale), 0.0, 1.0))
        return {
            'profile_score': score,
            'center_intensity': center,
            'side_intensity': side_mean,
            'contrast': contrast,
            'passed': score >= self.min_profile_score,
        }

    @staticmethod
    def _glcm_texture_features(gray: np.ndarray, sample_mask: np.ndarray) -> Dict[str, Any]:
        levels = 16
        quantized = (gray.astype(np.uint16) * levels // 256).astype(np.uint8)
        height, width = quantized.shape
        contrasts = []
        homogeneities = []
        entropies = []
        offsets = ((0, 1), (1, 1), (1, 0), (1, -1))

        for dy, dx in offsets:
            y_source = slice(max(0, -dy), min(height, height - dy))
            y_target = slice(max(0, dy), min(height, height + dy))
            x_source = slice(max(0, -dx), min(width, width - dx))
            x_target = slice(max(0, dx), min(width, width + dx))
            pair_mask = sample_mask[y_source, x_source] & sample_mask[y_target, x_target]
            if not np.any(pair_mask):
                continue

            first = quantized[y_source, x_source][pair_mask]
            second = quantized[y_target, x_target][pair_mask]
            counts = np.bincount(first * levels + second, minlength=levels**2)
            glcm = counts.reshape(levels, levels).astype(np.float64)
            glcm += glcm.T
            glcm /= glcm.sum()

            differences = np.abs(
                np.arange(levels)[:, np.newaxis] - np.arange(levels)[np.newaxis, :]
            )
            contrasts.append(float(np.sum(glcm * differences**2)))
            homogeneities.append(float(np.sum(glcm / (1.0 + differences))))
            probabilities = glcm[glcm > 0]
            entropies.append(float(-np.sum(probabilities * np.log2(probabilities))))

        return {
            'contrast': float(np.mean(contrasts)) if contrasts else 0.0,
            'homogeneity': float(np.mean(homogeneities)) if homogeneities else 0.0,
            'entropy': float(np.mean(entropies)) if entropies else 0.0,
            'directional_contrast': contrasts,
        }

    @staticmethod
    def _gabor_texture_features(gray: np.ndarray, sample_mask: np.ndarray) -> Dict[str, Any]:
        normalized = gray.astype(np.float32) / 255.0
        energies = []
        for angle in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            kernel = cv2.getGaborKernel(
                (15, 15),
                sigma=3.0,
                theta=angle,
                lambd=8.0,
                gamma=0.5,
                psi=0,
                ktype=cv2.CV_32F,
            )
            kernel -= kernel.mean()
            kernel /= max(float(np.sum(np.abs(kernel))), 1e-8)
            response = cv2.filter2D(normalized, cv2.CV_32F, kernel)
            values = np.abs(response[sample_mask])
            energies.append(float(np.mean(values)) if values.size else 0.0)

        total_energy = float(sum(energies))
        if total_energy > 1e-8:
            orientation_probabilities = np.asarray(energies) / total_energy
            anisotropy = float(
                np.clip((orientation_probabilities.max() - 0.25) / 0.75, 0.0, 1.0)
            )
        else:
            anisotropy = 0.0

        return {
            'orientation_energy': energies,
            'total_energy': total_energy,
            'directional_anisotropy': anisotropy,
        }

    def analyze_substrate_texture(
        self,
        roi_gray: np.ndarray,
        roi_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """Compare crack-adjacent substrate texture with concrete-like cues.

        This deterministic descriptor uses GLCM statistics and Gabor directionality.
        It is a heuristic: similar granular materials can have indistinguishable
        texture, so only strongly textured, weakly directional samples are accepted.
        """
        gray = np.asarray(roi_gray)
        if gray.ndim != 2 or gray.size == 0:
            raise ValueError('roi_gray must be a non-empty two-dimensional array')
        gray = gray.astype(np.uint8)
        mask = self._as_binary_mask(roi_mask)
        if mask.shape != gray.shape:
            raise ValueError('roi_gray and roi_mask must have identical dimensions')
        if cv2.countNonZero(mask) == 0:
            return {
                'verdict': 'uncertain',
                'confidence': 0.0,
                'sample_count': 0,
                'glcm': {'contrast': 0.0, 'homogeneity': 0.0, 'entropy': 0.0,
                         'directional_contrast': []},
                'gabor': {'orientation_energy': [], 'total_energy': 0.0,
                          'directional_anisotropy': 0.0},
            }

        x, y, width, height = cv2.boundingRect(mask)
        margin = max(12, min(64, int(max(width, height) * 0.1)))
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1 = min(gray.shape[1], x + width + margin)
        y1 = min(gray.shape[0], y + height + margin)
        context_gray = gray[y0:y1, x0:x1]
        context_mask = mask[y0:y1, x0:x1]

        scale = min(1.0, 256.0 / max(context_gray.shape))
        if scale < 1.0:
            size = (
                max(2, int(round(context_gray.shape[1] * scale))),
                max(2, int(round(context_gray.shape[0] * scale))),
            )
            context_gray = cv2.resize(context_gray, size, interpolation=cv2.INTER_AREA)
            context_mask = cv2.resize(context_mask, size, interpolation=cv2.INTER_AREA)
            context_mask = (context_mask > 0).astype(np.uint8) * 255

        min_dimension = min(context_gray.shape)
        outer_radius = max(3, min(16, min_dimension // 5))
        inner_radius = max(1, outer_radius // 3)
        outer_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * outer_radius + 1, 2 * outer_radius + 1)
        )
        inner_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * inner_radius + 1, 2 * inner_radius + 1)
        )
        outer_ring = cv2.dilate(context_mask, outer_kernel)
        inner_ring = cv2.dilate(context_mask, inner_kernel)
        substrate_mask = cv2.subtract(outer_ring, inner_ring) > 0
        sample_count = int(np.count_nonzero(substrate_mask))

        glcm = self._glcm_texture_features(context_gray, substrate_mask)
        gabor = self._gabor_texture_features(context_gray, substrate_mask)
        if sample_count < 64 or gabor['total_energy'] < self.min_gabor_energy:
            verdict = 'uncertain'
        elif gabor['directional_anisotropy'] > self.max_directional_anisotropy:
            verdict = 'non_concrete_like'
        elif glcm['entropy'] < self.min_substrate_entropy:
            verdict = 'uncertain'
        else:
            verdict = 'concrete_like'

        entropy_score = min(glcm['entropy'] / max(self.min_substrate_entropy, 1e-8), 1.0)
        energy_score = min(gabor['total_energy'] / max(self.min_gabor_energy, 1e-8), 1.0)
        confidence = float(
            np.clip(
                entropy_score
                * energy_score
                * (1.0 - gabor['directional_anisotropy']),
                0.0,
                1.0,
            )
        )
        return {
            'verdict': verdict,
            'confidence': confidence,
            'sample_count': sample_count,
            'glcm': glcm,
            'gabor': gabor,
        }

    def analyze_geometry(self, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Compute quantitative geometry metrics from a binary crack mask.

        Returns pixel count, bounding box, aspect ratio, average width,
        perimeter, and compactness. All values are in pixel units.
        """
        mask = self._as_binary_mask(roi_mask)

        if cv2.countNonZero(mask) == 0:
            return {
                'pixel_count': 0,
                'bounding_box': (0, 0, 0, 0),
                'aspect_ratio': 0.0,
                'average_width': 0.0,
                'perimeter': 0.0,
                'compactness': 0.0,
            }

        area = float(cv2.countNonZero(mask))
        contour, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contour, key=cv2.contourArea)

        x, y, bw, bh = cv2.boundingRect(contour)
        aspect_ratio = bw / bh if bh > 0 else 0.0

        perimeter = cv2.arcLength(contour, closed=True)
        compactness = (4.0 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0

        # Average width via distance transform
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        # Sample distances at mask pixel locations for accurate average width
        pixel_locs = np.column_stack(np.where(mask > 0))
        if pixel_locs.shape[0] > 0:
            sample_distances = dist[pixel_locs[:, 0], pixel_locs[:, 1]]
            avg_width = float(np.mean(sample_distances) * 2.0)
        else:
            avg_width = 0.0

        return {
            'pixel_count': int(area),
            'bounding_box': (x, y, bw, bh),
            'aspect_ratio': float(aspect_ratio),
            'average_width': round(avg_width, 2),
            'perimeter': round(perimeter, 2),
            'compactness': round(compactness, 4),
        }

    def evaluate(self, roi_crop: np.ndarray, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Combine geometry, substrate texture, and cross-section evidence.

        The score is the mean of the three binary physical checks. The result
        contains both ``verified`` and ``mechanics_confidence`` keys so callers
        can use a clear verdict while retaining an explainable score.
        """
        crop = np.asarray(roi_crop)
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        elif crop.ndim == 2:
            gray = crop
        else:
            raise ValueError('roi_crop must be a grayscale or BGR image')
        mask = self._as_binary_mask(roi_mask)
        if mask.shape != gray.shape:
            raise ValueError('roi_crop and roi_mask must have identical dimensions')

        tortuosity = self.validate_tortuosity(mask)
        texture = self.validate_texture(gray, mask)
        profile = self.validate_intensity_profile(gray, mask)
        substrate = self.analyze_substrate_texture(gray, mask)
        checks = [tortuosity['passed'], texture['passed'], profile['passed']]
        confidence = float(np.mean(checks))
        crack_plausible = cv2.countNonZero(mask) > 0 and confidence >= self.acceptance_threshold
        verified = crack_plausible and substrate['verdict'] == 'concrete_like'
        return {
            'verified': verified,
            'is_valid': verified,
            'crack_plausible': crack_plausible,
            'material_verdict': substrate['verdict'],
            'material_confidence': substrate['confidence'],
            'mechanics_confidence': confidence,
            'confidence': confidence,
            'metrics': {
                'tortuosity': tortuosity,
                'texture': texture,
                'intensity_profile': profile,
                'substrate_texture': substrate,
            },
        }
