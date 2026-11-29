import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.logging_setup import get_logger, shutdown_logging

logger = get_logger(__name__)

try:
    from src.utils.config import Config
    from src.utils.crack_mechanics_validator import ConcreteCrackMechanicsValidator
except ImportError as e:
    logger.error(f'Critical import error: {e}')
    sys.exit(1)


class VideoProcessor:
    def __init__(self, model_path=None, config=None):
        self.config = config or Config()
        self.model_path = model_path
        self.detector = None
        self.mechanics_validator = ConcreteCrackMechanicsValidator(
            min_substrate_entropy=self.config.MIN_SUBSTRATE_ENTROPY,
            min_gabor_energy=self.config.MIN_GABOR_ENERGY,
            max_directional_anisotropy=self.config.MAX_DIRECTIONAL_ANISOTROPY,
        )

    def _init_detector(self):
        if self.detector is None:
            try:
                from src.models.yolo_crack_detector import YOLOCrackDetector

                self.detector = YOLOCrackDetector(config=self.config, model_path=self.model_path)
            except ImportError as e:
                logger.error(f'Failed to load YOLO detector: {e}')
                raise

    def process_video(self, video_path, output_path=None, draw_results=True):
        self._init_detector()

        video_path = Path(video_path)

        if not video_path.exists():
            logger.error(f'Video not found: {video_path}')
            return None

        generated_run_dir = None
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            generated_run_dir = self.config.OUTPUTS_PATH / f'inference_{timestamp}'
            output_path = generated_run_dir / f'{video_path.stem}_detected.mp4'

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if generated_run_dir is not None:
            manifest = {
                'run_name': generated_run_dir.name,
                'created_at': datetime.now().isoformat(),
                'task': 'video_inference',
                'input_video': str(video_path.resolve()),
                'model': str(Path(self.model_path).resolve()) if self.model_path else None,
                'output_video': str(output_path.resolve()),
            }
            (generated_run_dir / 'run_manifest.json').write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )

        logger.info(f'Processing video: {video_path}')
        logger.info(f'Output will be saved to: {output_path}')

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            logger.error(f'Failed to open video: {video_path}')
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f'Video info: {width}x{height}, FPS: {fps}, Total frames: {total_frames}')

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        source_fps = fps if fps > 0 else 1.0
        out_fps = self.config.OUTPUT_VIDEO_FPS or source_fps
        writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (width, height))

        if not writer.isOpened():
            logger.error('Failed to create video writer')
            cap.release()
            return None

        frame_count = 0
        crack_frames = []
        no_crack_frames = []
        material_verdicts = {
            'concrete_like': 0,
            'non_concrete_like': 0,
            'uncertain': 0,
        }
        yolo_candidates = 0
        verified_cracks = 0
        rejected_candidates = 0
        total_crack_pixels = 0
        crack_pixel_counts = []
        processing_started = time.perf_counter()

        pbar = tqdm(total=total_frames, desc='Processing frames', leave=False)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                frame_count += 1
                result = self.detector.classify_frame(frame)

                if result:
                    is_crack = result['is_crack']
                    confidence = result['confidence']
                    mechanics_result = None

                    if is_crack:
                        yolo_candidates += 1
                        roi_mask = self.mechanics_validator.extract_candidate_mask(frame)
                        mechanics_result = self.mechanics_validator.evaluate(frame, roi_mask)
                        geometry_result = self.mechanics_validator.analyze_geometry(roi_mask)
                        is_verified = mechanics_result['verified']
                        material_verdict = mechanics_result['material_verdict']
                        material_verdicts.setdefault(material_verdict, 0)
                        material_verdicts[material_verdict] += 1
                        if is_verified:
                            verified_cracks += 1
                            total_crack_pixels += geometry_result['pixel_count']
                            crack_pixel_counts.append(geometry_result['pixel_count'])
                        else:
                            rejected_candidates += 1
                    else:
                        is_verified = False
                        geometry_result = {}

                    if is_verified:
                        crack_frames.append(frame_count)
                    else:
                        no_crack_frames.append(frame_count)

                    if draw_results:
                        frame = self._draw_result(
                            frame,
                            is_crack=is_crack,
                            confidence=confidence,
                            mechanics_result=mechanics_result,
                            geometry_result=geometry_result,
                        )

                writer.write(frame)
                pbar.update(1)
        finally:
            pbar.close()
            cap.release()
            writer.release()

        logger.info('Video processing completed!')
        logger.info(f'  Total frames: {frame_count}')
        logger.info(f'  Frames with cracks: {len(crack_frames)}')
        logger.info(f'  Frames without cracks: {len(no_crack_frames)}')
        crack_ratio = len(crack_frames) / frame_count * 100 if frame_count else 0.0
        logger.info(f'  Crack ratio: {crack_ratio:.1f}%')
        elapsed = time.perf_counter() - processing_started
        measured_fps = frame_count / elapsed if elapsed > 0 else 0.0
        logger.info(f'  Measured processing FPS: {measured_fps:.2f}')
        logger.info(f'  YOLO candidates: {yolo_candidates}')
        logger.info(f'  Verified cracks: {verified_cracks}')
        logger.info(f'  Rejected by mechanics: {rejected_candidates}')
        logger.info(f'  Material verdicts: {material_verdicts}')
        if crack_pixel_counts:
            avg_pixels = int(np.mean(crack_pixel_counts))
            min_pixels = min(crack_pixel_counts)
            max_pixels = max(crack_pixel_counts)
            logger.info(f'  Crack pixels - total: {total_crack_pixels}, avg: {avg_pixels}, min: {min_pixels}, max: {max_pixels}')

        self._save_report(
            output_path,
            frame_count,
            crack_frames,
            no_crack_frames,
            fps,
            measured_fps=measured_fps,
            yolo_candidates=yolo_candidates,
            verified_cracks=verified_cracks,
            rejected_candidates=rejected_candidates,
            material_verdicts=material_verdicts,
            total_crack_pixels=total_crack_pixels,
            crack_pixel_counts=crack_pixel_counts,
        )

        return output_path

    def _draw_result(self, frame, is_crack, confidence, mechanics_result=None, geometry_result=None):
        h, w = frame.shape[:2]
        verified = bool(mechanics_result and mechanics_result['verified'])
        material_verdict = mechanics_result.get('material_verdict') if mechanics_result else None
        if verified:
            color = (0, 255, 0)
            label = 'CONCRETE-LIKE CRACK'
        elif material_verdict == 'non_concrete_like':
            color = (0, 255, 255)
            label = 'NON-CONCRETE TEXTURE'
        elif material_verdict == 'concrete_like':
            color = (0, 165, 255)
            label = 'CRACK REJECTED BY GEOMETRY'
        elif is_crack:
            color = (0, 255, 255)
            label = 'MATERIAL UNCERTAIN'
        else:
            color = (128, 128, 128)
            label = 'NO CRACK'
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (min(w, 700), 80), color, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        score = (
            f', mechanics={mechanics_result["mechanics_confidence"]:.2f}'
            if mechanics_result
            else ''
        )
        pixel_info = (
            f', pixels={geometry_result["pixel_count"]}'
            if geometry_result and geometry_result.get('pixel_count', 0) > 0
            else ''
        )
        cv2.putText(
            frame,
            f'{label} (yolo={confidence:.2f}{score}{pixel_info})',
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        return frame

    def _save_report(
        self,
        video_path,
        total_frames,
        crack_frames,
        no_crack_frames,
        fps,
        measured_fps=0.0,
        yolo_candidates=0,
        verified_cracks=0,
        rejected_candidates=0,
        material_verdicts=None,
        total_crack_pixels=0,
        crack_pixel_counts=None,
    ):
        video_path = Path(video_path)
        report_path = video_path.with_name(f'{video_path.stem}_report.txt')
        json_report_path = video_path.with_name(f'{video_path.stem}_report.json')
        safe_fps = fps if fps > 0 else 1.0

        with open(report_path, 'w') as f:
            f.write('Video Processing Report\n')
            f.write(f'{"=" * 50}\n\n')
            f.write(f'Video: {video_path.name}\n')
            f.write(f'Total frames: {total_frames}\n')
            f.write(f'FPS: {fps}\n')
            f.write(f'Duration: {total_frames / safe_fps:.2f} seconds\n\n')

            f.write('Detection Results:\n')
            f.write(f'  Crack frames: {len(crack_frames)}\n')
            f.write(f'  No-crack frames: {len(no_crack_frames)}\n')
            crack_ratio = len(crack_frames) / total_frames * 100 if total_frames else 0.0
            f.write(f'  Crack ratio: {crack_ratio:.1f}%\n\n')

            if crack_frames:
                f.write('Frames with cracks (first 100):\n')
                for frame_num in crack_frames[:100]:
                    f.write(f'  Frame {frame_num} (time: {frame_num / safe_fps:.2f}s)\n')
                if len(crack_frames) > 100:
                    f.write(f'  ... and {len(crack_frames) - 100} more\n')

            f.write('\nCrack Geometry Analysis:\n')
            f.write(f'  Total crack pixels: {total_crack_pixels}\n')
            if crack_pixel_counts:
                avg_pixels = int(np.mean(crack_pixel_counts))
                min_pixels = min(crack_pixel_counts)
                max_pixels = max(crack_pixel_counts)
                f.write(f'  Verified crack frames: {len(crack_pixel_counts)}\n')
                f.write(f'  Pixels - avg: {avg_pixels}, min: {min_pixels}, max: {max_pixels}\n')

        report = {
            'video': video_path.name,
            'total_frames': total_frames,
            'source_fps': fps,
            'measured_processing_fps': measured_fps,
            'duration_seconds': total_frames / safe_fps,
            'yolo_candidates': yolo_candidates,
            'verified_cracks': verified_cracks,
            'rejected_by_mechanics': rejected_candidates,
            'material_verdicts': material_verdicts or {},
            'verified_frame_ratio': (verified_cracks / total_frames if total_frames else 0.0),
            'crack_geometry': {
                'total_pixels': total_crack_pixels,
                'verified_frames_with_pixels': len(crack_pixel_counts) if crack_pixel_counts else 0,
                'avg_pixels_per_frame': int(np.mean(crack_pixel_counts)) if crack_pixel_counts else 0,
                'min_pixels': min(crack_pixel_counts) if crack_pixel_counts else 0,
                'max_pixels': max(crack_pixel_counts) if crack_pixel_counts else 0,
            },
        }
        with json_report_path.open('w', encoding='utf-8') as file:
            json.dump(report, file, indent=2)

        logger.info(f'Report saved to: {report_path}')
        logger.info(f'JSON report saved to: {json_report_path}')


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Process video and detect cracks')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--model', type=str, default=None, help='Path to trained model')
    parser.add_argument('--output', type=str, default=None, help='Output video path')
    parser.add_argument('--no-draw', action='store_true', help='Do not draw results on video')

    args = parser.parse_args()

    config = Config()
    processor = VideoProcessor(model_path=args.model, config=config)

    result_path = processor.process_video(
        args.video, output_path=args.output, draw_results=not args.no_draw
    )

    if result_path:
        logger.info(f'Processing complete. Result: {result_path}')


if __name__ == '__main__':
    try:
        main()
    finally:
        shutdown_logging()
