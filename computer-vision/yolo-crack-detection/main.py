import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from src.data_preparation.dataset_converter import DatasetConverter
from src.models.yolo_crack_detector import YOLOCrackDetector
from src.utils.config import Config
from src.utils.logging_setup import get_logger, shutdown_logging
from src.utils.visualizer import plot_class_distribution, plot_ultralytics_training_curves
from train import generate_metrics_report

logger = get_logger(__name__)


def _build_run_config(args):
    config = Config(config_path=args.config)

    if args.device:
        config.DEVICE = args.device
    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.imgsz is not None:
        config.IMGSZ = args.imgsz
    if args.dataset_root:
        config.DATASET_ROOT = Path(args.dataset_root)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.run_name:
        run_name = f'{args.run_name}_{timestamp}'
    else:
        run_name = f'run_{timestamp}'
    config.OUTPUTS_PATH = config.OUTPUTS_PATH / run_name
    config.create_directories()

    return config, run_name, timestamp


def _resolve_training_dir(detector, results):
    candidates = []
    if results is not None:
        candidates.append(getattr(results, 'save_dir', None))
    trainer = getattr(getattr(detector, 'model', None), 'trainer', None)
    if trainer is not None:
        candidates.append(getattr(trainer, 'save_dir', None))

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return None


def _organize_training_outputs(run_dir, training_dir):
    run_dir = Path(run_dir)
    training_dir = Path(training_dir)
    plots_dir = run_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    for pattern in (
        'results.png',
        'train_batch*.jpg',
        'val_batch*_labels.jpg',
        'val_batch*_pred.jpg',
    ):
        for path in training_dir.glob(pattern):
            path.unlink()

    for source_name, target_name in (
        ('confusion_matrix.png', 'training_confusion_matrix.png'),
        ('confusion_matrix_normalized.png', 'training_confusion_matrix_normalized.png'),
    ):
        source = training_dir / source_name
        if source.exists():
            target = plots_dir / target_name
            if target.exists():
                raise FileExistsError(f'Training plot destination already exists: {target}')
            source.replace(target)


def _write_run_manifest(config, run_name, args, training_dir=None):
    manifest = {
        'run_name': run_name,
        'training_date': datetime.now().isoformat(),
        'epochs': config.EPOCHS,
        'batch_size': config.BATCH_SIZE,
        'imgsz': config.IMGSZ,
        'device': config.DEVICE,
        'dataset_root': str(config.DATASET_ROOT),
        'outputs_path': str(config.OUTPUTS_PATH),
        'confidence_threshold': config.CONF_THRESHOLD,
        'mechanics': {
            'min_substrate_entropy': config.MIN_SUBSTRATE_ENTROPY,
            'min_gabor_energy': config.MIN_GABOR_ENERGY,
            'max_directional_anisotropy': config.MAX_DIRECTIONAL_ANISOTROPY,
        },
        'config_path': str(config.config_path),
        'training_dir': str(training_dir) if training_dir else None,
        'args': {
            'config': args.config,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'imgsz': args.imgsz,
            'device': args.device,
            'dataset_root': args.dataset_root,
            'run_name': args.run_name,
        },
    }
    manifest_path = config.OUTPUTS_PATH / 'run_manifest.json'
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description='Run the full YOLO crack detection pipeline')
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to YAML configuration file (default: configs/train_config.yaml)',
    )
    parser.add_argument('--epochs', type=int, default=None, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=None, help='Training image size')
    parser.add_argument(
        '--device', type=str, default=None, help='Training device, e.g. cpu or cuda:0'
    )
    parser.add_argument(
        '--dataset-root', type=str, default=None, help='Override dataset root path'
    )
    parser.add_argument(
        '--run-name', type=str, default=None, help='Optional custom run folder name'
    )
    parser.add_argument(
        '--skip-prepare-data', action='store_true', help='Skip dataset preparation'
    )
    parser.add_argument('--skip-train', action='store_true', help='Skip model training')
    parser.add_argument(
        '--smoke-test',
        action='store_true',
        help='Create a small synthetic dataset and run a quick local training test',
    )
    args = parser.parse_args()

    config, run_name, _timestamp = _build_run_config(args)
    logger.info(f'Run folder: {config.OUTPUTS_PATH}')

    if args.smoke_test:
        from scripts.create_smoke_dataset import create_dataset

        logger.info('Smoke test enabled. Creating a synthetic dataset.')
        create_dataset(
            config.DATASET_ROOT,
            train_count=8,
            val_count=4,
            size=config.IMGSZ,
            seed=config.RANDOM_SEED,
        )
        args.skip_prepare_data = True

    _write_run_manifest(config, run_name, args)

    if not args.skip_prepare_data:
        logger.info('=' * 60)
        logger.info('Step 1: Preparing dataset...')
        logger.info('=' * 60)

        converter = DatasetConverter(config)
        converter.build_yolo_dataset()
    converter = DatasetConverter(config, auto_download=False)
    dataset_info = converter.get_dataset_info()
    plot_class_distribution(
        dataset_info,
        save_path=config.OUTPUTS_PATH / 'plots' / 'class_distribution.png',
        title='Dataset Split and Material Holdout Distribution',
    )

    if args.skip_train:
        logger.info('Training skipped by flag. Only dataset preparation was executed.')
        return

    logger.info('\n' + '=' * 60)
    logger.info('Step 2: Training YOLO model...')
    logger.info('=' * 60)

    detector = YOLOCrackDetector(config=config)
    results = detector.train(
        dataset_root=config.DATASET_ROOT, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE
    )

    logger.info('\n' + '=' * 60)
    logger.info('Training completed!')
    logger.info('=' * 60)

    generate_metrics_report(config, results, detector=detector)

    training_dir = _resolve_training_dir(detector, results)
    if training_dir:
        results_csv = training_dir / 'results.csv'
        if results_csv.exists():
            plot_ultralytics_training_curves(
                results_csv,
                save_path=config.OUTPUTS_PATH / 'plots' / 'training_curves.png',
            )
        _organize_training_outputs(config.OUTPUTS_PATH, training_dir)
        best_pt = training_dir / 'weights' / 'best.pt'
        if best_pt.exists():
            shutil.copy2(best_pt, config.OUTPUTS_PATH / 'best_model.pt')
            best_pt.unlink()
            logger.info(f'Best model copied to: {config.OUTPUTS_PATH / "best_model.pt"}')

    if not (config.OUTPUTS_PATH / 'best_model.pt').exists():
        try:
            detector.save_model(config.OUTPUTS_PATH / 'best_model.pt')
            logger.info(f'Model saved to: {config.OUTPUTS_PATH / "best_model.pt"}')
        except Exception as e:
            logger.warning(f'Could not save model directly: {e}')

    _write_run_manifest(config, run_name, args, training_dir=training_dir)

    logger.info(f'All outputs saved to: {config.OUTPUTS_PATH}')
    logger.info('Generated files:')
    logger.info('  - best_model.pt')
    logger.info('  - metrics.json')
    logger.info('  - reports/training_report.md')
    logger.info('  - plots/class_distribution.png')
    logger.info('  - plots/training_curves.png')
    logger.info('  - run_manifest.json')


if __name__ == '__main__':
    try:
        main()
    finally:
        shutdown_logging()
