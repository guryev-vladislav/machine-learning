import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

from src.data_preparation.dataset_converter import DatasetConverter
from src.models.yolo_crack_detector import YOLOCrackDetector
from src.utils.config import Config
from src.utils.visualizer import plot_class_distribution, plot_comprehensive_report


def generate_metrics_report(config, results, detector=None):
    import cv2

    from src.utils.metrics import classification_metrics

    timestamp = datetime.now()
    metrics = {
        'training_date': timestamp.isoformat(),
        'model': config.MODEL_NAME,
        'task': config.TASK,
        'epochs': config.EPOCHS,
        'batch_size': config.BATCH_SIZE,
        'imgsz': config.IMGSZ,
        'device': config.DEVICE,
        'confidence_threshold': config.CONF_THRESHOLD,
        'dataset_root': str(config.DATASET_ROOT),
    }

    detector = detector or YOLOCrackDetector(config=config)
    y_true = []
    y_scores = []
    y_pred = []
    val_root = config.DATASET_ROOT / 'val'
    if val_root.exists():
        for class_name in config.CLASS_NAMES:
            class_dir = val_root / class_name
            if not class_dir.exists():
                continue
            for image_path in class_dir.iterdir():
                if not image_path.is_file():
                    continue
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.warning(f'Skipping unreadable validation image: {image_path}')
                    continue
                prediction = detector.classify_frame(image)
                if prediction is None:
                    continue
                y_true.append(int(class_name == 'crack'))
                y_pred.append(
                    int(
                        prediction.get(
                            'predicted_label', 1 if prediction.get('is_crack') else 0
                        )
                    )
                )
                y_scores.append(
                    float(
                        prediction.get(
                            'crack_probability', prediction.get('confidence', 0.0)
                        )
                    )
                )

    if y_true:
        metrics['classification'] = classification_metrics(
            y_true, y_scores=y_scores, y_pred=y_pred, threshold=config.CONF_THRESHOLD
        )
        with open(config.OUTPUTS_PATH / 'classification_metrics.json', 'w', encoding='utf-8') as f:
            json.dump(metrics['classification'], f, indent=2)
        plot_comprehensive_report(
            metrics['classification'],
            save_path=config.OUTPUTS_PATH / 'plots' / 'validation_metrics.png',
            run_metadata={
                'run_name': config.OUTPUTS_PATH.name,
                'epochs': config.EPOCHS,
                'batch_size': config.BATCH_SIZE,
                'imgsz': config.IMGSZ,
                'device': config.DEVICE,
                'dataset_root': str(config.DATASET_ROOT),
            },
        )
    else:
        logger.warning(f'No validation predictions were produced from {val_root}')

    metrics_file = config.OUTPUTS_PATH / 'metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    logger.info(f'Metrics saved to {metrics_file}')

    report_file = config.OUTPUTS_PATH / 'reports' / 'training_report.md'
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report = [
        '# YOLO Crack Detection — Training Report',
        '',
        f'- Run: `{config.OUTPUTS_PATH.name}`',
        f'- Date: {timestamp.strftime("%Y-%m-%d %H:%M:%S")}',
        f'- Model: `{config.MODEL_NAME}` ({config.TASK})',
        f'- Dataset: `{config.DATASET_ROOT}`',
        '',
        '## Training configuration',
        '',
        '| Setting | Value |',
        '|---|---:|',
        f'| Epochs | {config.EPOCHS} |',
        f'| Batch size | {config.BATCH_SIZE} |',
        f'| Image size | {config.IMGSZ} |',
        f'| Learning rate | {config.LR} |',
        f'| Device | {config.DEVICE} |',
        '',
        '## Validation metrics',
        '',
    ]
    validation_metrics = metrics.get('classification')
    if validation_metrics:
        report.extend(
            [
                '| Metric | Value |',
                '|---|---:|',
                f'| Accuracy | {validation_metrics["accuracy"]:.2%} |',
                f'| Precision | {validation_metrics["precision"]:.2%} |',
                f'| Recall | {validation_metrics["recall"]:.2%} |',
                f'| F1 | {validation_metrics["f1"]:.3f} |',
                f'| ROC AUC | {validation_metrics["roc_auc"]:.3f} |',
                '',
                'Validation is used during model development; use the separate test set for final claims.',
                '',
                '![Validation metrics](../plots/validation_metrics.png)',
            ]
        )
    else:
        report.append('No validation metrics were available for this run.')
    report_file.write_text('\n'.join(report) + '\n', encoding='utf-8')
    logger.info(f'Training report saved to {report_file}')
    return metrics


def evaluate_weights_over_epochs(config: Config, detector: YOLOCrackDetector, training_dir: Path):
    try:
        import re

        import cv2

        from src.utils.metrics import classification_metrics
        from src.utils.visualizer import load_ultralytics_history, plot_training_history
    except Exception as e:
        logger.warning(f'Could not import evaluation dependencies: {e}')
        return

    weights_dir = Path(training_dir) / 'weights'
    if not weights_dir.exists():
        logger.info(f'No weights directory found at {weights_dir}')
        return
    candidates = [p for p in weights_dir.glob('*.pt') if p.name not in ('best.pt', 'last.pt')]
    if not candidates:
        candidates = [
            p
            for p in weights_dir.iterdir()
            if p.suffix == '.pt' and p.name not in ('best.pt', 'last.pt')
        ]
    if not candidates:
        logger.info(
            'No per-epoch weight files found (only best.pt/last.pt). Skipping per-epoch eval.'
        )
        return

    def epoch_key(p: Path):
        m = re.search(r'(\d+)', p.name)
        if m:
            return int(m.group(1))
        return int(p.stat().st_mtime)

    candidates = sorted(candidates, key=epoch_key)

    val_root = config.DATASET_ROOT / 'val'
    if not val_root.exists():
        logger.info(f'Val dataset not found at {val_root}. Skipping per-epoch eval.')
        return

    per_epoch_val_acc = []
    epochs = []

    for w in candidates:
        try:
            logger.info(f'Evaluating weights: {w}')
            det = YOLOCrackDetector(config=config, model_path=str(w))
            y_true = []
            y_scores = []
            y_pred = []
            for idx, cls in enumerate(config.CLASS_NAMES):
                cls_dir = val_root / cls
                if not cls_dir.exists():
                    continue
                for img_path in cls_dir.glob('*'):
                    try:
                        img = cv2.imread(str(img_path))
                        if img is None:
                            continue
                        res = det.classify_frame(img)
                        if res is None:
                            continue
                        y_true.append(1 if cls == 'crack' else 0)
                        y_pred.append(
                            int(res.get('predicted_label', 1 if res.get('is_crack') else 0))
                        )
                        y_scores.append(
                            float(res.get('crack_probability', res.get('confidence', 0.0)))
                        )
                    except Exception as e:
                        logger.debug(f'Skipping {img_path} during epoch eval: {e}')

            if y_true:
                cls_metrics = classification_metrics(
                    y_true, y_scores=y_scores, y_pred=y_pred, threshold=config.CONF_THRESHOLD
                )
                per_epoch_val_acc.append(cls_metrics.get('accuracy', 0.0))
                m = re.search(r'(\d+)', w.name)
                if m:
                    epochs.append(int(m.group(1)))
                else:
                    epochs.append(len(epochs) + 1)
            else:
                per_epoch_val_acc.append(0.0)
                epochs.append(len(epochs) + 1)
        except Exception as e:
            logger.warning(f'Failed to evaluate {w}: {e}')

    out = config.OUTPUTS_PATH / 'per_epoch_val_metrics.json'
    try:
        with open(out, 'w') as f:
            json.dump({'epochs': epochs, 'val_accuracy': per_epoch_val_acc}, f, indent=2)
        logger.info(f'Saved per-epoch val metrics to {out}')
    except Exception as e:
        logger.warning(f'Could not save per-epoch metrics JSON: {e}')

    results_csv = Path(training_dir) / 'results.csv'
    history = None
    if results_csv.exists():
        history = load_ultralytics_history(results_csv)

    plot_hist = {
        'train_loss': history.get('train_loss') if history else [],
        'val_loss': history.get('val_loss') if history else [],
        'train_acc': history.get('train_metric')
        if history
        else history.get('top1')
        if history
        else [],
        'val_acc': per_epoch_val_acc,
    }

    try:
        plot_training_history(
            plot_hist,
            save_path=config.OUTPUTS_PATH / 'plots' / 'yolo_curves.png',
            title='YOLO: Loss & Metric (Train vs Val)',
        )
        logger.info(
            f'Saved combined training curves to {config.OUTPUTS_PATH / "plots" / "yolo_curves.png"}'
        )
    except Exception as e:
        logger.warning(f'Could not plot combined training curves: {e}')


def main():
    parser = argparse.ArgumentParser(description='Train YOLO crack detection model')
    parser.add_argument('--prepare-data', action='store_true', help='Prepare dataset')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--run-name', type=str, default=None, help='Optional run folder name')
    parser.add_argument('--all', action='store_true', help='Prepare data and train')

    args = parser.parse_args()

    config = Config()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_name = f'{args.run_name or "run"}_{timestamp}'
    config.OUTPUTS_PATH = config.OUTPUTS_PATH / run_name
    config.EPOCHS = args.epochs or config.EPOCHS
    config.BATCH_SIZE = args.batch_size or config.BATCH_SIZE
    config.create_directories()
    manifest_path = config.OUTPUTS_PATH / 'run_manifest.json'
    run_manifest = {
        'run_name': run_name,
        'training_date': datetime.now().isoformat(),
        'config_path': str(config.config_path),
        'dataset_root': str(config.DATASET_ROOT),
        'outputs_path': str(config.OUTPUTS_PATH),
        'confidence_threshold': config.CONF_THRESHOLD,
        'mechanics': {
            'min_substrate_entropy': config.MIN_SUBSTRATE_ENTROPY,
            'min_gabor_energy': config.MIN_GABOR_ENERGY,
            'max_directional_anisotropy': config.MAX_DIRECTIONAL_ANISOTROPY,
        },
        'epochs': config.EPOCHS,
        'batch_size': config.BATCH_SIZE,
        'imgsz': config.IMGSZ,
        'device': config.DEVICE,
    }
    with manifest_path.open('w', encoding='utf-8') as file:
        json.dump(run_manifest, file, indent=2, ensure_ascii=False)

    if args.prepare_data or args.all:
        logger.info('=' * 60)
        logger.info('Step 1: Preparing dataset...')
        logger.info('=' * 60)

        converter = DatasetConverter(config)
        converter.build_yolo_dataset()
        dataset_info = converter.get_dataset_info()

        try:
            if dataset_info:
                plot_class_distribution(
                    dataset_info,
                    save_path=config.OUTPUTS_PATH / 'plots' / 'class_distribution.png',
                    title='Dataset Split and Material Holdout Distribution',
                )
                logger.info('Class distribution plot saved')
        except Exception as e:
            logger.warning(f'Could not save class distribution plot: {e}')
    elif args.train:
        dataset_info = DatasetConverter(config, auto_download=False).get_dataset_info()
        plot_class_distribution(
            dataset_info,
            save_path=config.OUTPUTS_PATH / 'plots' / 'class_distribution.png',
            title='Dataset Split and Material Holdout Distribution',
        )

    if args.train or args.all:
        logger.info('\n' + '=' * 60)
        logger.info('Step 2: Training YOLO model...')
        logger.info('=' * 60)

        detector = YOLOCrackDetector(config=config)

        epochs = args.epochs or config.EPOCHS
        batch_size = args.batch_size or config.BATCH_SIZE

        results = detector.train(epochs=epochs, batch_size=batch_size)

        logger.info('\n' + '=' * 60)
        logger.info('Training completed!')
        logger.info('=' * 60)

        metrics = generate_metrics_report(config, results, detector=detector)

        training_dir = Path(
            getattr(results, 'save_dir', config.OUTPUTS_PATH / 'training')
        )
        best_path = training_dir / 'weights' / 'best.pt'
        model_path = config.OUTPUTS_PATH / 'best_model.pt'
        if best_path.exists():
            shutil.copy2(best_path, model_path)
            best_path.unlink()
        else:
            detector.save_model(model_path)

        run_manifest.update(
            {
                'training_dir': str(training_dir),
                'metrics': metrics,
            }
        )
        with manifest_path.open('w', encoding='utf-8') as file:
            json.dump(run_manifest, file, indent=2, ensure_ascii=False)

        results_csv = training_dir / 'results.csv'
        if results_csv.exists():
            from src.utils.visualizer import plot_ultralytics_training_curves

            plot_ultralytics_training_curves(
                results_csv,
                save_path=config.OUTPUTS_PATH / 'plots' / 'training_curves.png',
            )
        raw_training_plot = training_dir / 'results.png'
        if raw_training_plot.exists():
            raw_training_plot.unlink()
        for batch_plot in training_dir.glob('train_batch*.jpg'):
            batch_plot.unlink()

        logger.info(f'Model saved to: {model_path}')
        logger.info(f'All outputs saved to: {config.OUTPUTS_PATH}')


if __name__ == '__main__':
    from src.utils.logging_setup import shutdown_logging

    try:
        main()
    finally:
        shutdown_logging()
