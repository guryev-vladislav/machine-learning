"""Evaluation pipeline: тестирование нейросети на разных материалах.

Нейросеть (YOLO) — только детектор трещин: crack vs no_crack.
Материал определяет алгоритмический слой (отдельно).

Usage:
    python evaluate.py --model outputs/<run>/best_model.pt --dataset data/material_eval

    Показывает Recall по каждому материалу:
    - Concrete: насколько хорошо находит трещины на бетоне
    - Wood: насколько хорошо находит трещины на дереве
    - No crack: насколько хорошо говорит "нет трещин"
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

# Add project root to PYTHONPATH
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.utils.logging_setup import get_logger, shutdown_logging

logger = get_logger(__name__)

_MECHANICS_CONFIG_KEYS = {
    'min_substrate_entropy': 'MIN_SUBSTRATE_ENTROPY',
    'min_gabor_energy': 'MIN_GABOR_ENERGY',
    'max_directional_anisotropy': 'MAX_DIRECTIONAL_ANISOTROPY',
}


def _prediction_class_name(prediction):
    class_index = int(prediction.probs.top1)
    class_names = prediction.names
    if isinstance(class_names, dict):
        class_name = class_names.get(class_index)
    else:
        class_name = class_names[class_index]
    if class_name not in {'crack', 'no_crack'}:
        raise ValueError(f'Unexpected classifier class at index {class_index}: {class_name}')
    return class_name


def _material_target(category):
    normalized = category.lower()
    if 'no_crack' in normalized or 'no-crack' in normalized:
        return None
    if 'concrete' in normalized and 'crack' in normalized:
        return 'concrete_like'
    if 'wood' in normalized and 'crack' in normalized:
        return 'non_concrete_like'
    return None


def _prediction_probabilities(prediction):
    import numpy as np

    probabilities = prediction.probs.data
    if hasattr(probabilities, 'detach'):
        probabilities = probabilities.detach().cpu().numpy()
    probabilities = np.asarray(probabilities).reshape(-1)
    class_names = prediction.names
    if not isinstance(class_names, dict):
        class_names = dict(enumerate(class_names))
    return {
        class_names[index]: float(probability)
        for index, probability in enumerate(probabilities)
        if index in class_names
    }


def _metrics_from_counts(tp, fp, tn, fn):
    total = tp + fp + tn + fn
    return {
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'total': total,
        'positive_support': tp + fn,
        'negative_support': tn + fp,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'specificity': tn / (tn + fp) if tn + fp else 0.0,
        'accuracy': (tp + tn) / total if total else 0.0,
    }


def _run_output_root(model_path, default_root=None):
    model_path = Path(model_path).resolve()
    for parent in model_path.parents:
        if (parent / 'run_manifest.json').exists():
            return parent
    return Path(default_root) if default_root is not None else model_path.parent


def _evaluation_output_dir(outputs_root, split, timestamp):
    evaluation_name = (
        f'evaluation_{timestamp}' if split == 'test'
        else f'evaluation_{split}_{timestamp}'
    )
    return Path(outputs_root) / evaluation_name


def _apply_mechanics_overrides(config, overrides):
    unknown = set(overrides) - _MECHANICS_CONFIG_KEYS.keys()
    if unknown:
        raise ValueError(f'Unknown mechanics settings: {sorted(unknown)}')
    for key, value in overrides.items():
        setattr(config, _MECHANICS_CONFIG_KEYS[key], value)


def _save_evaluation_artifacts(
    output_dir,
    model_path,
    dataset_root,
    category_metrics,
    overall_metrics,
    material_metrics,
    material_overall,
    pipeline_metrics,
    predictions,
    evaluation_settings,
    evaluation_split='test',
):
    from src.utils.metrics import plot_confusion_matrix
    from src.utils.visualizer import plot_evaluation_metrics, plot_material_verdicts

    output_dir = Path(output_dir)
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    report_data = {
        'evaluated_at': datetime.now().isoformat(),
        'model': str(Path(model_path).resolve()),
        'dataset': str(Path(dataset_root).resolve()),
        'split': evaluation_split,
        'settings': evaluation_settings,
        'categories': category_metrics,
        'overall_yolo': overall_metrics,
        'material_verdicts': material_overall,
        'material_by_category': material_metrics,
        'final_concrete_crack_pipeline': pipeline_metrics,
    }
    metrics_path = output_dir / 'evaluation_metrics.json'
    metrics_path.write_text(
        json.dumps(report_data, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )

    prediction_path = output_dir / 'predictions.csv'
    fields = (
        'image',
        'category',
        'ground_truth',
        'prediction',
        'crack_probability',
        'confidence',
        'material_verdict',
        'mechanics_verified',
        'final_concrete_crack',
        'crack_plausible',
        'substrate_sample_count',
        'substrate_entropy',
        'gabor_energy',
        'directional_anisotropy',
    )
    with prediction_path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)

    yolo_cm = [
        [overall_metrics['tn'], overall_metrics['fp']],
        [overall_metrics['fn'], overall_metrics['tp']],
    ]
    pipeline_cm = [
        [pipeline_metrics['tn'], pipeline_metrics['fp']],
        [pipeline_metrics['fn'], pipeline_metrics['tp']],
    ]
    plot_confusion_matrix(
        yolo_cm,
        class_names=('no_crack', 'crack'),
        save_path=plots_dir / 'yolo_confusion_matrix.png',
    )
    plot_confusion_matrix(
        pipeline_cm,
        class_names=('not_concrete_crack', 'concrete_crack'),
        save_path=plots_dir / 'pipeline_confusion_matrix.png',
    )
    plot_evaluation_metrics(
        category_metrics,
        save_path=plots_dir / 'yolo_metrics_by_category.png',
    )
    plot_material_verdicts(
        material_metrics,
        save_path=plots_dir / 'material_verdicts.png',
    )

    material_summary = [
        '| Material category | YOLO-positive | Decisive coverage | Uncertain | Decisive accuracy |',
        '|---|---:|---:|---:|---:|',
    ]
    for category, values in sorted(material_metrics.items()):
        material_summary.append(
            f'| {category} | {values["tested"]} | {values["coverage"]:.1%} '
            f'| {values["uncertain"]} ({values["uncertain_rate"]:.1%}) '
            f'| {values["decisive_accuracy"]:.1%} |'
        )

    report_lines = [
        '# Crack Detection Evaluation',
        '',
        f'- Evaluated: {report_data["evaluated_at"]}',
        f'- Model: `{report_data["model"]}`',
        f'- Dataset: `{report_data["dataset"]}`',
        f'- Split: `{evaluation_split}`',
        f'- Prediction settings: `{json.dumps(evaluation_settings, ensure_ascii=False)}`',
        '',
        '## YOLO crack classification',
        '',
        'All classification metrics use `crack` as the positive class; `—` marks a metric '
        'without support in that category.',
        '',
        '| Category | Images | Recall | Precision | Specificity | Accuracy |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for category, values in sorted(category_metrics.items()):
        recall = f'{values["recall"]:.1%}' if values['positive_support'] else '—'
        specificity = (
            f'{values["specificity"]:.1%}' if values['negative_support'] else '—'
        )
        report_lines.append(
            f'| {category} | {values["total"]} | {recall} '
            f'| {values["precision"]:.1%} | {specificity} '
            f'| {values["accuracy"]:.1%} |'
        )
    report_lines.extend(
        [
            f'| **Overall** | {overall_metrics["total"]} | {overall_metrics["recall"]:.1%} '
            f'| {overall_metrics["precision"]:.1%} | {overall_metrics["specificity"]:.1%} '
            f'| {overall_metrics["accuracy"]:.1%} |',
            '',
            '![YOLO confusion matrix](plots/yolo_confusion_matrix.png)',
            '',
            '![YOLO metrics by category](plots/yolo_metrics_by_category.png)',
            '',
            '## Material decision layer',
            '',
            *material_summary,
            '',
            'Decisive accuracy is computed only over non-uncertain material verdicts. '
            'Coverage and uncertainty rate use YOLO-positive images as the denominator.',
            '',
            f'- Overall decisive accuracy: {material_overall["decisive_accuracy"]:.1%}',
            f'- Overall decisive coverage: {material_overall["coverage"]:.1%}',
            f'- Overall uncertain rate: {material_overall["uncertain_rate"]:.1%}',
            '',
            '![Material verdicts](plots/material_verdicts.png)',
            '',
            '## End-to-end concrete-crack decision',
            '',
            f'- TP / FP / TN / FN: {pipeline_metrics["tp"]} / {pipeline_metrics["fp"]} / '
            f'{pipeline_metrics["tn"]} / {pipeline_metrics["fn"]}',
            f'- Recall: {pipeline_metrics["recall"]:.1%}',
            f'- Specificity: {pipeline_metrics["specificity"]:.1%}',
            f'- Accuracy: {pipeline_metrics["accuracy"]:.1%}',
            '',
            '![End-to-end confusion matrix](plots/pipeline_confusion_matrix.png)',
            '',
        ]
    )
    if evaluation_split == 'validation':
        report_lines.extend(
            [
                'This validation split may be used to tune mechanics thresholds. Its results '
                'are not an independent final estimate; keep the test split untouched.',
            ]
        )
    else:
        report_lines.extend(
            [
                'The mechanics anisotropy threshold was adjusted after inspecting this holdout '
                'in the prior experiment. Treat these material-layer results as exploratory, '
                'not as an independent final estimate.',
            ]
        )
    (output_dir / 'evaluation_report.md').write_text(
        '\n'.join(report_lines) + '\n',
        encoding='utf-8',
    )
    logger.info(f'Evaluation report saved to {output_dir}')


def evaluate_model(
    model_path,
    dataset_root,
    output_dir=None,
    split='test',
    mechanics_overrides=None,
):
    """Run evaluation on material-labeled validation or test categories.

    Metrics per material:
    - Recall (crack): TP / (TP + FN) — насколько хорошо находит трещины
    - Precision (no_crack): TN / (TN + FP) — насколько хорошо пропускает без трещин
    """
    if split not in {'validation', 'test'}:
        raise ValueError(f'Unsupported evaluation split: {split}')

    try:
        from ultralytics import YOLO
        from src.utils.config import Config
        from src.utils.crack_mechanics_validator import ConcreteCrackMechanicsValidator
    except ImportError:
        logger.error('ultralytics and project inference dependencies are required for evaluation')
        raise

    logger.info(f'Loading model: {model_path}')
    model = YOLO(str(model_path))
    config = Config()
    run_root = _run_output_root(model_path, config.OUTPUTS_PATH)
    manifest_path = run_root / 'run_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        mechanics = manifest.get('mechanics', {})
        config.MIN_SUBSTRATE_ENTROPY = mechanics.get(
            'min_substrate_entropy', config.MIN_SUBSTRATE_ENTROPY
        )
        config.MIN_GABOR_ENERGY = mechanics.get(
            'min_gabor_energy', config.MIN_GABOR_ENERGY
        )
        config.MAX_DIRECTIONAL_ANISOTROPY = mechanics.get(
            'max_directional_anisotropy', config.MAX_DIRECTIONAL_ANISOTROPY
        )
    _apply_mechanics_overrides(config, mechanics_overrides or {})
    mechanics_validator = ConcreteCrackMechanicsValidator(
        min_substrate_entropy=config.MIN_SUBSTRATE_ENTROPY,
        min_gabor_energy=config.MIN_GABOR_ENERGY,
        max_directional_anisotropy=config.MAX_DIRECTIONAL_ANISOTROPY,
    )

    split_dir = Path(dataset_root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f'{split.title()} directory not found: {split_dir}')

    categories = sorted(path for path in split_dir.iterdir() if path.is_dir())
    if not categories:
        raise ValueError(f'No categories found in {split_dir}')

    category_metrics = {}
    material_metrics_by_category = {}
    predictions_csv = []
    pipeline_counts = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    for category_dir in categories:
        category = category_dir.name
        image_paths = sorted(
            path
            for path in category_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
        )
        if not image_paths:
            logger.warning(f'No supported images in {category_dir}; skipping')
            continue

        is_crack_category = 'crack' in category.lower() and 'no' not in category.lower()
        is_concrete_crack = _material_target(category) == 'concrete_like'
        expected_material = _material_target(category)
        ground_truth = 'crack' if is_crack_category else 'no_crack'
        counts = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
        material_counts = {
            'expected': expected_material,
            'tested': 0,
            'correct': 0,
            'uncertain': 0,
            'concrete_like': 0,
            'non_concrete_like': 0,
        }

        for prediction in model.predict(
            source=str(category_dir),
            conf=0.5,
            verbose=False,
            imgsz=416,
            batch=4,
            stream=True,
        ):
            if prediction.probs is None:
                raise ValueError(
                    f'Model produced no classification probabilities for {prediction.path}'
                )
            predicted_class = _prediction_class_name(prediction)
            probabilities = _prediction_probabilities(prediction)
            crack_probability = probabilities.get('crack')
            if crack_probability is None:
                raise ValueError(f'Model probabilities do not include crack for {prediction.path}')
            confidence = max(probabilities.values())

            mechanics_result = None
            verdict = 'not_evaluated'
            substrate = None
            if predicted_class == 'crack':
                image = prediction.orig_img
                if image is None:
                    raise ValueError(f'Missing original image for prediction in {prediction.path}')
                candidate_mask = mechanics_validator.extract_candidate_mask(image)
                mechanics_result = mechanics_validator.evaluate(image, candidate_mask)
                verdict = mechanics_result['material_verdict']
                substrate = mechanics_result['metrics']['substrate_texture']
                if expected_material is not None:
                    material_counts['tested'] += 1
                    material_counts[verdict] += 1
                    if verdict == expected_material:
                        material_counts['correct'] += 1

            final_prediction = bool(mechanics_result and mechanics_result['verified'])
            if is_concrete_crack:
                pipeline_counts['tp' if final_prediction else 'fn'] += 1
            else:
                pipeline_counts['fp' if final_prediction else 'tn'] += 1

            if is_crack_category and predicted_class == 'crack':
                counts['tp'] += 1
            elif is_crack_category:
                counts['fn'] += 1
            elif predicted_class == 'crack':
                counts['fp'] += 1
            else:
                counts['tn'] += 1

            predictions_csv.append(
                {
                    'image': Path(prediction.path).name,
                    'category': category,
                    'ground_truth': ground_truth,
                    'prediction': predicted_class,
                    'crack_probability': crack_probability,
                    'confidence': confidence,
                    'material_verdict': verdict,
                    'mechanics_verified': (
                        bool(mechanics_result['verified']) if mechanics_result else ''
                    ),
                    'final_concrete_crack': final_prediction,
                    'crack_plausible': (
                        bool(mechanics_result['crack_plausible'])
                        if mechanics_result else ''
                    ),
                    'substrate_sample_count': substrate['sample_count'] if substrate else '',
                    'substrate_entropy': (
                        substrate['glcm']['entropy'] if substrate else ''
                    ),
                    'gabor_energy': (
                        substrate['gabor']['total_energy'] if substrate else ''
                    ),
                    'directional_anisotropy': (
                        substrate['gabor']['directional_anisotropy']
                        if substrate else ''
                    ),
                }
            )

        category_metrics[category] = _metrics_from_counts(**counts)
        if expected_material is not None:
            decisive = material_counts['tested'] - material_counts['uncertain']
            material_counts.update(
                {
                    'coverage': decisive / material_counts['tested']
                    if material_counts['tested'] else 0.0,
                    'uncertain_rate': material_counts['uncertain'] / material_counts['tested']
                    if material_counts['tested'] else 0.0,
                    'decisive_accuracy': material_counts['correct'] / decisive
                    if decisive else 0.0,
                }
            )
            material_metrics_by_category[category] = material_counts

    if not predictions_csv:
        raise ValueError(f'No supported images were evaluated in {split_dir}')

    overall_counts = {
        key: sum(values[key] for values in category_metrics.values())
        for key in ('tp', 'fp', 'tn', 'fn')
    }
    overall_metrics = _metrics_from_counts(**overall_counts)
    material_totals = {
        key: sum(values[key] for values in material_metrics_by_category.values())
        for key in ('tested', 'correct', 'uncertain', 'concrete_like', 'non_concrete_like')
    }
    material_decisive = material_totals['tested'] - material_totals['uncertain']
    material_overall = {
        **material_totals,
        'coverage': material_decisive / material_totals['tested']
        if material_totals['tested'] else 0.0,
        'uncertain_rate': material_totals['uncertain'] / material_totals['tested']
        if material_totals['tested'] else 0.0,
        'decisive_accuracy': material_totals['correct'] / material_decisive
        if material_decisive else 0.0,
    }
    pipeline_metrics = _metrics_from_counts(**pipeline_counts)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir = (
        Path(output_dir)
        if output_dir
        else _evaluation_output_dir(config.OUTPUTS_PATH, split, timestamp)
    )
    evaluation_settings = {
        'split': split,
        'confidence_threshold': 0.5,
        'image_size': 416,
        'batch_size': 4,
        'mechanics': {
            'min_substrate_entropy': config.MIN_SUBSTRATE_ENTROPY,
            'min_gabor_energy': config.MIN_GABOR_ENERGY,
            'max_directional_anisotropy': config.MAX_DIRECTIONAL_ANISOTROPY,
        },
    }
    _save_evaluation_artifacts(
        output_dir=output_dir,
        model_path=model_path,
        dataset_root=dataset_root,
        category_metrics=category_metrics,
        overall_metrics=overall_metrics,
        material_metrics=material_metrics_by_category,
        material_overall=material_overall,
        pipeline_metrics=pipeline_metrics,
        predictions=predictions_csv,
        evaluation_settings=evaluation_settings,
        evaluation_split=split,
    )

    logger.info(
        f'Evaluation summary: YOLO recall={overall_metrics["recall"]:.2%}, '
        f'pipeline recall={pipeline_metrics["recall"]:.2%}, '
        f'material decisive accuracy={material_overall["decisive_accuracy"]:.2%}, '
        f'uncertain rate={material_overall["uncertain_rate"]:.2%}'
    )
    return category_metrics


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate YOLO crack detection on multiple materials'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model weights (best.pt)',
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=str(_project_root / 'data' / 'dataset'),
        help='Path to dataset directory (default: data/dataset)',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory for evaluation report files (default: timestamped folder under outputs/)',
    )
    parser.add_argument(
        '--split',
        choices=('validation', 'test'),
        default='test',
        help='Material evaluation split; use validation for threshold tuning (default: test)',
    )
    parser.add_argument('--min-substrate-entropy', type=float, default=None)
    parser.add_argument('--min-gabor-energy', type=float, default=None)
    parser.add_argument('--max-directional-anisotropy', type=float, default=None)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f'Model not found: {model_path}')

    try:
        mechanics_overrides = {
            key: value
            for key, value in (
                ('min_substrate_entropy', args.min_substrate_entropy),
                ('min_gabor_energy', args.min_gabor_energy),
                ('max_directional_anisotropy', args.max_directional_anisotropy),
            )
            if value is not None
        }
        evaluate_model(
            args.model,
            args.dataset,
            output_dir=args.output_dir,
            split=args.split,
            mechanics_overrides=mechanics_overrides,
        )
    finally:
        shutdown_logging()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info('Evaluation cancelled by user')
        shutdown_logging()
