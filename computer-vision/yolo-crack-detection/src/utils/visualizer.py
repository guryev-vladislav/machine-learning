import csv
from pathlib import Path

import numpy as np

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

try:
    import cv2
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
except Exception as e:
    logger.error(f'Visualization dependencies missing: {e}')


def plot_training_history(history, save_path=None, title='YOLOv8 Training History'):
    if not history:
        logger.warning('No history data to plot')
        return

    fig = plt.figure(figsize=(14, 5))
    gs = GridSpec(1, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0])
    if 'train_loss' in history:
        ax1.plot(history['train_loss'], label='Train Loss', linewidth=2, marker='o', markersize=3)
    if 'val_loss' in history:
        ax1.plot(history['val_loss'], label='Val Loss', linewidth=2, marker='s', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Over Epochs', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    if 'train_acc' in history:
        ax2.plot(
            history['train_acc'], label='Train Accuracy', linewidth=2, marker='o', markersize=3
        )
    if 'val_acc' in history:
        ax2.plot(history['val_acc'], label='Val Accuracy', linewidth=2, marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Accuracy Over Epochs', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Saved training history plot to {save_path}')
        plt.close()
    else:
        plt.show()


def _safe_float(value):
    try:
        if value is None or value == '':
            return None
        return float(value)
    except Exception:
        return None


def _safe_int(value):
    try:
        if value is None or value == '':
            return None
        return int(float(value))
    except Exception:
        return None


def load_ultralytics_history(results_csv):
    results_csv = Path(results_csv)
    if not results_csv.exists():
        logger.warning(f'results.csv not found: {results_csv}')
        return None

    with open(results_csv, encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if any((v or '').strip() for v in row.values())]

    if not rows:
        logger.warning(f'No rows found in results.csv: {results_csv}')
        return None

    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'train_metric': [],
        'val_metric': [],
        'top1': [],
        'top5': [],
    }

    def _get_first_present(row, keys):
        for k in keys:
            if k in row and (row[k] is not None and str(row[k]).strip() != ''):
                return row[k]
        return None

    train_metric_keys = [
        'metrics/accuracy_top1',
        'train/metrics/accuracy_top1',
        'train/accuracy',
        'train_acc',
        'metrics/top1',
        'metrics/acc',
    ]
    val_metric_keys = [
        'val/metrics/accuracy_top1',
        'metrics/val_accuracy_top1',
        'val/metrics/accuracy',
        'val_accuracy',
        'val_acc',
    ]

    for row in rows:
        epoch = _safe_int(row.get('epoch'))
        if epoch is not None:
            history['epochs'].append(epoch)

        train_loss = _safe_float(row.get('train/loss') or row.get('train_loss'))
        if train_loss is not None:
            history['train_loss'].append(train_loss)

        val_loss = _safe_float(row.get('val/loss') or row.get('val_loss'))
        if val_loss is not None:
            history['val_loss'].append(val_loss)

        train_metric_val = _safe_float(_get_first_present(row, train_metric_keys))
        val_metric_val = _safe_float(_get_first_present(row, val_metric_keys))

        if train_metric_val is not None:
            history['train_metric'].append(train_metric_val)

        if val_metric_val is not None:
            history['val_metric'].append(val_metric_val)

        top1 = _safe_float(row.get('metrics/accuracy_top1') or row.get('metrics/top1'))
        if top1 is not None:
            history['top1'].append(top1)
            if train_metric_val is None:
                history['train_metric'].append(top1)

        top5 = _safe_float(row.get('metrics/accuracy_top5') or row.get('metrics/top5'))
        if top5 is not None:
            history['top5'].append(top5)

    return history


def plot_ultralytics_training_curves(results_csv, save_path=None, title='YOLO Training Curves'):
    history = load_ultralytics_history(results_csv)
    if not history:
        return

    epochs = history.get('epochs') or list(
        range(
            1,
            max(
                len(history.get('train_loss', [])),
                len(history.get('val_loss', [])),
                len(history.get('train_metric', [])),
                len(history.get('val_metric', [])),
                len(history.get('top1', [])),
                len(history.get('top5', [])),
            )
            + 1,
        )
    )

    fig = plt.figure(figsize=(14, 5))
    gs = GridSpec(1, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0])
    if history.get('train_loss'):
        ax1.plot(
            epochs[: len(history['train_loss'])], history['train_loss'], label='Train', linewidth=2
        )
    if history.get('val_loss'):
        ax1.plot(epochs[: len(history['val_loss'])], history['val_loss'], label='Val', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('YOLO: Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])

    has_train_val_metric = bool(history.get('train_metric')) or bool(history.get('val_metric'))
    if has_train_val_metric:
        if history.get('train_metric'):
            ax2.plot(
                epochs[: len(history['train_metric'])],
                history['train_metric'],
                label='Train',
                linewidth=2,
            )
        if history.get('val_metric'):
            ax2.plot(
                epochs[: len(history['val_metric'])],
                history['val_metric'],
                label='Val',
                linewidth=2,
            )
        ax2.set_ylabel('Metric', fontsize=12)
        ax2.set_title('YOLO: Metric (Train vs Val)', fontsize=14, fontweight='bold')
    else:
        if history.get('top1'):
            ax2.plot(epochs[: len(history['top1'])], history['top1'], label='Top-1', linewidth=2)
        if history.get('top5'):
            ax2.plot(epochs[: len(history['top5'])], history['top5'], label='Top-5', linewidth=2)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('YOLO: Metric', fontsize=14, fontweight='bold')

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Saved YOLO training curves to {save_path}')
        plt.close()
    else:
        plt.show()


def plot_model_comparison(models_data, save_path=None):
    if not models_data:
        logger.warning('No models data to compare')
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ['accuracy', 'precision', 'recall', 'f1']

    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]

        names = [m['name'] for m in models_data if metric in m]
        values = [m[metric] for m in models_data if metric in m]

        colors = plt.get_cmap('viridis')(np.linspace(0, 1, len(names)))
        bars = ax.bar(names, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f'{value:.3f}',
                ha='center',
                va='bottom',
                fontsize=10,
                fontweight='bold',
            )

        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'{metric.capitalize()}', fontsize=13, fontweight='bold')
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Saved model comparison to {save_path}')
        plt.close()
    else:
        plt.show()


def plot_detection_results(image_path, detections, save_path=None, confidence_threshold=0.5):
    img = cv2.imread(str(image_path))
    if img is None:
        logger.error(f'Failed to read image: {image_path}')
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(img_rgb)

    colors = {'crack': 'red', 'no_crack': 'green'}
    for det in detections:
        if det.get('confidence', 0) < confidence_threshold:
            continue

        cls = det.get('class', 'unknown')
        conf = det.get('confidence', 0)
        box = det.get('box', None)

        if box is None:
            continue

        x1, y1, x2, y2 = box
        color = colors.get(cls, 'blue')

        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)

        label = f'{cls}: {conf:.2f}'
        ax.text(
            x1,
            y1 - 5,
            label,
            fontsize=10,
            color=color,
            fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7),
        )

    ax.set_title(f'Detection Results: {Path(image_path).stem}', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f'Saved detection results to {save_path}')
        plt.close()
    else:
        plt.show()


def plot_class_distribution(class_counts, save_path=None, title='Class Distribution'):
    if not class_counts:
        logger.warning('No class data to plot')
        return

    split_counts = {
        split: counts for split, counts in class_counts.items() if isinstance(counts, dict)
    }
    if split_counts:
        splits = list(split_counts)
        classes = list(dict.fromkeys(
            class_name
            for counts in split_counts.values()
            for class_name in counts
        ))
        fig, ax = plt.subplots(figsize=(max(9, len(classes) * 1.6), 5))
        positions = np.arange(len(classes))
        width = 0.8 / len(splits)
        colors = plt.get_cmap('Set2')(np.linspace(0, 1, len(splits)))
        for split_index, split in enumerate(splits):
            counts = [split_counts[split].get(class_name, 0) for class_name in classes]
            bars = ax.bar(
                positions + (split_index - (len(splits) - 1) / 2) * width,
                counts,
                width,
                label=split.replace('_', ' ').title(),
                color=colors[split_index],
                edgecolor='white',
            )
            ax.bar_label(bars, fmt='%d', padding=2, fontsize=8)
        ax.set_xticks(positions, classes, rotation=20, ha='right')
        ax.set_ylabel('Images')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.25, axis='y')
        fig.tight_layout()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        colors = plt.get_cmap('Set2')(np.linspace(0, 1, len(classes)))

        bars = axes[0].bar(
            classes, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=2
        )
        for bar, count in zip(bars, counts):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f'{int(count)}',
                ha='center',
                va='bottom',
                fontsize=12,
                fontweight='bold',
            )

        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Absolute Distribution', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[1].pie(
            counts,
            labels=classes,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'},
        )
        axes[1].set_title('Relative Distribution', fontsize=13, fontweight='bold')
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Saved class distribution to {save_path}')
        plt.close(fig)
    else:
        plt.show()


def plot_evaluation_metrics(category_metrics, save_path=None):
    if not category_metrics:
        logger.warning('No evaluation metrics to plot')
        return

    metric_names = ('recall', 'precision', 'specificity', 'accuracy')
    categories = list(category_metrics)
    positions = np.arange(len(categories))
    width = 0.8 / len(metric_names)
    fig, ax = plt.subplots(figsize=(max(10, len(categories) * 2), 5))
    colors = plt.get_cmap('Set2')(np.linspace(0, 1, len(metric_names)))

    for metric_index, metric in enumerate(metric_names):
        values = []
        for category in categories:
            metrics = category_metrics[category]
            support = (
                metrics.get('positive_support', 0)
                if metric == 'recall'
                else metrics.get('negative_support', 0)
                if metric == 'specificity'
                else metrics.get('tp', 0) + metrics.get('fp', 0)
                if metric == 'precision'
                else metrics.get('total', 0)
            )
            values.append(metrics.get(metric, 0.0) if support else np.nan)
        ax.bar(
            positions + (metric_index - (len(metric_names) - 1) / 2) * width,
            values,
            width,
            label=metric.title(),
            color=colors[metric_index],
        )

    ax.set_xticks(positions, categories, rotation=20, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('YOLO Test Metrics by Category', fontweight='bold')
    ax.legend(ncols=4)
    ax.grid(True, alpha=0.25, axis='y')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info(f'Saved evaluation metrics plot to {save_path}')
    else:
        plt.show()


def plot_material_verdicts(material_metrics, save_path=None):
    if not material_metrics:
        logger.warning('No material verdict metrics to plot')
        if save_path:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.text(0.5, 0.5, 'No material-labeled categories were evaluated', ha='center')
            ax.axis('off')
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        return

    categories = list(material_metrics)
    correct = [material_metrics[name].get('correct', 0) for name in categories]
    uncertain = [material_metrics[name].get('uncertain', 0) for name in categories]
    tested = [material_metrics[name].get('tested', 0) for name in categories]
    incorrect = [
        max(tested[index] - correct[index] - uncertain[index], 0)
        for index in range(len(categories))
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(categories) * 2), 5))
    ax.bar(categories, correct, label='Correct decisive', color='#4c9f70')
    ax.bar(categories, incorrect, bottom=correct, label='Incorrect decisive', color='#d95f59')
    ax.bar(
        categories,
        uncertain,
        bottom=np.asarray(correct) + np.asarray(incorrect),
        label='Uncertain',
        color='#e6b655',
    )
    ax.set_ylabel('YOLO-positive images')
    ax.set_title('Material Verdict Coverage and Correctness', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.25, axis='y')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info(f'Saved material verdict plot to {save_path}')
    else:
        plt.show()


def plot_comprehensive_report(metrics_dict, save_path=None, run_metadata=None):
    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(2, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0], projection='polar')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [
        metrics_dict.get('accuracy', 0),
        metrics_dict.get('precision', 0),
        metrics_dict.get('recall', 0),
        metrics_dict.get('f1', 0),
    ]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    ax1.plot(angles, values, 'o-', linewidth=2, color='blue')
    ax1.fill(angles, values, alpha=0.25, color='blue')
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metrics, fontsize=10)
    ax1.set_ylim(0, 1)
    ax1.set_title('Classification Metrics', fontsize=12, fontweight='bold', pad=20)
    ax1.grid(True)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    metrics_text = (
        f'Accuracy: {metrics_dict.get("accuracy", 0):.4f}\n'
        f'Precision: {metrics_dict.get("precision", 0):.4f}\n'
        f'Recall: {metrics_dict.get("recall", 0):.4f}\n'
        f'F1-Score: {metrics_dict.get("f1", 0):.4f}\n'
        f'ROC AUC: {metrics_dict.get("roc_auc", 0):.4f}\n'
        f'Confusion Matrix: {metrics_dict.get("confusion_matrix", [])}'
    )
    ax2.text(
        0.05,
        0.5,
        metrics_text,
        transform=ax2.transAxes,
        fontsize=12,
        va='center',
        ha='left',
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray'),
    )

    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')

    summary_text = f"""
    Model Performance Summary

    - Overall Accuracy: {metrics_dict.get('accuracy', 0):.2%}
    - Precision (True Positives / All Positives): {metrics_dict.get('precision', 0):.2%}
    - Recall (True Positives / Actual Positives): {metrics_dict.get('recall', 0):.2%}
    - F1-Score (Harmonic Mean): {metrics_dict.get('f1', 0):.4f}
    - ROC AUC (Area Under Curve): {metrics_dict.get('roc_auc', 0):.4f}

    The model demonstrates {'strong' if metrics_dict.get('f1', 0) > 0.85 else 'moderate'} performance
    in crack detection tasks.
    """

    ax3.text(
        0.05,
        0.95,
        summary_text,
        transform=ax3.transAxes,
        fontsize=11,
        verticalalignment='top',
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    )

    plt.suptitle('Comprehensive Model Report', fontsize=16, fontweight='bold')

    if run_metadata:
        meta_lines = []
        for key in ['run_name', 'epochs', 'batch_size', 'imgsz', 'device', 'dataset_root']:
            if key in run_metadata and run_metadata[key] is not None:
                meta_lines.append(f'{key}: {run_metadata[key]}')
        if meta_lines:
            fig.text(
                0.5,
                0.02,
                ' | '.join(meta_lines),
                ha='center',
                va='bottom',
                fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray'),
            )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Saved comprehensive report to {save_path}')
        plt.close()
    else:
        plt.show()


def save_detection_comparison(original_path, annotated_path, save_path=None):
    orig = cv2.imread(str(original_path))
    annot = cv2.imread(str(annotated_path))

    if orig is None or annot is None:
        logger.error('Failed to load images for comparison')
        return

    orig_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    annot_rgb = cv2.cvtColor(annot, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].imshow(orig_rgb)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(annot_rgb)
    axes[1].set_title('Crack Detections', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f'Saved comparison to {save_path}')
        plt.close()
    else:
        plt.show()
