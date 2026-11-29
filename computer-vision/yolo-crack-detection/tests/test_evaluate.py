import unittest
import csv
import json
import tempfile
from types import SimpleNamespace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')

from evaluate import (
    _material_target,
    _metrics_from_counts,
    _prediction_class_name,
    _prediction_probabilities,
    _save_evaluation_artifacts,
)


class EvaluationHelpersTests(unittest.TestCase):
    def test_prediction_class_uses_model_names_not_class_index_order(self):
        prediction = SimpleNamespace(
            probs=SimpleNamespace(top1=0),
            names={0: 'no_crack', 1: 'crack'},
        )

        self.assertEqual(_prediction_class_name(prediction), 'no_crack')

    def test_material_targets_distinguish_concrete_wood_and_no_crack(self):
        self.assertEqual(_material_target('concrete_crack'), 'concrete_like')
        self.assertEqual(_material_target('wood_crack'), 'non_concrete_like')
        self.assertIsNone(_material_target('no_crack'))

    def test_prediction_probabilities_follow_model_class_names(self):
        prediction = SimpleNamespace(
            probs=SimpleNamespace(data=np.array([0.8, 0.2])),
            names={0: 'no_crack', 1: 'crack'},
        )

        self.assertEqual(
            _prediction_probabilities(prediction),
            {'no_crack': 0.8, 'crack': 0.2},
        )

    def test_metrics_from_counts_uses_expected_denominators(self):
        metrics = _metrics_from_counts(tp=3, fp=1, tn=4, fn=2)

        self.assertEqual(metrics['recall'], 0.6)
        self.assertEqual(metrics['specificity'], 0.8)
        self.assertEqual(metrics['total'], 10)

    def test_saves_evaluation_report_data_predictions_and_plots(self):
        category_metrics = {
            'concrete_crack': _metrics_from_counts(tp=3, fp=1, tn=0, fn=2),
            'no_crack': _metrics_from_counts(tp=0, fp=1, tn=4, fn=0),
        }
        material_metrics = {
            'concrete_crack': {
                'tested': 4,
                'correct': 3,
                'uncertain': 1,
                'concrete_like': 3,
                'non_concrete_like': 0,
                'coverage': 0.75,
                'uncertain_rate': 0.25,
                'decisive_accuracy': 1.0,
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / 'evaluation'
            predictions = [
                {
                    'image': 'sample.jpg',
                    'category': 'concrete_crack',
                    'ground_truth': 'crack',
                    'prediction': 'crack',
                    'crack_probability': 0.91,
                    'confidence': 0.91,
                    'material_verdict': 'concrete_like',
                    'mechanics_verified': True,
                    'final_concrete_crack': True,
                }
            ]
            _save_evaluation_artifacts(
                output_dir=output_dir,
                model_path='model.pt',
                dataset_root='data/material_eval',
                category_metrics=category_metrics,
                overall_metrics=_metrics_from_counts(tp=3, fp=2, tn=4, fn=2),
                material_metrics=material_metrics,
                material_overall={
                    'tested': 4,
                    'correct': 3,
                    'uncertain': 1,
                    'concrete_like': 3,
                    'non_concrete_like': 0,
                    'coverage': 0.75,
                    'uncertain_rate': 0.25,
                    'decisive_accuracy': 1.0,
                },
                pipeline_metrics=_metrics_from_counts(tp=2, fp=1, tn=4, fn=3),
                predictions=predictions,
                evaluation_settings={'confidence_threshold': 0.5},
            )

            metrics_path = output_dir / 'evaluation_metrics.json'
            report_path = output_dir / 'evaluation_report.md'
            predictions_path = output_dir / 'predictions.csv'
            metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
            with predictions_path.open(encoding='utf-8', newline='') as file:
                saved_predictions = list(csv.DictReader(file))
            self.assertEqual(metrics['overall_yolo']['recall'], 0.6)
            self.assertEqual(saved_predictions[0]['image'], 'sample.jpg')
            self.assertIn('uncertain rate', report_path.read_text(encoding='utf-8'))
            for plot in (output_dir / 'plots').glob('*.png'):
                self.assertGreater(plot.stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
