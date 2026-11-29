import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from main import _organize_training_outputs
from src.models.yolo_crack_detector import YOLOCrackDetector


class TrainingOutputTests(unittest.TestCase):
    def test_training_uses_run_scoped_output_directory(self):
        class ModelStub:
            def __init__(self):
                self.kwargs = None

            def train(self, **kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(save_dir=Path(kwargs['project']) / kwargs['name'])

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / 'outputs' / 'baseline_20261129_123456'
            config = SimpleNamespace(
                DEVICE='cpu',
                CONF_THRESHOLD=0.5,
                EPOCHS=3,
                BATCH_SIZE=4,
                IMGSZ=224,
                PATIENCE=2,
                NUM_WORKERS=0,
                TASK='classify',
                OUTPUTS_PATH=run_dir,
            )
            detector = YOLOCrackDetector(config=config)
            model_stub = ModelStub()
            detector.model = model_stub

            result = detector.train(dataset_root=Path(tmpdir) / 'dataset')

            self.assertEqual(model_stub.kwargs['project'], str(run_dir))
            self.assertEqual(model_stub.kwargs['name'], 'training')
            self.assertTrue(model_stub.kwargs['exist_ok'])
            self.assertEqual(result.save_dir, run_dir / 'training')

    def test_training_outputs_keep_reports_and_remove_batch_previews(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / 'outputs' / 'baseline_20261129_123456'
            training_dir = run_dir / 'training'
            plots_dir = run_dir / 'plots'
            training_dir.mkdir(parents=True)

            for name in (
                'args.yaml',
                'results.csv',
                'results.png',
                'train_batch0.jpg',
                'val_batch0_labels.jpg',
                'val_batch0_pred.jpg',
                'confusion_matrix.png',
                'confusion_matrix_normalized.png',
            ):
                (training_dir / name).write_text('artifact', encoding='utf-8')

            _organize_training_outputs(run_dir, training_dir)

            self.assertTrue((training_dir / 'args.yaml').exists())
            self.assertTrue((training_dir / 'results.csv').exists())
            self.assertFalse((training_dir / 'results.png').exists())
            self.assertFalse((training_dir / 'train_batch0.jpg').exists())
            self.assertFalse((training_dir / 'val_batch0_labels.jpg').exists())
            self.assertFalse((training_dir / 'val_batch0_pred.jpg').exists())
            self.assertTrue((plots_dir / 'training_confusion_matrix.png').exists())
            self.assertTrue(
                (plots_dir / 'training_confusion_matrix_normalized.png').exists()
            )


if __name__ == '__main__':
    unittest.main()
