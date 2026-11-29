import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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


if __name__ == '__main__':
    unittest.main()
