import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.data_preparation.dataset_converter import DatasetConverter


class DatasetConverterTests(unittest.TestCase):
    def test_split_is_reproducible_and_shuffled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = SimpleNamespace(
                DATASET_ROOT=root / 'dataset',
                RANDOM_SEED=42,
                TRAIN_SPLIT=0.75,
            )
            source = root / 'source'
            source.mkdir()
            image_paths = []
            for index in range(4):
                image_path = source / f'image_{index}.jpg'
                image_path.write_bytes(b'image')
                image_paths.append(image_path)

            converter = DatasetConverter(config)
            converter._split_and_copy(image_paths, 'crack')

            train_files = sorted((config.DATASET_ROOT / 'train' / 'crack').iterdir())
            val_files = sorted((config.DATASET_ROOT / 'val' / 'crack').iterdir())

            self.assertEqual(len(train_files), 3)
            self.assertEqual(len(val_files), 1)
            self.assertNotEqual(
                [path.name for path in train_files], [path.name for path in image_paths[:3]]
            )

    def test_wood_annotations_select_crack_classes_and_keep_other_images_negative(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / 'images'
            annotation_dir = root / 'labels'
            image_dir.mkdir()
            annotation_dir.mkdir()
            for name, annotation in (
                ('crack', '0 0.5 0.5 0.1 0.8\n'),
                ('knot_crack', '3 0.5 0.5 0.1 0.8\n'),
                ('knot', '1 0.5 0.5 0.1 0.1\n'),
                ('clean', ''),
            ):
                (image_dir / f'{name}.jpg').write_bytes(b'image')
                (annotation_dir / f'{name}.txt').write_text(annotation, encoding='utf-8')

            config = SimpleNamespace(
                WOOD_PATH=root,
                RANDOM_SEED=42,
                TRAIN_SPLIT=0.8,
                VAL_SPLIT=0.2,
            )
            converter = DatasetConverter(config, auto_download=False)

            cracks, no_cracks = converter._collect_wood_images()

            self.assertEqual({path.stem for path in cracks}, {'crack', 'knot_crack'})
            self.assertEqual({path.stem for path in no_cracks}, {'knot', 'clean'})

    def test_material_holdout_is_disjoint_and_uses_configured_ratio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = SimpleNamespace(
                RANDOM_SEED=42,
                TRAIN_SPLIT=0.8,
                VAL_SPLIT=0.2,
                TEST_SPLIT=0.2,
            )
            converter = DatasetConverter(config, auto_download=False)
            paths = [Path(temp_dir) / f'image_{index}.jpg' for index in range(20)]

            splits = converter._split_source(paths)

            self.assertEqual(len(splits['train']), 12)
            self.assertEqual(len(splits['val']), 4)
            self.assertEqual(len(splits['test']), 4)
            self.assertFalse(set(splits['train']) & set(splits['val']))
            self.assertFalse(set(splits['train']) & set(splits['test']))
            self.assertFalse(set(splits['val']) & set(splits['test']))
            self.assertEqual(
                set(splits['train'] + splits['val'] + splits['test']),
                set(paths),
            )


if __name__ == '__main__':
    unittest.main()
