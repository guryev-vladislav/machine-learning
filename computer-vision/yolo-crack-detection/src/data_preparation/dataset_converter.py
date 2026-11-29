import hashlib
import random
import shutil
import sys
from pathlib import Path

from tqdm import tqdm

from src.utils.logging_setup import get_logger, shutdown_logging

logger = get_logger(__name__)

try:
    from src.utils.config import Config
except ImportError as e:
    logger.error(f'Critical import error: {e}')
    sys.exit(1)


IMAGE_EXTENSIONS = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff'}
WOOD_CLASS_NAMES = (
    'Crack',
    'Dead_Knot',
    'Knot_Missing',
    'Knot_with_Crack',
    'Live_Knot',
    'Marrow',
    'Quartzity',
    'Resin',
)
WOOD_CRACK_CLASS_IDS = {0, 3}


class DatasetConverter:
    def __init__(self, config=None, auto_download=True):
        self.config = config or Config()
        self.random = random.Random(self.config.RANDOM_SEED)
        self.auto_download = auto_download

    def build_yolo_dataset(self):
        logger.info('Building binary YOLO dataset with material holdout...')
        self._ensure_output_is_empty(self.config.DATASET_ROOT)
        self._ensure_output_is_empty(self.config.MATERIAL_EVAL_PATH)

        if self.auto_download:
            self._ensure_datasets()

        concrete_crack = self._collect_sdnet_images('Cracked')
        concrete_no_crack = self._collect_sdnet_images('Non-cracked')
        deepcrack_train = self._get_images_from_dir(self.config.DEEPCRACK_PATH / 'train_img')
        deepcrack_test = self._get_images_from_dir(self.config.DEEPCRACK_PATH / 'test_img')
        wood_crack, wood_no_crack = self._collect_wood_images()

        if not concrete_crack or not concrete_no_crack or not wood_crack or not wood_no_crack:
            raise ValueError(
                'Expected SDNET concrete crack/no-crack images and annotated wood '
                'crack/no-crack images. Check the configured source paths.'
            )

        logger.info(
            f'Source images: concrete crack={len(concrete_crack) + len(deepcrack_train)}, '
            f'concrete no-crack={len(concrete_no_crack)}, wood crack={len(wood_crack)}, '
            f'wood no-crack={len(wood_no_crack)}, '
            f'DeepCrack official test={len(deepcrack_test)}'
        )

        concrete_crack_parts = self._split_source(concrete_crack)
        deepcrack_train_parts = self._split_source(deepcrack_train, reserve_test=False)
        wood_crack_parts = self._split_source(wood_crack)
        concrete_no_crack_parts = self._split_source(concrete_no_crack)
        wood_no_crack_parts = self._split_source(wood_no_crack)

        self.config.create_directories()
        for split in ('train', 'val'):
            crack_images = (
                concrete_crack_parts[split]
                + deepcrack_train_parts[split]
                + wood_crack_parts[split]
            )
            no_crack_images = (
                concrete_no_crack_parts[split] + wood_no_crack_parts[split]
            )
            balanced_count = min(len(crack_images), len(no_crack_images))
            if balanced_count == 0:
                raise ValueError(f'No balanced {split} images could be prepared')

            crack_images = self.random.sample(crack_images, balanced_count)
            no_crack_images = self.random.sample(no_crack_images, balanced_count)
            self._copy_images(
                crack_images,
                self.config.DATASET_ROOT / split / 'crack',
                f'{split}-crack',
            )
            self._copy_images(
                no_crack_images,
                self.config.DATASET_ROOT / split / 'no_crack',
                f'{split}-no-crack',
            )
            logger.info(
                f'Balanced {split} split: {balanced_count} crack and '
                f'{balanced_count} no-crack images'
            )

        material_test_images = {
            'no_crack': (
                concrete_no_crack_parts['test'] + wood_no_crack_parts['test']
            ),
            'concrete_crack': (
                concrete_crack_parts['test'] + deepcrack_test
            ),
            'wood_crack': wood_crack_parts['test'],
        }
        for category, images in material_test_images.items():
            if not images:
                raise ValueError(f'No held-out images found for material category {category}')
            self._copy_images(
                images,
                self.config.MATERIAL_EVAL_PATH / 'test' / category,
                f'test-{category}',
            )
            logger.info(f'Material holdout {category}: {len(images)} images')

        material_validation_images = {
            'no_crack': (
                concrete_no_crack_parts['val'] + wood_no_crack_parts['val']
            ),
            'concrete_crack': (
                concrete_crack_parts['val'] + deepcrack_train_parts['val']
            ),
            'wood_crack': wood_crack_parts['val'],
        }
        for category, images in material_validation_images.items():
            if not images:
                raise ValueError(f'No material validation images found for {category}')
            self._copy_images(
                images,
                self.config.MATERIAL_EVAL_PATH / 'validation' / category,
                f'validation-{category}',
            )
            logger.info(f'Material validation {category}: {len(images)} images')

        logger.info('YOLO training set and material evaluation set created.')

    def _ensure_output_is_empty(self, output_path):
        output_path = Path(output_path)
        if output_path.exists() and any(
            path.is_file() for path in output_path.rglob('*')
        ):
            raise FileExistsError(
                f'Refusing to overwrite existing dataset files in {output_path}'
            )

    def _ensure_datasets(self):
        """Ensure all source datasets are downloaded."""
        from src.data_preparation.deepcrack_downloader import DeepCrackDownloader
        from src.data_preparation.sdnet_downloader import SDNETDownloader
        from src.data_preparation.wood_crack_downloader import WoodCrackDownloader

        DeepCrackDownloader(self.config.DEEPCRACK_PATH).ensure_downloaded()
        SDNETDownloader(self.config.SDNET_PATH).ensure_downloaded()
        WoodCrackDownloader(self.config.WOOD_PATH).ensure_downloaded()

    def _collect_sdnet_images(self, label):
        images = []
        for category in ('Decks', 'Pavements', 'Walls'):
            directory = self.config.SDNET_PATH / category / label
            category_images = self._get_images_from_dir(directory)
            images.extend(category_images)
            logger.info(f'  SDNET {category}/{label}: {len(category_images)} images')
        return images

    def _collect_wood_images(self):
        image_paths = self._get_images_from_dir(self.config.WOOD_PATH)
        annotation_paths = {
            path.stem: path for path in self.config.WOOD_PATH.rglob('*.txt')
        }
        if not image_paths or not annotation_paths:
            return [], []

        crack_images = []
        no_crack_images = []
        for image_path in image_paths:
            annotation_path = annotation_paths.get(image_path.stem)
            if annotation_path is None:
                raise ValueError(f'Missing wood annotation for {image_path.name}')

            class_ids = set()
            for line in annotation_path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                try:
                    class_id = int(fields[0])
                except (IndexError, ValueError) as error:
                    raise ValueError(f'Invalid YOLO annotation in {annotation_path}') from error
                if class_id < 0 or class_id >= len(WOOD_CLASS_NAMES):
                    raise ValueError(f'Unknown wood class id {class_id} in {annotation_path}')
                class_ids.add(class_id)

            if class_ids & WOOD_CRACK_CLASS_IDS:
                crack_images.append(image_path)
            else:
                no_crack_images.append(image_path)

        return crack_images, no_crack_images

    def _split_source(self, image_paths, reserve_test=True):
        image_paths = sorted(set(Path(path) for path in image_paths))
        self.random.shuffle(image_paths)

        test_count = 0
        if reserve_test and len(image_paths) >= 3:
            test_count = max(1, int(round(len(image_paths) * self.config.TEST_SPLIT)))
            test_count = min(test_count, len(image_paths) - 2)

        test_images = image_paths[:test_count]
        train_val_images = image_paths[test_count:]
        train_val_ratio = self.config.TRAIN_SPLIT / (
            self.config.TRAIN_SPLIT + self.config.VAL_SPLIT
        )
        split_index = int(len(train_val_images) * train_val_ratio)
        return {
            'train': train_val_images[:split_index],
            'val': train_val_images[split_index:],
            'test': test_images,
        }

    def _get_images_from_dir(self, directory):
        directory = Path(directory)
        if not directory.exists():
            return []
        return sorted(
            path
            for path in directory.rglob('*')
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _copy_images(self, image_paths, destination, description):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        for image_path in tqdm(image_paths, desc=description, leave=False):
            image_path = Path(image_path)
            digest = hashlib.sha1(str(image_path.resolve()).encode()).hexdigest()[:10]
            destination_path = destination / (
                f'{image_path.stem}_{digest}{image_path.suffix.lower()}'
            )
            if not destination_path.exists():
                shutil.copy2(image_path, destination_path)

    def _split_and_copy(self, image_paths, class_name):
        """Backward-compatible helper for the original train/validation split."""
        logger.info(f'Processing class: {class_name}')

        image_paths = list(image_paths)
        self.random.shuffle(image_paths)
        split_idx = int(len(image_paths) * self.config.TRAIN_SPLIT)
        train_images = image_paths[:split_idx]
        val_images = image_paths[split_idx:]

        for split, images in (('train', train_images), ('val', val_images)):
            self._copy_images(
                images,
                self.config.DATASET_ROOT / split / class_name,
                f'{split} {class_name}',
            )

    def get_dataset_info(self):
        logger.info('\n=== YOLO Dataset Info ===')
        counts = {}
        for split in ('train', 'val'):
            counts[split] = {}
            for class_name in ('crack', 'no_crack'):
                class_dir = self.config.DATASET_ROOT / split / class_name
                counts[split][class_name] = sum(
                    1 for path in class_dir.iterdir() if path.is_file()
                ) if class_dir.exists() else 0
            logger.info(
                f'{split.title()} set: {counts[split]["crack"]} crack, '
                f'{counts[split]["no_crack"]} no-crack'
            )

        material_splits = {}
        for split in ('validation', 'test'):
            material_splits[split] = {}
            for category in ('no_crack', 'concrete_crack', 'wood_crack'):
                category_dir = self.config.MATERIAL_EVAL_PATH / split / category
                material_splits[split][category] = sum(
                    1 for path in category_dir.iterdir() if path.is_file()
                ) if category_dir.exists() else 0
                logger.info(
                    f'Material {split} {category}: '
                    f'{material_splits[split][category]} images'
                )

        total = sum(sum(split.values()) for split in counts.values())
        logger.info(f'Total YOLO train/validation images: {total}')
        return {
            'train': counts['train'],
            'val': counts['val'],
            'material_validation': material_splits['validation'],
            'material_test': material_splits['test'],
            'total': total,
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Build YOLO classification dataset')
    parser.add_argument(
        '--skip-download', action='store_true', help='Skip automatic dataset download'
    )
    args = parser.parse_args()

    config = Config()
    converter = DatasetConverter(config=config, auto_download=not args.skip_download)
    converter.build_yolo_dataset()
    converter.get_dataset_info()


if __name__ == '__main__':
    try:
        main()
    finally:
        shutdown_logging()
