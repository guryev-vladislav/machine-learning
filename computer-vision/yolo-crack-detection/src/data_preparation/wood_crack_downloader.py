"""Wood surface defects dataset downloader from Kaggle."""

import sys
from pathlib import Path

# Add project root to PYTHONPATH for standalone execution
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import kagglehub

from src.data_preparation.data_downloader import DataDownloader
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

WOOD_KAGGLE_ID = "nomihsa965/large-scale-image-dataset-of-wood-surface-defects"


class WoodCrackDownloader(DataDownloader):
    """Download wood surface defects dataset from Kaggle."""

    def __init__(self, download_path: Path):
        self._download_path = download_path

    @property
    def dataset_name(self) -> str:
        return "wood_crack"

    @property
    def download_path(self) -> Path:
        return self._download_path

    def download(self) -> Path:
        """Download wood defects dataset from Kaggle.

        Returns:
            Path to the downloaded dataset.
        """
        kaggle_path = kagglehub.dataset_download(WOOD_KAGGLE_ID)
        kaggle_path = Path(kaggle_path)
        self._download_path.mkdir(parents=True, exist_ok=True)
        self._organize_wood(kaggle_path)
        logger.info(f"Wood defects dataset downloaded to {self._download_path}")
        return self._download_path

    def _organize_wood(self, kaggle_path: Path):
        """Copy the dataset tree and summarize its images and annotations."""
        import shutil

        copied = 0
        image_count = 0
        annotation_count = 0
        for item in kaggle_path.rglob("*"):
            if not item.is_file():
                continue
            relative_path = item.relative_to(kaggle_path)
            destination = self._download_path / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(item, destination)
                copied += 1
            if item.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
                image_count += 1
            elif item.suffix.lower() == '.txt':
                annotation_count += 1

        logger.info(
            f'Copied {copied} new wood dataset files; source has {image_count} images '
            f'and {annotation_count} annotations'
        )

    def _has_files(self) -> bool:
        """Check that the wood images and their YOLO annotations are present."""
        if not self._download_path.exists():
            return False
        image_present = any(
            path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
            for path in self._download_path.rglob('*')
        )
        annotation_present = any(
            path.is_file() and path.suffix.lower() == '.txt'
            for path in self._download_path.rglob('*')
        )
        return image_present and annotation_present


if __name__ == '__main__':
    from src.utils.logging_setup import shutdown_logging

    download_path = Path(__file__).resolve().parents[2] / 'data' / 'external' / 'wood_crack'
    downloader = WoodCrackDownloader(download_path)
    downloader.ensure_downloaded()
    shutdown_logging()
