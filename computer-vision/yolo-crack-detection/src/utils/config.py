from pathlib import Path

import yaml

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class Config:
    def __init__(self, config_path=None):
        self.PROJECT_PATH = Path(__file__).resolve().parents[2]

        if config_path is None:
            config_path = self.PROJECT_PATH / 'configs' / 'train_config.yaml'

        if isinstance(config_path, str):
            config_path = Path(config_path)

        self.config_path = config_path
        self.config_dict = {}

        if config_path.exists():
            with config_path.open('r', encoding='utf-8') as file:
                self.config_dict = yaml.safe_load(file) or {}
        else:
            logger.warning(f'Config not found at {config_path}, using defaults')

        self._load_from_dict()

    def _load_from_dict(self):
        cfg = self.config_dict

        project = cfg.get('project', {})
        self.PROJECT_NAME = project.get('name', 'yolo_crack_detection')

        paths = cfg.get('paths', {})
        self.RAW_VIDEOS_PATH = self._resolve_path(paths.get('raw_videos', 'data/raw'))
        self.GENERATED_VIDEOS_PATH = self._resolve_path(
            paths.get('generated_videos', 'data/videos')
        )
        self.DATASET_ROOT = self._resolve_path(paths.get('dataset_root', 'data/dataset'))
        self.DEEPCRACK_PATH = self._resolve_path(paths.get('deepcrack', 'data/external/deepcrack'))
        self.SDNET_PATH = self._resolve_path(paths.get('sdnet', 'data/external/sdnet2018'))
        self.WOOD_PATH = self._resolve_path(paths.get('wood_crack', 'data/external/wood_crack'))
        self.MATERIAL_EVAL_PATH = self._resolve_path(
            paths.get('material_eval', 'data/material_eval')
        )
        self.OUTPUTS_PATH = self._resolve_path(paths.get('outputs', 'outputs'))
        self.PRETRAINED_MODELS_PATH = self._resolve_path(
            paths.get('pretrained_models', 'src/models/pretrained')
        )

        video = cfg.get('video', {})
        self.VIDEO_FPS = video.get('fps', 10)
        self.VIDEO_WIDTH = video.get('width', 640)
        self.VIDEO_HEIGHT = video.get('height', 480)
        self.VIDEO_CODEC = video.get('codec', 'mp4v')

        dataset = cfg.get('dataset', {})
        self.TRAIN_SPLIT = dataset.get('train_split', 0.8)
        self.VAL_SPLIT = dataset.get('val_split', 0.2)
        self.TEST_SPLIT = dataset.get('test_split', 0.2)
        self.RANDOM_SEED = dataset.get('random_seed', 42)
        self.CLASS_NAMES = dataset.get('class_names', ['no_crack', 'crack'])
        if len(self.CLASS_NAMES) != 2:
            raise ValueError('Exactly two class names are required for binary classification')
        if not 0 < self.TRAIN_SPLIT < 1:
            raise ValueError('train_split must be between 0 and 1')
        if not 0 < self.VAL_SPLIT < 1:
            raise ValueError('val_split must be between 0 and 1')
        if not 0 < self.TEST_SPLIT < 1:
            raise ValueError('test_split must be between 0 and 1')

        training = cfg.get('training', {})
        self.DEVICE = training.get('device', 'cuda:0')
        self.EPOCHS = training.get('epochs', 50)
        self.BATCH_SIZE = training.get('batch_size', 32)
        self.IMGSZ = training.get('imgsz', 640)
        self.LR = training.get('learning_rate', 0.001)
        self.PATIENCE = training.get('patience', 10)
        self.NUM_WORKERS = training.get('workers', 4)
        self.TASK = training.get('task', 'classify')
        self.MODEL_NAME = training.get('model', 'yolo11n-cls')

        inference = cfg.get('inference', {})
        self.CONF_THRESHOLD = inference.get('confidence_threshold', 0.5)
        self.IOU_THRESHOLD = inference.get('iou_threshold', 0.5)
        self.DRAW_CONFIDENT = inference.get('draw_confident', True)
        self.OUTPUT_VIDEO_FPS = inference.get('output_video_fps', 20)
        self.PIXELS_TO_MM_SCALE = inference.get('pixels_to_mm_scale', None)

        mechanics = cfg.get('mechanics', {})
        self.MIN_SUBSTRATE_ENTROPY = mechanics.get('min_substrate_entropy', 3.0)
        self.MIN_GABOR_ENERGY = mechanics.get('min_gabor_energy', 0.005)
        self.MAX_DIRECTIONAL_ANISOTROPY = mechanics.get(
            'max_directional_anisotropy', 0.3
        )
        if self.MIN_SUBSTRATE_ENTROPY < 0:
            raise ValueError('min_substrate_entropy must be non-negative')
        if self.MIN_GABOR_ENERGY < 0:
            raise ValueError('min_gabor_energy must be non-negative')
        if not 0 <= self.MAX_DIRECTIONAL_ANISOTROPY <= 1:
            raise ValueError('max_directional_anisotropy must be between 0 and 1')

    def _resolve_path(self, path_str):
        path = Path(path_str)
        if path.is_absolute():
            return path
        return self.PROJECT_PATH / path

    def create_directories(self):
        dirs = [
            self.RAW_VIDEOS_PATH,
            self.GENERATED_VIDEOS_PATH,
            self.DATASET_ROOT,
            self.OUTPUTS_PATH,
            self.DATASET_ROOT / 'train' / 'crack',
            self.DATASET_ROOT / 'train' / 'no_crack',
            self.DATASET_ROOT / 'val' / 'crack',
            self.DATASET_ROOT / 'val' / 'no_crack',
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f'Created/checked directory: {directory}')

    def __repr__(self):
        return f'<Config: {self.PROJECT_NAME}>'
