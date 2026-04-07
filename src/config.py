from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 999


CLASS_NAMES = ["ai", "real"]
