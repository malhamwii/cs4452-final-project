from pathlib import Path

import torch
from PIL import Image, ImageFile, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Some web-sourced images are truncated; allow PIL to load them when possible.
ImageFile.LOAD_TRUNCATED_IMAGES = True


class AddGaussianNoise:
    def __init__(self, mean: float = 0.0, std: float = 0.05):
        self.mean = mean
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(tensor.size()) * self.std + self.mean
        return torch.clamp(tensor + noise, 0.0, 1.0)


class BlurImage:
    def __init__(self, radius: float = 1.0):
        self.radius = radius

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.filter(ImageFilter.GaussianBlur(radius=self.radius))


def get_class_distribution(root_dir: Path) -> dict:
    splits = ["train", "val", "test"]
    class_names = ["ai", "real"]
    counts = {split: {name: 0 for name in class_names} for split in splits}

    for split in splits:
        for class_name in class_names:
            class_dir = root_dir / split / class_name
            if class_dir.exists():
                file_count = sum(1 for p in class_dir.rglob("*") if p.is_file())
                counts[split][class_name] = file_count

    return counts


def build_transforms(image_size: int, split: str = "train"):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if split == "train":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_corruption_transform(image_size: int, corruption: str):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if corruption == "blur":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                BlurImage(radius=1.5),
                transforms.ToTensor(),
                normalize,
            ]
        )

    if corruption == "noise":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                AddGaussianNoise(std=0.08),
                normalize,
            ]
        )

    if corruption == "resize":
        return transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ]
        )

    raise ValueError(f"Unknown corruption: {corruption}")


def make_dataloader(
    root_dir: Path,
    split: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    corruption: str | None = None,
) -> DataLoader:
    def _is_valid_image(path: str) -> bool:
        try:
            with Image.open(path) as img:
                img.verify()
            return True
        except Exception:
            return False

    if corruption is None:
        transform = build_transforms(image_size=image_size, split=split)
    else:
        transform = build_corruption_transform(image_size=image_size, corruption=corruption)

    dataset = datasets.ImageFolder(
        root=root_dir / split,
        transform=transform,
        is_valid_file=_is_valid_image,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" and corruption is None),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
