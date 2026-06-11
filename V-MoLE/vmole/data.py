from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


DTD_DEFAULT_ROOT = "/home/xyzysh/work/data/dtd"
VTAB1K_DEFAULT_ROOT = "/home/xyzysh/work/data/VTAB-1k/vtab-1k"


# ############## DTD 데이터셋 코드 시작 ##############


def resolve_dtd_root(data_root: str | Path) -> Path:
    """DTD root가 /dtd 또는 /dtd/dtd 어느 쪽으로 들어와도 표준 위치를 찾습니다."""
    root = Path(data_root).expanduser().resolve()
    candidates = [root, root / "dtd"]

    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "labels").is_dir():
            return candidate

    raise FileNotFoundError(f"DTD images/labels를 찾을 수 없습니다: {candidates}")


def resolve_vtab1k_dtd_root(data_root: str | Path) -> Path:
    """VTAB-1k root 또는 VTAB-1k/dtd root 어느 쪽으로 들어와도 DTD 위치를 찾습니다."""
    root = Path(data_root).expanduser().resolve()
    candidates = [
        root,
        root / "dtd",
        root / "vtab-1k" / "dtd",
    ]

    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "train800.txt").is_file():
            return candidate

    raise FileNotFoundError(f"VTAB-1k DTD images/split 파일을 찾을 수 없습니다: {candidates}")


def build_dtd_transforms(
    image_size: int = 224,
    mean_std: str = "google",
) -> tuple[transforms.Compose, transforms.Compose]:
    """DTD 학습/평가 transform을 만듭니다."""
    if mean_std == "imagenet":
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    elif mean_std == "google":
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    else:
        raise ValueError(f"지원하지 않는 mean_std입니다: {mean_std}")

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.6, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return train_tf, eval_tf


class DTDSplitDataset(Dataset):
    """DTD 공식 labels/{train,val,test}{1..10}.txt를 읽는 dataset입니다."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        split_id: int = 1,
        transform=None,
    ) -> None:
        self.dtd_root = resolve_dtd_root(data_root)
        self.image_root = self.dtd_root / "images"
        self.labels_root = self.dtd_root / "labels"
        self.split = split
        self.split_id = int(split_id)
        self.transform = transform

        self.classes = sorted(path.name for path in self.image_root.iterdir() if path.is_dir())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples = self._load_samples(split)

    def _read_split_file(self, name: str) -> list[tuple[Path, int]]:
        label_path = self.labels_root / f"{name}{self.split_id}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"DTD split 파일을 찾을 수 없습니다: {label_path}")

        samples: list[tuple[Path, int]] = []
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            rel_path = raw_line.strip()
            if not rel_path:
                continue

            class_name = rel_path.split("/", maxsplit=1)[0]
            if class_name not in self.class_to_idx:
                raise KeyError(f"알 수 없는 DTD class입니다: {class_name}")

            image_path = self.image_root / rel_path
            if not image_path.is_file():
                raise FileNotFoundError(f"DTD 이미지를 찾을 수 없습니다: {image_path}")

            samples.append((image_path, self.class_to_idx[class_name]))

        return samples

    def _load_samples(self, split: str) -> list[tuple[Path, int]]:
        if split == "trainval":
            return self._read_split_file("train") + self._read_split_file("val")
        if split in {"train", "val", "test"}:
            return self._read_split_file(split)
        raise ValueError(f"지원하지 않는 DTD split입니다: {split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, target = self.samples[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, target


class VTAB1KDTDDataset(Dataset):
    """VTAB-1k DTD의 train800/val200/test split 파일을 읽는 dataset입니다."""

    SPLIT_FILES = {
        "train": "train800.txt",
        "val": "val200.txt",
        "trainval": "train800val200.txt",
        "test": "test.txt",
        "train800": "train800.txt",
        "val200": "val200.txt",
        "train800val200": "train800val200.txt",
    }

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        transform=None,
    ) -> None:
        self.dtd_root = resolve_vtab1k_dtd_root(data_root)
        self.split = split
        self.transform = transform
        self.samples = self._read_split_file(split)

        # VTAB-1k mirror는 class 이름 대신 정수 label만 제공하므로 label id 기준 class를 만듭니다.
        max_label = max(target for _, target in self.samples)
        self.classes = [f"class_{idx:02d}" for idx in range(max_label + 1)]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

    def _read_split_file(self, split: str) -> list[tuple[Path, int]]:
        split_file = self.SPLIT_FILES.get(split)
        if split_file is None:
            raise ValueError(f"지원하지 않는 VTAB-1k DTD split입니다: {split}")

        label_path = self.dtd_root / split_file
        if not label_path.is_file():
            raise FileNotFoundError(f"VTAB-1k DTD split 파일을 찾을 수 없습니다: {label_path}")

        samples: list[tuple[Path, int]] = []
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue

            rel_path, label_text = line.split()
            image_path = self.dtd_root / rel_path
            if not image_path.is_file():
                raise FileNotFoundError(f"VTAB-1k DTD 이미지를 찾을 수 없습니다: {image_path}")

            samples.append((image_path, int(label_text)))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, target = self.samples[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, target


def build_dtd_dataloaders(
    data_root: str | Path = DTD_DEFAULT_ROOT,
    split_id: int = 1,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    mean_std: str = "google",
    train_split: str = "train",
    dataset_protocol: str = "official",
) -> dict:
    """DTD train/val/test dataloader와 class 정보를 반환합니다."""
    train_tf, eval_tf = build_dtd_transforms(image_size=image_size, mean_std=mean_std)

    if dataset_protocol == "official":
        train_set = DTDSplitDataset(
            data_root=data_root,
            split=train_split,
            split_id=split_id,
            transform=train_tf,
        )
        val_set = DTDSplitDataset(
            data_root=data_root,
            split="val",
            split_id=split_id,
            transform=eval_tf,
        )
        test_set = DTDSplitDataset(
            data_root=data_root,
            split="test",
            split_id=split_id,
            transform=eval_tf,
        )
    elif dataset_protocol == "vtab1k":
        train_set = VTAB1KDTDDataset(
            data_root=data_root,
            split=train_split,
            transform=train_tf,
        )
        val_set = VTAB1KDTDDataset(
            data_root=data_root,
            split="val",
            transform=eval_tf,
        )
        test_set = VTAB1KDTDDataset(
            data_root=data_root,
            split="test",
            transform=eval_tf,
        )
    else:
        raise ValueError(f"지원하지 않는 DTD protocol입니다: {dataset_protocol}")

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }

    return {
        "train": DataLoader(train_set, shuffle=True, drop_last=False, **loader_kwargs),
        "val": DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs),
        "test": DataLoader(test_set, shuffle=False, drop_last=False, **loader_kwargs),
        "classes": train_set.classes,
        "class_to_idx": train_set.class_to_idx,
        "num_classes": len(train_set.classes),
        "sizes": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
    }


# ############## DTD 데이터셋 코드 끝 ##############
