from __future__ import annotations

from pathlib import Path

import timm
from torch import nn


VIT_MODEL_NAMES = {
    "base": "vit_base_patch16_224",
    "large": "vit_large_patch16_224",
}

VIT_NPZ_PATHS = {
    "base": "/home/xyzysh/work/ACCV/pretest/checkpoints/vit_imagenet21k/ViT-B_16.npz",
    "large": "/home/xyzysh/work/ACCV/pretest/checkpoints/vit_imagenet21k/ViT-L_16.npz",
}


def resolve_vit_name(vit_size: str, model_name: str | None = None) -> str:
    """vit_size와 직접 지정 model_name 중 사용할 timm 모델 이름을 결정합니다."""
    if model_name:
        return model_name

    key = vit_size.lower()
    if key not in VIT_MODEL_NAMES:
        raise ValueError(f"지원하지 않는 vit_size입니다: {vit_size}")
    return VIT_MODEL_NAMES[key]


def resolve_vit_npz(vit_size: str, vit_npz: str | None = None) -> str:
    """vit_size에 맞는 Google ViT npz 경로를 결정합니다."""
    if vit_npz:
        return vit_npz

    key = vit_size.lower()
    if key not in VIT_NPZ_PATHS:
        raise ValueError(f"지원하지 않는 vit_size입니다: {vit_size}")
    return VIT_NPZ_PATHS[key]


def load_google_vit_npz(model: nn.Module, npz_path: str) -> None:
    """timm의 Google npz loader를 사용해 ViT checkpoint를 로드합니다."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"ViT npz checkpoint를 찾을 수 없습니다: {path}")

    try:
        from timm.models.vision_transformer import _load_weights

        _load_weights(model, str(path))
    except Exception:
        if hasattr(model, "load_pretrained"):
            model.load_pretrained(str(path))
        else:
            raise


def build_vit_classifier(
    num_classes: int,
    vit_size: str = "base",
    model_name: str | None = None,
    vit_npz: str | None = None,
    pretrained_num_classes: int = 21843,
) -> nn.Module:
    """
    timm ViT classifier를 만들고 Google ImageNet-21k npz를 로드합니다.

    V-MoLE와 같은 방식으로 먼저 ImageNet-21k head 크기로 checkpoint를 로드한 뒤,
    DTD class 수에 맞게 classifier head를 교체합니다.
    """
    resolved_model_name = resolve_vit_name(vit_size, model_name)
    resolved_npz = resolve_vit_npz(vit_size, vit_npz)

    model = timm.create_model(
        resolved_model_name,
        pretrained=False,
        num_classes=pretrained_num_classes,
    )
    load_google_vit_npz(model, resolved_npz)

    if hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes)
    else:
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    # VanilaViT baseline은 전체 ViT를 fine-tuning하므로 모든 parameter를 켭니다.
    for param in model.parameters():
        param.requires_grad = True

    return model
