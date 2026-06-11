from __future__ import annotations

from pathlib import Path

import timm
from torch import nn

from .patch import (
    assert_lora_trainable_policy,
    mark_only_lora_as_trainable,
    parse_block_spec,
    replace_linear_with_lora,
)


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


def build_lora_vit_classifier(
    num_classes: int,
    vit_size: str = "base",
    model_name: str | None = None,
    vit_npz: str | None = None,
    pretrained_num_classes: int = 21843,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: str | set[int] | None = None,
    rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    train_head: bool = True,
    train_norm: bool = False,
) -> nn.Module:
    """
    timm ViT classifier를 만들고 Google ImageNet-21k npz를 로드한 뒤 LoRA를 삽입합니다.

    먼저 ImageNet-21k head 크기로 checkpoint를 로드하고, downstream class 수에 맞게
    classifier head를 교체한 뒤, 지정한 FFN Linear에 단일 LoRA adapter를 붙입니다.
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

    if isinstance(target_blocks, str):
        parsed_blocks = parse_block_spec(target_blocks)
    else:
        parsed_blocks = target_blocks

    replaced_layers = replace_linear_with_lora(
        model=model,
        target_layers=target_layers,
        target_blocks=parsed_blocks,
        rank=rank,
        lora_alpha=lora_alpha,
        dropout=lora_dropout,
    )
    if not replaced_layers:
        raise RuntimeError(
            f"LoRA를 삽입할 layer를 찾지 못했습니다. target_layers={target_layers}, "
            f"target_blocks={target_blocks}"
        )

    mark_only_lora_as_trainable(
        model=model,
        train_head=train_head,
        train_norm=train_norm,
    )
    assert_lora_trainable_policy(model)

    # 학습 스크립트가 summary에 저장할 수 있도록 삽입된 layer 이름을 붙여둡니다.
    model.lora_replaced_layers = replaced_layers

    return model


def build_vit_classifier(*args, **kwargs) -> nn.Module:
    """기존 이름으로 호출해도 LoRA ViT를 만들 수 있게 둔 호환 wrapper입니다."""
    return build_lora_vit_classifier(*args, **kwargs)
