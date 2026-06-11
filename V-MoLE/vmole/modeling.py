from __future__ import annotations

from pathlib import Path

import timm
from torch import nn

from .patch import (
    mark_only_vmole_as_trainable,
    parse_block_spec,
    replace_ffn_linear_with_vmole,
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


def build_vit_vmole(
    num_classes: int,
    vit_size: str = "base",
    model_name: str | None = None,
    vit_npz: str | None = None,
    pretrained_num_classes: int = 21843,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: str | set[int] | None = None,
    rank: int = 8,
    lora_alpha: int = 16,
    num_experts: int = 4,
    dropout: float = 0.05,
    router_input_detach: bool = False,
    expert_capacity_coef: float = 1.5,
    freeze_base: bool = True,
    train_head: bool = True,
    train_norm: bool = False,
) -> tuple[nn.Module, list[str]]:
    """
    timm ViT를 만들고 FFN layer에 V-MoLE adapter를 붙입니다.

    ImageNet-21k head 크기로 먼저 만든 뒤 npz를 로드하고,
    그 다음 downstream class 수에 맞게 classifier를 교체합니다.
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

    if isinstance(target_blocks, str) or target_blocks is None:
        parsed_blocks = parse_block_spec(target_blocks)
    else:
        parsed_blocks = set(target_blocks)

    replaced = replace_ffn_linear_with_vmole(
        model=model,
        target_layers=target_layers,
        target_blocks=parsed_blocks,
        rank=rank,
        lora_alpha=lora_alpha,
        num_experts=num_experts,
        dropout=dropout,
        router_input_detach=router_input_detach,
        expert_capacity_coef=expert_capacity_coef,
    )

    if freeze_base:
        mark_only_vmole_as_trainable(
            model,
            train_head=train_head,
            train_norm=train_norm,
        )

    return model, replaced
