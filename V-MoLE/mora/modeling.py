from __future__ import annotations

import timm
from torch import nn

from vmole.modeling import (
    VIT_NPZ_PATHS,
    load_google_vit_npz,
    resolve_vit_name,
    resolve_vit_npz,
)

from .patch import (
    mark_only_mora_as_trainable,
    parse_block_spec,
    replace_ffn_linear_with_mora,
)


def build_vit_mora(
    num_classes: int,
    vit_size: str = "base",
    model_name: str | None = None,
    vit_npz: str | None = None,
    pretrained_num_classes: int = 21843,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: str | set[int] | None = None,
    rank: int = 4,
    lora_alpha: int = 8,
    num_experts: int = 8,
    dropout: float = 0.05,
    router_input_detach: bool = False,
    expert_capacity_coef: float = 1.25,
    use_router_beta_prior: bool = False,
    train_head: bool = True,
    train_norm: bool = False,
) -> tuple[nn.Module, list[str]]:
    """
    timm ViT를 만들고 FFN layer에 Micro-LoRA basis adapter를 삽입합니다.

    checkpoint 로딩 방식은 V-MoLE와 동일하게 유지해 baseline 차이를 줄입니다.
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

    replaced = replace_ffn_linear_with_mora(
        model=model,
        target_layers=target_layers,
        target_blocks=parsed_blocks,
        rank=rank,
        lora_alpha=lora_alpha,
        num_experts=num_experts,
        dropout=dropout,
        router_input_detach=router_input_detach,
        expert_capacity_coef=expert_capacity_coef,
        use_router_beta_prior=use_router_beta_prior,
    )
    mark_only_mora_as_trainable(
        model,
        train_head=train_head,
        train_norm=train_norm,
        train_merge_beta=use_router_beta_prior,
    )

    return model, replaced
