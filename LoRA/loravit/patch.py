from __future__ import annotations

import re
from collections.abc import Iterable

from torch import nn

from .layers import LoraLinear


# timm ViT module 이름은 blocks.0.mlp.fc1처럼 block 번호를 포함합니다.
# target_blocks 옵션을 처리하기 위해 이름에서 block 번호를 꺼냅니다.
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def parse_block_spec(spec: str | None) -> set[int] | None:
    """
    CLI에서 받은 block 지정 문자열을 set으로 바꿉니다.

    예:
      - None, "", "all"이면 모든 block
      - "6,7,8,9,10,11"이면 뒤 절반 block
      - "11"이면 마지막 block만
    """
    if spec is None:
        return None

    spec = spec.strip()
    if not spec or spec.lower() == "all":
        return None

    return {int(item.strip()) for item in spec.split(",") if item.strip()}


def _get_parent_module(root: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    """교체할 하위 module의 부모 module과 child 이름을 찾습니다."""
    parts = module_name.split(".")
    parent = root

    for part in parts[:-1]:
        parent = getattr(parent, part)

    return parent, parts[-1]


def _set_child_module(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    """부모 module 안의 기존 child를 새 module로 바꿉니다."""
    if isinstance(parent, (nn.Sequential, nn.ModuleList)) and child_name.isdigit():
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def _module_block_index(name: str) -> int | None:
    """module 이름에서 ViT block 번호를 추출합니다."""
    match = _BLOCK_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def _matches_target_layer(name: str, target_layers: Iterable[str]) -> bool:
    """module 이름이 LoRA 삽입 대상 layer인지 확인합니다."""
    return any(name.endswith(layer) or layer in name for layer in target_layers)


def replace_linear_with_lora(
    model: nn.Module,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: set[int] | None = None,
    rank: int = 8,
    lora_alpha: int = 16,
    dropout: float = 0.0,
) -> list[str]:
    """
    지정한 ViT Linear layer를 단일 LoRA adapter가 붙은 Linear로 교체합니다.

    target_blocks가 None이면 모든 transformer block에 LoRA를 붙입니다.
    """
    target_layers = tuple(layer for layer in target_layers if layer)
    to_replace: list[tuple[str, nn.Linear]] = []

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not _matches_target_layer(name, target_layers):
            continue

        block_idx = _module_block_index(name)
        if target_blocks is not None and block_idx not in target_blocks:
            continue

        to_replace.append((name, module))

    for name, module in to_replace:
        parent, child_name = _get_parent_module(model, name)
        wrapped = LoraLinear(
            base_layer=module,
            rank=rank,
            lora_alpha=lora_alpha,
            dropout=dropout,
        )
        _set_child_module(parent, child_name, wrapped)

    return [name for name, _ in to_replace]


def mark_only_lora_as_trainable(
    model: nn.Module,
    train_head: bool = True,
    train_norm: bool = False,
) -> None:
    """backbone을 고정하고 LoRA A/B, classifier head, 선택적 norm만 학습합니다."""
    # 모든 parameter를 먼저 끈 뒤 허용한 parameter만 켭니다.
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, LoraLinear):
            module.lora_A.requires_grad = True
            module.lora_B.requires_grad = True

            for param in module.base.parameters():
                param.requires_grad = False

    if train_head:
        for name, module in model.named_modules():
            if name == "head" or name.startswith("head."):
                for param in module.parameters():
                    param.requires_grad = True

    if train_norm:
        for module in model.modules():
            if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                for param in module.parameters():
                    param.requires_grad = True


def assert_lora_trainable_policy(model: nn.Module) -> None:
    """기존 FFN Linear는 고정되고 LoRA A/B만 켜졌는지 확인합니다."""
    for name, module in model.named_modules():
        if not isinstance(module, LoraLinear):
            continue

        for param_name, param in module.base.named_parameters():
            if param.requires_grad:
                raise RuntimeError(
                    f"{name}.base.{param_name}가 학습 대상으로 켜져 있습니다. "
                    "기존 FFN Linear는 반드시 고정되어야 합니다."
                )

        if not module.lora_A.requires_grad:
            raise RuntimeError(f"{name}.lora_A가 학습 대상으로 켜져 있지 않습니다.")
        if not module.lora_B.requires_grad:
            raise RuntimeError(f"{name}.lora_B가 학습 대상으로 켜져 있지 않습니다.")


def lora_layer_summary(model: nn.Module) -> list[dict]:
    """삽입된 LoRA layer의 이름과 크기 정보를 반환합니다."""
    layers: list[dict] = []

    for name, module in model.named_modules():
        if not isinstance(module, LoraLinear):
            continue
        layers.append(
            {
                "name": name,
                "in_features": module.in_features,
                "out_features": module.out_features,
                "rank": module.rank,
                "lora_alpha": module.lora_alpha,
                "scaling": module.scaling,
            }
        )

    return layers


def count_lora_layers(model: nn.Module) -> int:
    """모델 안의 LoRA layer 개수를 셉니다."""
    return sum(1 for module in model.modules() if isinstance(module, LoraLinear))
