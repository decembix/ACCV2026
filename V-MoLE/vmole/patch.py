from __future__ import annotations

import re
from collections.abc import Iterable

import torch
from torch import nn

from .layers import VMoleLinear


# timm ViT의 module 이름은 blocks.0.mlp.fc1처럼 block 번호를 포함합니다.
# 이 정규식은 target_blocks 옵션을 적용하기 위해 이름에서 block 번호만 꺼냅니다.
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def parse_block_spec(spec: str | None) -> set[int] | None:
    """
    CLI에서 받은 block 지정 문자열을 set으로 바꿉니다.

    예:
      - None, "", "all"이면 모든 block
      - "11"이면 마지막 block만
      - "0,1,11"이면 지정 block만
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
    """module 이름이 교체 대상 FFN layer 이름에 해당하는지 확인합니다."""
    return any(name.endswith(layer) or layer in name for layer in target_layers)


def replace_ffn_linear_with_vmole(
    model: nn.Module,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: set[int] | None = None,
    rank: int = 8,
    lora_alpha: int = 16,
    num_experts: int = 4,
    dropout: float = 0.0,
    router_input_detach: bool = False,
) -> list[str]:
    """
    ViT FFN Linear를 V-MoLE로 교체합니다.

    timm ViT의 FFN 이름은 보통 blocks.{i}.mlp.fc1/fc2입니다.
    target_blocks가 None이면 모든 block을 대상으로 삼습니다.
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

        # 기존 FFN Linear는 VMoleLinear.base 안에 보관되고, 그 weight/bias는 학습하지 않습니다.
        # 학습되는 것은 V-MoLE의 LoRA A/B와 router입니다.
        wrapped = VMoleLinear(
            base_layer=module,
            rank=rank,
            lora_alpha=lora_alpha,
            num_experts=num_experts,
            dropout=dropout,
            router_input_detach=router_input_detach,
        )
        _set_child_module(parent, child_name, wrapped)

    return [name for name, _ in to_replace]


def mark_only_vmole_as_trainable(
    model: nn.Module,
    train_head: bool = True,
    train_norm: bool = False,
) -> None:
    """backbone을 고정하고 V-MoLE, classifier head, 선택적 norm만 학습합니다."""
    # 먼저 모든 parameter를 끈 뒤, 명시적으로 허용한 parameter만 다시 켭니다.
    # 이 순서를 유지해야 기존 FFN Linear weight가 실수로 학습되는 일을 막을 수 있습니다.
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, VMoleLinear):
            module.lora_A.requires_grad = True
            module.lora_B.requires_grad = True

            for param in module.router.parameters():
                param.requires_grad = True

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


def assert_vmole_trainable_policy(model: nn.Module) -> None:
    """기존 FFN Linear는 고정되고 V-MoLE A/B/router만 켜졌는지 확인합니다."""
    for name, module in model.named_modules():
        if not isinstance(module, VMoleLinear):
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

        for param_name, param in module.router.named_parameters():
            if not param.requires_grad:
                raise RuntimeError(f"{name}.router.{param_name}가 학습 대상으로 켜져 있지 않습니다.")


def vmole_aux_losses(model: nn.Module) -> dict[str, torch.Tensor]:
    """마지막 forward에서 계산된 softmax 기반 보조 loss를 평균냅니다."""
    balance_losses: list[torch.Tensor] = []
    entropy_losses: list[torch.Tensor] = []
    device = next(model.parameters()).device

    for module in model.modules():
        if not isinstance(module, VMoleLinear):
            continue
        if module.last_balance_loss is None or module.last_entropy_loss is None:
            continue
        balance_losses.append(module.last_balance_loss)
        entropy_losses.append(module.last_entropy_loss)

    zero = torch.zeros((), device=device)
    return {
        "balance": torch.stack(balance_losses).mean() if balance_losses else zero,
        "entropy": torch.stack(entropy_losses).mean() if entropy_losses else zero,
    }


@torch.no_grad()
def vmole_router_stats(model: nn.Module) -> dict[str, float]:
    """모든 V-MoLE layer의 평균 router 통계를 반환합니다."""
    mean_probs: list[torch.Tensor] = []
    top1_fracs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []

    for module in model.modules():
        if not isinstance(module, VMoleLinear):
            continue
        if module.last_mean_probs is None:
            continue
        mean_probs.append(module.last_mean_probs)
        top1_fracs.append(module.last_top1_frac)
        entropies.append(module.last_router_entropy)

    if not mean_probs:
        return {}

    probs = torch.stack(mean_probs).mean(dim=0)
    top1 = torch.stack(top1_fracs).mean(dim=0)
    entropy = torch.stack(entropies).mean()

    stats = {"router_entropy": float(entropy.item())}

    for idx, value in enumerate(probs):
        stats[f"prob_e{idx}"] = float(value.item())

    for idx, value in enumerate(top1):
        stats[f"top1_e{idx}"] = float(value.item())

    return stats


@torch.no_grad()
def collect_sample_router_probs(model: nn.Module) -> torch.Tensor | None:
    """batch sample별 expert 확률을 layer 평균으로 수집합니다."""
    values: list[torch.Tensor] = []

    for module in model.modules():
        if isinstance(module, VMoleLinear) and module.last_sample_probs is not None:
            values.append(module.last_sample_probs)

    if not values:
        return None

    return torch.stack(values, dim=0).mean(dim=0)
