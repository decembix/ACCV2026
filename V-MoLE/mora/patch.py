from __future__ import annotations

import re
from collections.abc import Iterable

import torch
from torch import nn

from .layers import MicroLoraLinear


# timm ViT의 FFN module 이름에서 block 번호를 추출하기 위한 정규식입니다.
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def parse_block_spec(spec: str | None) -> set[int] | None:
    """CLI block 지정 문자열을 set으로 바꿉니다. None/all은 모든 block을 의미합니다."""
    if spec is None:
        return None
    spec = spec.strip()
    if not spec or spec.lower() == "all":
        return None
    return {int(item.strip()) for item in spec.split(",") if item.strip()}


def _get_parent_module(root: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    """점으로 연결된 module 이름에서 부모 module과 child 이름을 찾습니다."""
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _set_child_module(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    """부모 module의 child를 새 module로 교체합니다."""
    if isinstance(parent, (nn.Sequential, nn.ModuleList)) and child_name.isdigit():
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def _module_block_index(name: str) -> int | None:
    """module 이름에서 ViT block 번호를 읽습니다."""
    match = _BLOCK_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def _matches_target_layer(name: str, target_layers: Iterable[str]) -> bool:
    """module 이름이 target FFN layer에 해당하는지 확인합니다."""
    return any(name.endswith(layer) or layer in name for layer in target_layers)


def replace_ffn_linear_with_mora(
    model: nn.Module,
    target_layers: list[str] | tuple[str, ...] = ("mlp.fc1", "mlp.fc2"),
    target_blocks: set[int] | None = None,
    rank: int = 4,
    lora_alpha: int = 8,
    num_experts: int = 8,
    dropout: float = 0.0,
    router_input_detach: bool = False,
    expert_capacity_coef: float = 1.25,
    use_router_beta_prior: bool = False,
) -> list[str]:
    """timm ViT FFN Linear를 MicroLoraLinear로 교체합니다."""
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
        wrapped = MicroLoraLinear(
            base_layer=module,
            rank=rank,
            lora_alpha=lora_alpha,
            num_experts=num_experts,
            dropout=dropout,
            router_input_detach=router_input_detach,
            expert_capacity_coef=expert_capacity_coef,
            use_router_beta_prior=use_router_beta_prior,
        )
        _set_child_module(parent, child_name, wrapped)

    return [name for name, _ in to_replace]


def mark_only_mora_as_trainable(
    model: nn.Module,
    train_head: bool = True,
    train_norm: bool = False,
    train_merge_beta: bool = False,
) -> None:
    """1단계 학습에서 Micro-LoRA A/B/router와 선택적 beta prior, head만 학습 대상으로 켭니다."""
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if not isinstance(module, MicroLoraLinear):
            continue
        module.set_forward_mode("router")
        module.lora_A.requires_grad = True
        module.lora_B.requires_grad = True
        module.merge_logits.requires_grad = bool(train_merge_beta)
        module.merge_gamma.requires_grad = False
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


def assert_mora_trainable_policy(
    model: nn.Module,
    train_merge_beta: bool = False,
) -> None:
    """기존 FFN은 고정되고 Micro-LoRA A/B/router와 선택적 beta만 켜졌는지 확인합니다."""
    for name, module in model.named_modules():
        if not isinstance(module, MicroLoraLinear):
            continue

        for param_name, param in module.base.named_parameters():
            if param.requires_grad:
                raise RuntimeError(f"{name}.base.{param_name}가 학습 대상으로 켜져 있습니다.")
        if not module.lora_A.requires_grad:
            raise RuntimeError(f"{name}.lora_A가 학습 대상으로 켜져 있지 않습니다.")
        if not module.lora_B.requires_grad:
            raise RuntimeError(f"{name}.lora_B가 학습 대상으로 켜져 있지 않습니다.")
        for param_name, param in module.router.named_parameters():
            if not param.requires_grad:
                raise RuntimeError(f"{name}.router.{param_name}가 학습 대상으로 켜져 있지 않습니다.")
        if module.merge_logits.requires_grad != bool(train_merge_beta):
            raise RuntimeError(
                f"{name}.merge_logits의 requires_grad가 beta prior 학습 설정과 다릅니다."
            )
        if module.merge_gamma.requires_grad:
            raise RuntimeError(f"{name}.merge_gamma는 1단계 학습에서 꺼져 있어야 합니다.")


def prepare_learned_coeff_training(
    model: nn.Module,
    init_method: str = "running",
) -> dict:
    """
    2단계 learned_coeff 학습을 준비합니다.

    모든 parameter를 끄고, 각 Micro-LoRA layer의 beta logits와 gamma만 켭니다.
    """
    init_layers = []
    for param in model.parameters():
        param.requires_grad = False

    for name, module in model.named_modules():
        if not isinstance(module, MicroLoraLinear):
            continue
        if init_method == "running":
            summary = module.initialize_learned_merge_from_running()
        elif init_method == "beta_prior":
            summary = module.initialize_learned_merge_from_beta_prior()
        else:
            raise ValueError(f"지원하지 않는 learned_coeff 초기화 방법입니다: {init_method}")
        module.set_forward_mode("learned_coeff")
        module.merge_logits.requires_grad = True
        module.merge_gamma.requires_grad = True
        module.lora_A.requires_grad = False
        module.lora_B.requires_grad = False
        for param in module.router.parameters():
            param.requires_grad = False
        for param in module.base.parameters():
            param.requires_grad = False
        init_layers.append({"name": name, **summary})

    return {
        "init_method": init_method,
        "num_layers": len(init_layers),
        "init_layers": init_layers,
    }


def make_learned_coeff_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """beta/gamma parameter만 모아 learned_coeff 전용 optimizer를 만듭니다."""
    beta_params = []
    gamma_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".merge_logits"):
            beta_params.append(param)
        elif name.endswith(".merge_gamma"):
            gamma_params.append(param)

    groups = []
    if beta_params:
        groups.append({"params": beta_params, "lr": lr, "name": "merge_beta"})
    if gamma_params:
        groups.append({"params": gamma_params, "lr": lr, "name": "merge_gamma"})
    if not groups:
        raise RuntimeError("learned_coeff 학습 parameter가 없습니다.")
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def assert_learned_coeff_policy(model: nn.Module) -> None:
    """2단계에서 beta/gamma 외 parameter가 켜져 있지 않은지 확인합니다."""
    for name, param in model.named_parameters():
        should_train = name.endswith(".merge_logits") or name.endswith(".merge_gamma")
        if param.requires_grad != should_train:
            raise RuntimeError(f"{name}의 requires_grad={param.requires_grad}가 learned_coeff 정책과 다릅니다.")


def reset_mora_router_distributions(model: nn.Module) -> None:
    """모든 Micro-LoRA layer의 running gate 통계를 초기화합니다."""
    for module in model.modules():
        if isinstance(module, MicroLoraLinear):
            module.reset_router_distribution()


def mora_aux_losses(model: nn.Module) -> dict[str, torch.Tensor]:
    """마지막 forward에서 계산된 router 보조 loss를 평균냅니다."""
    balance_losses: list[torch.Tensor] = []
    entropy_losses: list[torch.Tensor] = []
    align_losses: list[torch.Tensor] = []
    residual_losses: list[torch.Tensor] = []
    device = next(model.parameters()).device

    for module in model.modules():
        if not isinstance(module, MicroLoraLinear):
            continue
        if (
            module.last_balance_loss is None
            or module.last_entropy_loss is None
            or module.last_merge_align_loss is None
            or module.last_router_residual_loss is None
        ):
            continue
        balance_losses.append(module.last_balance_loss)
        entropy_losses.append(module.last_entropy_loss)
        align_losses.append(module.last_merge_align_loss)
        residual_losses.append(module.last_router_residual_loss)

    zero = torch.zeros((), device=device)
    return {
        "balance": torch.stack(balance_losses).mean() if balance_losses else zero,
        "entropy": torch.stack(entropy_losses).mean() if entropy_losses else zero,
        "align": torch.stack(align_losses).mean() if align_losses else zero,
        "router_residual": torch.stack(residual_losses).mean() if residual_losses else zero,
    }


@torch.no_grad()
def mora_router_stats(model: nn.Module) -> dict[str, float]:
    """모든 Micro-LoRA layer의 평균 router/capacity 통계를 반환합니다."""
    mean_probs: list[torch.Tensor] = []
    top1_fracs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    align_losses: list[torch.Tensor] = []
    residual_losses: list[torch.Tensor] = []
    beta_probs: list[torch.Tensor] = []
    dropped_fracs: list[torch.Tensor] = []
    accepted_fracs: list[torch.Tensor] = []
    accept_fracs: list[torch.Tensor] = []
    capacities: list[float] = []

    for module in model.modules():
        if not isinstance(module, MicroLoraLinear):
            continue
        if module.last_mean_probs is None:
            continue
        mean_probs.append(module.last_mean_probs)
        top1_fracs.append(module.last_top1_frac)
        entropies.append(module.last_router_entropy)
        if module.last_merge_align_loss is not None:
            align_losses.append(module.last_merge_align_loss.detach())
        if module.last_router_residual_loss is not None:
            residual_losses.append(module.last_router_residual_loss.detach())
        if module.last_beta_probs is not None:
            beta_probs.append(module.last_beta_probs.detach())
        if module.last_capacity_dropped_frac is not None:
            dropped_fracs.append(module.last_capacity_dropped_frac)
        if module.last_capacity_accepted_frac is not None:
            accepted_fracs.append(module.last_capacity_accepted_frac)
        if module.last_capacity_accept_frac is not None:
            accept_fracs.append(module.last_capacity_accept_frac)
        if module.last_capacity is not None:
            capacities.append(float(module.last_capacity))

    if not mean_probs:
        return {}

    stats = {"router_entropy": float(torch.stack(entropies).mean().item())}
    probs = torch.stack(mean_probs).mean(dim=0)
    top1 = torch.stack(top1_fracs).mean(dim=0)

    if dropped_fracs:
        stats["capacity_dropped_frac"] = float(torch.stack(dropped_fracs).mean().item())
    if accepted_fracs:
        stats["capacity_accepted_frac"] = float(torch.stack(accepted_fracs).mean().item())
    if capacities:
        stats["capacity"] = float(sum(capacities) / float(len(capacities)))
    if align_losses:
        stats["merge_align_loss"] = float(torch.stack(align_losses).mean().item())
    if residual_losses:
        stats["router_residual_loss"] = float(torch.stack(residual_losses).mean().item())

    for idx, value in enumerate(probs):
        stats[f"prob_e{idx}"] = float(value.item())
    if beta_probs:
        betas = torch.stack(beta_probs).mean(dim=0)
        for idx, value in enumerate(betas):
            stats[f"beta_e{idx}"] = float(value.item())
    for idx, value in enumerate(top1):
        stats[f"top1_e{idx}"] = float(value.item())
    if accept_fracs:
        accepted = torch.stack(accept_fracs).mean(dim=0)
        for idx, value in enumerate(accepted):
            stats[f"accepted_e{idx}"] = float(value.item())

    return stats


@torch.no_grad()
def _weighted_lora_delta(
    module: MicroLoraLinear,
    weights: torch.Tensor,
) -> torch.Tensor:
    """expert별 작은 LoRA delta를 주어진 weight로 합쳐 FFN 크기의 dense delta를 만듭니다."""
    device = module.base.weight.device
    dtype = module.base.weight.dtype
    coeff = weights.to(device=device, dtype=dtype)
    return torch.einsum(
        "e,eor,eri->oi",
        coeff,
        module.lora_B.to(device=device, dtype=dtype),
        module.lora_A.to(device=device, dtype=dtype),
    )


@torch.no_grad()
def _make_merged_linear(
    module: MicroLoraLinear,
    weighted_delta: torch.Tensor,
) -> nn.Linear:
    """dense delta를 base FFN Linear에 더해 plain nn.Linear를 만듭니다."""
    base = module.base
    merged = nn.Linear(
        module.in_features,
        module.out_features,
        bias=base.bias is not None,
        device=base.weight.device,
        dtype=base.weight.dtype,
    )
    merged.weight.copy_(base.weight + module.scaling * weighted_delta)
    if base.bias is not None:
        merged.bias.copy_(base.bias)
    for param in merged.parameters():
        param.requires_grad = False
    return merged


@torch.no_grad()
def merge_mora_into_linear(
    model: nn.Module,
    merge_method: str = "learned_coeff",
) -> dict:
    """Micro-LoRA layer를 FFN과 같은 크기의 nn.Linear로 병합합니다."""
    if merge_method == "none":
        return {
            "merge_method": merge_method,
            "merged_layers": [],
            "num_merged_layers": 0,
            "num_mora_after_merge": sum(
                1 for module in model.modules() if isinstance(module, MicroLoraLinear)
            ),
        }

    if merge_method not in {"learned_coeff", "router_running"}:
        raise NotImplementedError(f"지원하지 않는 MoRA merge method입니다: {merge_method}")

    to_merge = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, MicroLoraLinear)
    ]
    merged_layers = []

    for name, module in to_merge:
        if merge_method == "learned_coeff":
            weights = module.learned_merge_weights()
            beta_probs = module.learned_merge_probs()
            extra = {
                "beta_probs": [float(value) for value in beta_probs.detach().cpu().tolist()],
                "gamma": float(module.merge_gamma.detach().cpu().item()),
            }
        else:
            weights = module.router_running_weights()
            extra = {}

        weighted_delta = _weighted_lora_delta(module, weights)
        merged_linear = _make_merged_linear(module, weighted_delta)
        parent, child_name = _get_parent_module(model, name)
        _set_child_module(parent, child_name, merged_linear)

        merged_layers.append(
            {
                "name": name,
                "expert_weights": [float(value) for value in weights.detach().cpu().tolist()],
                "expert_weight_sum": float(weights.detach().cpu().sum().item()),
                "rank": int(module.rank),
                "num_experts": int(module.num_experts),
                "lora_alpha": int(module.lora_alpha),
                "scaling": float(module.scaling),
                "expert_capacity_coef": float(module.expert_capacity_coef),
                **extra,
            }
        )

    return {
        "merge_method": merge_method,
        "merged_layers": merged_layers,
        "num_merged_layers": len(merged_layers),
        "num_mora_after_merge": sum(
            1 for module in model.modules() if isinstance(module, MicroLoraLinear)
        ),
    }
