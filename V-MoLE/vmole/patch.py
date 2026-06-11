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
    expert_capacity_coef: float = 1.5,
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
            expert_capacity_coef=expert_capacity_coef,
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


@torch.no_grad()
def _weighted_lora_delta(
    module: VMoleLinear,
    expert_probs: torch.Tensor,
) -> torch.Tensor:
    """expert별 LoRA delta를 주어진 expert 확률로 가중합합니다."""
    device = module.base.weight.device
    dtype = module.base.weight.dtype
    probs = expert_probs.to(device=device, dtype=dtype)
    lora_a = module.lora_A.to(device=device, dtype=dtype)
    lora_b = module.lora_B.to(device=device, dtype=dtype)

    return torch.einsum("e,eor,eri->oi", probs, lora_b, lora_a)


@torch.no_grad()
def _truncate_delta_with_svd(
    delta: torch.Tensor,
    svd_rank: int,
) -> tuple[torch.Tensor, dict]:
    """delta weight를 SVD로 분해한 뒤 지정 rank까지만 남겨 재구성합니다."""
    max_rank = min(delta.shape)
    kept_rank = max(1, min(int(svd_rank), int(max_rank)))

    # SVD는 fp32 이상에서 안정적이므로 계산만 float32로 올리고, 결과는 원래 dtype으로 되돌립니다.
    svd_dtype = torch.float32 if delta.dtype in {torch.float16, torch.bfloat16} else delta.dtype
    delta_for_svd = delta.to(dtype=svd_dtype)
    u, s, vh = torch.linalg.svd(delta_for_svd, full_matrices=False)
    truncated = (u[:, :kept_rank] * s[:kept_rank]) @ vh[:kept_rank, :]

    total_energy = torch.sum(s * s).clamp_min(1e-12)
    kept_energy = torch.sum(s[:kept_rank] * s[:kept_rank])
    summary = {
        "svd_rank": kept_rank,
        "svd_full_rank": int(max_rank),
        "svd_energy_ratio": float((kept_energy / total_energy).detach().cpu().item()),
    }
    return truncated.to(dtype=delta.dtype), summary


@torch.no_grad()
def _make_merged_linear(
    module: VMoleLinear,
    weighted_delta: torch.Tensor,
) -> nn.Linear:
    """가중합된 LoRA delta를 base Linear에 더해 plain nn.Linear를 만듭니다."""
    base = module.base
    device = base.weight.device
    dtype = base.weight.dtype

    merged = nn.Linear(
        module.in_features,
        module.out_features,
        bias=base.bias is not None,
        device=device,
        dtype=dtype,
    )
    merged.weight.copy_(base.weight + module.scaling * weighted_delta)
    if base.bias is not None:
        merged.bias.copy_(base.bias)

    # 현재 실험은 test용 merge이므로 기존 FFN Linear의 학습 가능 여부를 보존합니다.
    base_requires_grad = any(param.requires_grad for param in base.parameters())
    for param in merged.parameters():
        param.requires_grad = base_requires_grad

    return merged


@torch.no_grad()
def merge_vmole_linear_with_running_router(
    module: VMoleLinear,
    merge_method: str = "router_running",
    svd_rank: int = 0,
) -> tuple[nn.Linear, dict]:
    """누적된 router softmax 분포로 V-MoLE expert를 base Linear에 병합합니다."""
    expert_probs = module.router_running_probs().to(
        device=module.base.weight.device,
        dtype=module.base.weight.dtype,
    )
    weighted_delta = _weighted_lora_delta(module, expert_probs)
    extra_summary = {}

    if merge_method == "svd":
        requested_rank = int(svd_rank) if int(svd_rank) > 0 else int(module.rank)
        weighted_delta, extra_summary = _truncate_delta_with_svd(
            weighted_delta,
            svd_rank=requested_rank,
        )

    merged = _make_merged_linear(module, weighted_delta)
    token_count = float(module.router_token_count.detach().cpu().item())
    expert_weight_sum = float(expert_probs.detach().cpu().sum().item())
    summary = {
        "expert_weights": [float(value) for value in expert_probs.detach().cpu().tolist()],
        "expert_weight_sum": expert_weight_sum,
        "expert_probs": [float(value) for value in expert_probs.detach().cpu().tolist()],
        "router_token_count": token_count,
        "used_uniform_fallback": token_count <= 0.0,
        "rank": module.rank,
        "lora_alpha": module.lora_alpha,
        "scaling": module.scaling,
        "expert_capacity_coef": module.expert_capacity_coef,
        **extra_summary,
    }
    return merged, summary


def merge_vmole_into_linear(
    model: nn.Module,
    merge_method: str = "router_running",
    svd_rank: int = 0,
) -> dict:
    """
    V-MoLE layer를 일반 nn.Linear로 되돌립니다.

    router_running/data_10pct는 누적된 router softmax 평균을 그대로 사용합니다.
    svd는 같은 평균으로 만든 delta weight를 SVD로 저랭크 재구성한 뒤 병합합니다.
    """
    if merge_method == "none":
        return {
            "merge_method": merge_method,
            "merged_layers": [],
            "num_merged_layers": 0,
            "num_vmole_after_merge": sum(
                1 for module in model.modules() if isinstance(module, VMoleLinear)
            ),
        }

    if merge_method not in {"router_running", "data_10pct", "svd"}:
        raise NotImplementedError(
            f"아직 구현되지 않은 V-MoLE merge method입니다: {merge_method}"
        )

    to_merge: list[tuple[str, VMoleLinear]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, VMoleLinear)
    ]
    merged_layers = []

    for name, module in to_merge:
        parent, child_name = _get_parent_module(model, name)
        merged_linear, layer_summary = merge_vmole_linear_with_running_router(
            module,
            merge_method=merge_method,
            svd_rank=svd_rank,
        )
        _set_child_module(parent, child_name, merged_linear)
        merged_layers.append({"name": name, **layer_summary})

    num_vmole_after_merge = sum(
        1 for module in model.modules() if isinstance(module, VMoleLinear)
    )
    return {
        "merge_method": merge_method,
        "svd_rank": int(svd_rank),
        "merged_layers": merged_layers,
        "num_merged_layers": len(merged_layers),
        "num_vmole_after_merge": num_vmole_after_merge,
    }


def accumulate_vmole_router_distributions_from_last_forward(model: nn.Module) -> int:
    """마지막 forward에서 실제로 쓰인 merge gate를 모든 V-MoLE layer에 누적합니다."""
    total_tokens = 0

    for module in model.modules():
        if not isinstance(module, VMoleLinear):
            continue
        if module.last_merge_gates is None:
            continue

        module.accumulate_router_probs(module.last_merge_gates)
        total_tokens += int(module.last_merge_gates.shape[0])

    return total_tokens


def reset_vmole_router_distributions(model: nn.Module) -> None:
    """모든 V-MoLE layer의 학습용 router 누적 분포를 초기화합니다."""
    for module in model.modules():
        if isinstance(module, VMoleLinear):
            module.reset_router_distribution()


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
    dropped_fracs: list[torch.Tensor] = []
    accepted_fracs: list[torch.Tensor] = []
    accept_fracs: list[torch.Tensor] = []
    capacities: list[float] = []

    for module in model.modules():
        if not isinstance(module, VMoleLinear):
            continue
        if module.last_mean_probs is None:
            continue
        mean_probs.append(module.last_mean_probs)
        top1_fracs.append(module.last_top1_frac)
        entropies.append(module.last_router_entropy)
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

    probs = torch.stack(mean_probs).mean(dim=0)
    top1 = torch.stack(top1_fracs).mean(dim=0)
    entropy = torch.stack(entropies).mean()

    stats = {"router_entropy": float(entropy.item())}
    if dropped_fracs:
        stats["capacity_dropped_frac"] = float(torch.stack(dropped_fracs).mean().item())
    if accepted_fracs:
        stats["capacity_accepted_frac"] = float(torch.stack(accepted_fracs).mean().item())
    if capacities:
        stats["capacity"] = float(sum(capacities) / float(len(capacities)))

    for idx, value in enumerate(probs):
        stats[f"prob_e{idx}"] = float(value.item())

    for idx, value in enumerate(top1):
        stats[f"top1_e{idx}"] = float(value.item())

    if accept_fracs:
        accepted = torch.stack(accept_fracs).mean(dim=0)
        for idx, value in enumerate(accepted):
            stats[f"accepted_e{idx}"] = float(value.item())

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
