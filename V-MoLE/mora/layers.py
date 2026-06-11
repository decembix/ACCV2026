from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class MicroLoraLinear(nn.Module):
    """
    하나의 FFN Linear 위에 작은 LoRA basis bank를 더하는 모듈입니다.

    1단계 학습에서는 router와 capacity로 token을 작은 LoRA expert에 보냅니다.
    2단계 merge 학습에서는 router를 쓰지 않고 layer별 beta/gamma만 학습해
    여러 작은 LoRA를 하나의 dense FFN update로 합칩니다.
    """

    VALID_FORWARD_MODES = {"router", "learned_coeff"}

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 4,
        lora_alpha: int = 8,
        num_experts: int = 8,
        dropout: float = 0.0,
        router_input_detach: bool = False,
        expert_capacity_coef: float = 1.25,
        use_router_beta_prior: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(base_layer, nn.Linear):
            raise TypeError("base_layer는 nn.Linear여야 합니다.")
        if rank <= 0:
            raise ValueError("rank는 양수여야 합니다.")
        if num_experts < 2:
            raise ValueError("num_experts는 2 이상이어야 합니다.")

        self.base = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(rank)
        self.num_experts = int(num_experts)
        self.router_input_detach = bool(router_input_detach)
        self.expert_capacity_coef = float(expert_capacity_coef)
        self.use_router_beta_prior = bool(use_router_beta_prior)
        self.forward_mode = "router"

        # Micro-LoRA 실험에서도 기존 FFN은 기준점이므로 항상 고정합니다.
        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(self.num_experts, self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.num_experts, self.out_features, self.rank))
        self.router = nn.Linear(self.in_features, self.num_experts, bias=True)
        self.lora_dropout = nn.Dropout(dropout)

        # beta는 learned_coeff merge에 쓰이며, 옵션에 따라 router prior로도 함께 씁니다.
        self.merge_logits = nn.Parameter(torch.zeros(self.num_experts))
        self.merge_gamma = nn.Parameter(torch.ones(()))

        self.last_router_logits: torch.Tensor | None = None
        self.last_router_probs: torch.Tensor | None = None
        self.last_merge_gates: torch.Tensor | None = None
        self.last_balance_loss: torch.Tensor | None = None
        self.last_entropy_loss: torch.Tensor | None = None
        self.last_merge_align_loss: torch.Tensor | None = None
        self.last_router_residual_loss: torch.Tensor | None = None
        self.last_mean_probs: torch.Tensor | None = None
        self.last_beta_probs: torch.Tensor | None = None
        self.last_top1_frac: torch.Tensor | None = None
        self.last_router_entropy: torch.Tensor | None = None
        self.last_capacity: int | None = None
        self.last_capacity_dropped_frac: torch.Tensor | None = None
        self.last_capacity_accepted_frac: torch.Tensor | None = None
        self.last_capacity_accept_frac: torch.Tensor | None = None

        # 학습 중 실제 LoRA delta에 쓰인 gate 평균을 learned_coeff 초기값으로 사용합니다.
        self.register_buffer(
            "router_gate_sum",
            torch.zeros(self.num_experts, dtype=torch.float64),
        )
        self.register_buffer("router_token_count", torch.zeros((), dtype=torch.float64))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # A는 작은 random basis로, B는 0으로 시작해 초기 출력이 pretrained ViT와 같게 만듭니다.
        for expert_idx in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[expert_idx], a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        # router는 초기에 expert별 차이를 거의 두지 않습니다.
        nn.init.normal_(self.router.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.router.bias)
        nn.init.zeros_(self.merge_logits)
        nn.init.ones_(self.merge_gamma)

    def set_forward_mode(self, mode: str) -> None:
        """router 학습 모드와 learned coefficient merge 모드를 전환합니다."""
        if mode not in self.VALID_FORWARD_MODES:
            raise ValueError(f"지원하지 않는 forward_mode입니다: {mode}")
        self.forward_mode = mode

    def learned_merge_probs(self) -> torch.Tensor:
        """beta logits를 softmax로 바꾼 expert 조합 확률을 반환합니다."""
        return F.softmax(self.merge_logits, dim=-1)

    def learned_merge_weights(self) -> torch.Tensor:
        """최종 dense merge에 쓰는 gamma * softmax(beta) weight를 반환합니다."""
        return self.merge_gamma * self.learned_merge_probs()

    def router_beta_logits(self) -> torch.Tensor:
        """router prior로 더할 beta logits를 반환합니다."""
        if self.use_router_beta_prior:
            return self.merge_logits
        return torch.zeros_like(self.merge_logits)

    def router_running_weights(self) -> torch.Tensor:
        """학습 중 실제 LoRA에 들어간 gate의 token 평균을 반환합니다."""
        if float(self.router_token_count.item()) <= 0.0:
            return torch.full_like(self.router_gate_sum, 1.0 / float(self.num_experts))
        return self.router_gate_sum / self.router_token_count.clamp_min(1.0)

    def reset_router_distribution(self) -> None:
        """현재 epoch에서 누적한 router gate 통계를 초기화합니다."""
        self.router_gate_sum.zero_()
        self.router_token_count.zero_()

    def accumulate_router_gates(self, gates: torch.Tensor) -> None:
        """capacity까지 반영된 token-level gate를 merge 초기화용 통계로 누적합니다."""
        with torch.no_grad():
            values = gates.detach()
            self.router_gate_sum.add_(
                values.sum(dim=0).to(
                    device=self.router_gate_sum.device,
                    dtype=self.router_gate_sum.dtype,
                )
            )
            self.router_token_count.add_(
                torch.tensor(
                    float(values.shape[0]),
                    device=self.router_token_count.device,
                    dtype=self.router_token_count.dtype,
                )
            )

    def initialize_learned_merge_from_running(self) -> dict[str, float | list[float]]:
        """
        running gate 평균으로 beta/gamma를 초기화합니다.

        running weight 합이 1보다 작으면 gamma가 그 합을 들고,
        beta는 expert 간 상대 비율만 표현합니다.
        """
        raw = self.router_running_weights().to(
            device=self.merge_logits.device,
            dtype=self.merge_logits.dtype,
        )
        total = raw.sum().clamp_min(1e-8)
        probs = (raw / total).clamp_min(1e-8)

        with torch.no_grad():
            self.merge_logits.copy_(probs.log())
            self.merge_gamma.copy_(total)

        return {
            "running_weight_sum": float(total.detach().cpu().item()),
            "initial_beta_probs": [float(value) for value in probs.detach().cpu().tolist()],
        }

    def initialize_learned_merge_from_beta_prior(self) -> dict[str, float | list[float]]:
        """
        1단계에서 학습한 beta prior를 유지한 채 gamma만 running gate 합으로 초기화합니다.

        beta prior를 router에 넣은 실험에서는 이 초기화가 train-time router와
        test-time merge coefficient의 의미를 가장 잘 이어줍니다.
        """
        raw = self.router_running_weights().to(
            device=self.merge_logits.device,
            dtype=self.merge_logits.dtype,
        )
        total = raw.sum().clamp_min(1e-8)
        probs = self.learned_merge_probs()

        with torch.no_grad():
            self.merge_gamma.copy_(total)

        return {
            "running_weight_sum": float(total.detach().cpu().item()),
            "initial_beta_probs": [float(value) for value in probs.detach().cpu().tolist()],
        }

    def _capacity_limited_gates(
        self,
        router_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """top-1 expert capacity를 적용한 sparse gate와 accept mask를 만듭니다."""
        num_tokens = int(router_probs.shape[0])
        if self.expert_capacity_coef <= 0.0:
            accept_mask = torch.ones_like(router_probs)
            return router_probs, accept_mask, num_tokens

        capacity = max(
            1,
            int(math.ceil(num_tokens / float(self.num_experts) * self.expert_capacity_coef)),
        )
        top1 = router_probs.argmax(dim=-1)
        accept_mask = torch.zeros_like(router_probs)

        for expert_idx in range(self.num_experts):
            token_idx = torch.nonzero(top1 == expert_idx, as_tuple=False).flatten()
            if token_idx.numel() == 0:
                continue
            if int(token_idx.numel()) > capacity:
                scores = router_probs[token_idx, expert_idx]
                keep_order = torch.argsort(scores, descending=True)[:capacity]
                token_idx = token_idx[keep_order]
            accept_mask[token_idx, expert_idx] = 1.0

        # capacity에서 밀린 token은 LoRA delta를 받지 않고 base FFN 출력만 통과합니다.
        return router_probs * accept_mask, accept_mask, capacity

    def _router_delta(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """router/capacity 기반 Micro-LoRA delta를 계산합니다."""
        router_input = x_flat.detach() if self.router_input_detach else x_flat
        token_router_logits = self.router(router_input)
        router_logits = token_router_logits + self.router_beta_logits().to(
            device=token_router_logits.device,
            dtype=token_router_logits.dtype,
        )
        router_probs = F.softmax(router_logits, dim=-1)
        merge_gates, accept_mask, capacity = self._capacity_limited_gates(router_probs)

        x_lora = self.lora_dropout(x_flat)
        delta_flat = x_flat.new_zeros(x_flat.shape[0], self.out_features)

        # capacity를 통과한 token만 해당 expert의 작은 LoRA basis로 보냅니다.
        for expert_idx in range(self.num_experts):
            token_idx = torch.nonzero(accept_mask[:, expert_idx] > 0, as_tuple=False).flatten()
            if token_idx.numel() == 0:
                continue

            hidden = F.linear(x_lora[token_idx], self.lora_A[expert_idx])
            expert_delta = F.linear(hidden, self.lora_B[expert_idx])
            gate = merge_gates[token_idx, expert_idx].unsqueeze(-1)
            delta_flat.index_add_(0, token_idx, gate * expert_delta)

        self._record_router_stats(
            token_router_logits,
            router_logits,
            router_probs,
            merge_gates,
            accept_mask,
            capacity,
        )
        return delta_flat, router_probs, merge_gates, capacity

    def _learned_coeff_delta(self, x_flat: torch.Tensor) -> torch.Tensor:
        """beta/gamma가 만든 정적 expert 조합으로 dense merge와 같은 delta를 계산합니다."""
        weights = self.learned_merge_weights().to(device=x_flat.device, dtype=x_flat.dtype)
        lora_a = self.lora_A.to(dtype=x_flat.dtype)
        lora_b = self.lora_B.to(dtype=x_flat.dtype)

        # 먼저 FFN weight 크기의 dense delta를 만든 뒤 한 번의 Linear로 적용합니다.
        # 이렇게 하면 [tokens, experts, out_features] 중간 tensor를 만들지 않아 VRAM peak가 크게 줄어듭니다.
        weighted_delta = torch.einsum("e,eor,eri->oi", weights, lora_b, lora_a)
        return F.linear(x_flat, weighted_delta)

    def _record_router_stats(
        self,
        token_router_logits: torch.Tensor,
        router_logits: torch.Tensor,
        router_probs: torch.Tensor,
        merge_gates: torch.Tensor,
        accept_mask: torch.Tensor,
        capacity: int,
    ) -> None:
        """학습/평가 로그에 사용할 router 통계를 저장합니다."""
        mean_probs = router_probs.mean(dim=0)
        safe_probs = router_probs.clamp_min(1e-8)
        entropy = -(safe_probs * safe_probs.log()).sum(dim=-1).mean()
        beta_probs = self.learned_merge_probs().to(
            device=router_probs.device,
            dtype=router_probs.dtype,
        )
        safe_mean = mean_probs.clamp_min(1e-8)
        safe_beta = beta_probs.clamp_min(1e-8)
        merge_align = torch.sum(safe_mean * (safe_mean.log() - safe_beta.log()))
        router_residual = torch.mean(token_router_logits * token_router_logits)

        self.last_balance_loss = self.num_experts * torch.sum(mean_probs * mean_probs)
        self.last_entropy_loss = entropy
        self.last_merge_align_loss = merge_align
        self.last_router_residual_loss = router_residual

        with torch.no_grad():
            if self.training:
                self.accumulate_router_gates(merge_gates)

            top1 = router_probs.argmax(dim=-1)
            if self.expert_capacity_coef <= 0.0:
                accepted_per_expert = torch.full(
                    (self.num_experts,),
                    float(router_probs.shape[0]),
                    device=router_probs.device,
                    dtype=router_probs.dtype,
                )
                dropped_frac = torch.zeros((), device=router_probs.device, dtype=router_probs.dtype)
                accept_frac = torch.ones_like(accepted_per_expert)
            else:
                accepted_per_expert = accept_mask.sum(dim=0)
                accepted_tokens = accepted_per_expert.sum()
                dropped_frac = 1.0 - accepted_tokens / float(max(router_probs.shape[0], 1))
                accept_frac = accepted_per_expert / float(max(router_probs.shape[0], 1))

            self.last_router_logits = router_logits.detach()
            self.last_router_probs = router_probs.detach()
            self.last_merge_gates = merge_gates.detach()
            self.last_mean_probs = mean_probs.detach()
            self.last_beta_probs = beta_probs.detach()
            self.last_top1_frac = F.one_hot(top1, num_classes=self.num_experts).float().mean(dim=0).detach()
            self.last_router_entropy = entropy.detach()
            self.last_capacity = int(capacity)
            self.last_capacity_dropped_frac = dropped_frac.detach()
            self.last_capacity_accepted_frac = (1.0 - dropped_frac).detach()
            self.last_capacity_accept_frac = accept_frac.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        original_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)

        if self.forward_mode == "router":
            delta_flat, _router_probs, _merge_gates, _capacity = self._router_delta(x_flat)
        elif self.forward_mode == "learned_coeff":
            delta_flat = self._learned_coeff_delta(x_flat)
        else:
            raise RuntimeError(f"알 수 없는 forward_mode입니다: {self.forward_mode}")

        delta = delta_flat.reshape(*original_shape[:-1], self.out_features)
        return base_out + self.scaling * delta

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.lora_alpha}, experts={self.num_experts}, "
            f"scaling={self.scaling:.3f}, capacity_coef={self.expert_capacity_coef:.3f}, "
            f"beta_prior={self.use_router_beta_prior}, mode={self.forward_mode}"
        )
