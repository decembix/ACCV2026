from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class VMoleLinear(nn.Module):
    """
    하나의 nn.Linear 위에 V-MoLE adapter를 더하는 모듈입니다.

    V-MoLE는 하나의 router와 여러 LoRA expert로 구성됩니다.
    이 구현은 Top-k를 사용하지 않고 softmax 확률 전체로 expert 출력을 섞습니다.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        lora_alpha: int = 16,
        num_experts: int = 4,
        dropout: float = 0.0,
        router_input_detach: bool = False,
        expert_capacity_coef: float = 1.5,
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

        # 원래 ViT weight는 adapter 실험의 기준점이므로 고정합니다.
        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_A = nn.Parameter(
            torch.empty(self.num_experts, self.rank, self.in_features)
        )
        self.lora_B = nn.Parameter(
            torch.empty(self.num_experts, self.out_features, self.rank)
        )
        self.router = nn.Linear(self.in_features, self.num_experts, bias=True)
        self.lora_dropout = nn.Dropout(dropout)

        # 학습 루프와 분석 코드가 마지막 forward의 routing 정보를 읽습니다.
        self.last_router_logits: torch.Tensor | None = None
        self.last_router_probs: torch.Tensor | None = None
        self.last_balance_loss: torch.Tensor | None = None
        self.last_entropy_loss: torch.Tensor | None = None
        self.last_mean_probs: torch.Tensor | None = None
        self.last_top1_frac: torch.Tensor | None = None
        self.last_router_entropy: torch.Tensor | None = None
        self.last_token_shape: tuple[int, int] | None = None
        self.last_sample_probs: torch.Tensor | None = None
        self.last_merge_gates: torch.Tensor | None = None
        self.last_capacity: int | None = None
        self.last_capacity_dropped_frac: torch.Tensor | None = None
        self.last_capacity_accepted_frac: torch.Tensor | None = None
        self.last_capacity_accept_frac: torch.Tensor | None = None

        # 학습 중 실제 LoRA delta에 쓰인 gate 평균을 누적합니다.
        # capacity가 켜져 있으면 drop된 token은 gate 0으로 누적됩니다.
        self.register_buffer(
            "router_prob_sum",
            torch.zeros(self.num_experts, dtype=torch.float64),
        )
        self.register_buffer(
            "router_token_count",
            torch.zeros((), dtype=torch.float64),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # LoRA A는 표준 Linear 초기화와 비슷하게 두고, B는 0으로 시작합니다.
        for expert_idx in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[expert_idx], a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        # router는 처음부터 한 expert로 쏠리지 않도록 작은 값으로 시작합니다.
        nn.init.normal_(self.router.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.router.bias)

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

        # capacity에서 탈락한 token은 모든 expert gate가 0이므로 base FFN 경로만 통과합니다.
        return router_probs * accept_mask, accept_mask, capacity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)

        original_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)

        router_input = x_flat.detach() if self.router_input_detach else x_flat
        router_logits = self.router(router_input)
        router_probs = F.softmax(router_logits, dim=-1)
        merge_gates, accept_mask, capacity = self._capacity_limited_gates(router_probs)

        x_lora = self.lora_dropout(x_flat)
        delta_flat = x_flat.new_zeros(x_flat.shape[0], self.out_features)

        # capacity를 통과한 token만 실제 LoRA expert에 보냅니다.
        for expert_idx in range(self.num_experts):
            token_idx = torch.nonzero(
                accept_mask[:, expert_idx] > 0,
                as_tuple=False,
            ).flatten()
            if token_idx.numel() == 0:
                continue

            hidden = F.linear(x_lora[token_idx], self.lora_A[expert_idx])
            expert_delta = F.linear(hidden, self.lora_B[expert_idx])
            gate = merge_gates[token_idx, expert_idx].unsqueeze(-1)
            delta_flat.index_add_(0, token_idx, gate * expert_delta)

        delta = delta_flat.reshape(*original_shape[:-1], self.out_features)
        out = base_out + self.scaling * delta

        mean_probs = router_probs.mean(dim=0)
        safe_probs = router_probs.clamp_min(1e-8)
        entropy = -(safe_probs * safe_probs.log()).sum(dim=-1).mean()

        # uniform이면 1에 가깝고 collapse되면 expert 수에 가까워집니다.
        self.last_balance_loss = self.num_experts * torch.sum(mean_probs * mean_probs)

        # 양수 계수로 더하면 낮은 entropy, 즉 더 선명한 routing을 유도합니다.
        self.last_entropy_loss = entropy

        with torch.no_grad():
            if self.training:
                # batch 안의 실제 LoRA gate를 누적해 dataset-level merge weight를 만듭니다.
                self.accumulate_router_probs(merge_gates)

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
            self.last_top1_frac = F.one_hot(
                top1,
                num_classes=self.num_experts,
            ).float().mean(dim=0).detach()
            self.last_router_entropy = entropy.detach()
            self.last_capacity = int(capacity)
            self.last_capacity_dropped_frac = dropped_frac.detach()
            self.last_capacity_accepted_frac = (1.0 - dropped_frac).detach()
            self.last_capacity_accept_frac = accept_frac.detach()

            if len(original_shape) >= 3:
                batch_size = int(original_shape[0])
                num_tokens = int(original_shape[1])
                probs_by_sample = router_probs.reshape(
                    batch_size,
                    num_tokens,
                    self.num_experts,
                )
                self.last_token_shape = (batch_size, num_tokens)
                self.last_sample_probs = probs_by_sample.mean(dim=1).detach()
            elif len(original_shape) == 2:
                batch_size = int(original_shape[0])
                self.last_token_shape = (batch_size, 1)
                self.last_sample_probs = router_probs.reshape(
                    batch_size,
                    self.num_experts,
                ).detach()
            else:
                self.last_token_shape = (1, int(router_probs.shape[0]))
                self.last_sample_probs = router_probs.mean(dim=0, keepdim=True).detach()

        return out

    def reset_router_distribution(self) -> None:
        """학습 중 누적한 router softmax 분포를 초기화합니다."""
        self.router_prob_sum.zero_()
        self.router_token_count.zero_()

    def accumulate_router_probs(self, router_probs: torch.Tensor) -> None:
        """전달받은 token-level gate 값을 merge용 평균으로 누적합니다."""
        with torch.no_grad():
            probs = router_probs.detach()
            self.router_prob_sum.add_(
                probs.sum(dim=0).to(
                    device=self.router_prob_sum.device,
                    dtype=self.router_prob_sum.dtype,
                )
            )
            self.router_token_count.add_(
                torch.tensor(
                    float(probs.shape[0]),
                    device=self.router_token_count.device,
                    dtype=self.router_token_count.dtype,
                )
            )

    def router_running_probs(self) -> torch.Tensor:
        """학습 중 누적된 token-level merge gate 평균을 반환합니다."""
        if float(self.router_token_count.item()) <= 0.0:
            return torch.full_like(self.router_prob_sum, 1.0 / float(self.num_experts))

        return self.router_prob_sum / self.router_token_count.clamp_min(1.0)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.lora_alpha}, "
            f"experts={self.num_experts}, scaling={self.scaling:.3f}, "
            f"capacity_coef={self.expert_capacity_coef:.3f}"
        )
