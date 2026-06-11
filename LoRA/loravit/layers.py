from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoraLinear(nn.Module):
    """
    하나의 nn.Linear 위에 단일 LoRA adapter를 더하는 모듈입니다.

    기존 Linear weight/bias는 frozen backbone으로 보존하고, LoRA A/B만 학습합니다.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        lora_alpha: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if not isinstance(base_layer, nn.Linear):
            raise TypeError("base_layer는 nn.Linear여야 합니다.")
        if rank <= 0:
            raise ValueError("rank는 양수여야 합니다.")

        self.base = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(rank)

        # LoRA baseline에서는 기존 ViT FFN Linear를 기준점으로 고정합니다.
        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.rank))
        self.lora_dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # LoRA 논문 계열 구현처럼 A는 작은 Linear 초기화, B는 0으로 시작합니다.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_hidden = F.linear(self.lora_dropout(x), self.lora_A)
        lora_out = F.linear(lora_hidden, self.lora_B)
        return base_out + self.scaling * lora_out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.lora_alpha}, scaling={self.scaling:.3f}"
        )
