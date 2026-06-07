from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """재현성을 위해 Python, NumPy, PyTorch seed를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """모델 parameter 수를 셉니다."""
    if trainable_only:
        return sum(param.numel() for param in model.parameters() if param.requires_grad)
    return sum(param.numel() for param in model.parameters())


def save_json(path: str | Path, obj: dict | list) -> None:
    """JSON 파일을 UTF-8로 저장합니다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def append_csv(path: str | Path, row: dict) -> None:
    """한 epoch의 metric row를 CSV에 추가합니다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def make_optimizer(
    model: torch.nn.Module,
    lr: float,
    head_lr: float,
    weight_decay: float,
    lora_plus: bool = False,
    lora_plus_coef: float = 16.0,
):
    """V-MoLE/norm과 classifier head를 학습률 group으로 묶습니다."""
    lora_a_params = []
    lora_b_params = []
    adapter_other_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("head."):
            head_params.append(param)
        elif name.endswith(".lora_A"):
            lora_a_params.append(param)
        elif name.endswith(".lora_B"):
            lora_b_params.append(param)
        else:
            adapter_other_params.append(param)

    groups = []

    if lora_plus:
        if lora_plus_coef <= 0:
            raise ValueError("lora_plus_coef는 양수여야 합니다.")

        # LoRA+에서는 B 행렬을 A 행렬보다 빠르게 학습시키는 것이 핵심입니다.
        if lora_a_params:
            groups.append({"params": lora_a_params, "lr": lr, "name": "lora_A"})
        if lora_b_params:
            groups.append(
                {
                    "params": lora_b_params,
                    "lr": lr * lora_plus_coef,
                    "name": "lora_B",
                }
            )
        if adapter_other_params:
            groups.append({"params": adapter_other_params, "lr": lr, "name": "adapter_other"})
    else:
        adapter_params = lora_a_params + lora_b_params + adapter_other_params
        if adapter_params:
            groups.append({"params": adapter_params, "lr": lr, "name": "adapter"})

    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "name": "head"})

    if not groups:
        raise RuntimeError("학습 가능한 parameter가 없습니다.")

    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def optimizer_lr_summary(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """optimizer parameter group별 학습률을 log row에 넣기 좋게 정리합니다."""
    summary: dict[str, float] = {}

    for idx, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{idx}"))
        summary[f"lr_{name}"] = float(group["lr"])

    return summary
