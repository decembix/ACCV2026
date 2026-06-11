from __future__ import annotations

import csv
import json
import platform
import random
import resource
import time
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


def sync_device(device: torch.device) -> None:
    """CUDA 시간 측정이 밀리지 않도록 필요한 경우 동기화합니다."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def reset_runtime_peaks(device: torch.device) -> None:
    """실험 구간의 CUDA peak memory 통계를 초기화합니다."""
    if device.type == "cuda" and torch.cuda.is_available():
        sync_device(device)
        torch.cuda.reset_peak_memory_stats(device)


def _ru_maxrss_mb(who: int) -> float:
    """resource.ru_maxrss를 MB 단위로 변환합니다. Linux에서는 KB 단위입니다."""
    value = float(resource.getrusage(who).ru_maxrss)
    if platform.system().lower() == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def memory_summary(device: torch.device) -> dict[str, float | int | str | None]:
    """현재 프로세스 RAM과 CUDA VRAM peak를 요약합니다."""
    summary: dict[str, float | int | str | None] = {
        "cpu_max_rss_mb": _ru_maxrss_mb(resource.RUSAGE_SELF),
        "children_max_rss_mb": _ru_maxrss_mb(resource.RUSAGE_CHILDREN),
        "cuda_available": bool(torch.cuda.is_available()),
    }

    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        summary.update(
            {
                "cuda_device_index": int(index),
                "cuda_device_name": props.name,
                "cuda_total_memory_mb": float(props.total_memory) / (1024.0**2),
                "cuda_memory_allocated_mb": float(torch.cuda.memory_allocated(index)) / (1024.0**2),
                "cuda_memory_reserved_mb": float(torch.cuda.memory_reserved(index)) / (1024.0**2),
                "cuda_max_memory_allocated_mb": float(torch.cuda.max_memory_allocated(index)) / (1024.0**2),
                "cuda_max_memory_reserved_mb": float(torch.cuda.max_memory_reserved(index)) / (1024.0**2),
            }
        )
    else:
        summary.update(
            {
                "cuda_device_index": None,
                "cuda_device_name": None,
                "cuda_total_memory_mb": None,
                "cuda_memory_allocated_mb": None,
                "cuda_memory_reserved_mb": None,
                "cuda_max_memory_allocated_mb": None,
                "cuda_max_memory_reserved_mb": None,
            }
        )

    return summary


def _autocast_for_profile(device: torch.device, enabled: bool):
    """FLOPs profile용 autocast context를 만듭니다."""
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def profile_forward_flops(
    model: torch.nn.Module,
    image_size: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool = False,
) -> dict[str, float | int | str | bool | None]:
    """PyTorch profiler로 1회 forward FLOPs를 추정합니다."""
    profile_batch_size = max(1, int(batch_size))
    was_training = model.training
    started = time.perf_counter()
    result: dict[str, float | int | str | bool | None] = {
        "enabled": True,
        "available": False,
        "batch_size": profile_batch_size,
        "image_size": int(image_size),
        "forward_flops_per_batch": None,
        "forward_flops_per_sample": None,
        "forward_gflops_per_sample": None,
        "profile_time_sec": None,
        "error": None,
    }

    try:
        model.eval()
        dummy = torch.zeros(
            profile_batch_size,
            3,
            int(image_size),
            int(image_size),
            device=device,
        )
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda" and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        sync_device(device)
        with torch.no_grad():
            with torch.profiler.profile(
                activities=activities,
                with_flops=True,
                record_shapes=False,
                profile_memory=False,
            ) as prof:
                with _autocast_for_profile(device, bool(use_amp and device.type == "cuda")):
                    model(dummy)
        sync_device(device)

        flops = int(sum(int(getattr(event, "flops", 0) or 0) for event in prof.key_averages()))
        result.update(
            {
                "available": flops > 0,
                "forward_flops_per_batch": flops,
                "forward_flops_per_sample": float(flops) / float(profile_batch_size),
                "forward_gflops_per_sample": float(flops) / float(profile_batch_size) / 1e9,
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        model.train(was_training)
        result["profile_time_sec"] = time.perf_counter() - started

    return result
