from __future__ import annotations

import csv
import math
import json
import platform
import random
import resource
import time
from html import escape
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


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """CSV 로그를 dict row 목록으로 읽습니다."""
    path = Path(path)
    if not path.is_file():
        return []

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _to_float(value) -> float | None:
    """CSV 문자열 값을 plot 가능한 float으로 바꿉니다."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _format_axis_value(value: float) -> str:
    """SVG 축 label을 너무 길지 않게 포맷합니다."""
    abs_value = abs(value)
    if abs_value == 0:
        return "0"
    if abs_value < 1e-3 or abs_value >= 1e4:
        return f"{value:.1e}"
    if abs_value < 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if abs_value < 10:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _extract_series(
    rows: list[dict[str, str]],
    key: str,
) -> list[tuple[float, float]]:
    """epoch별 x/y pair를 추출합니다."""
    pairs: list[tuple[float, float]] = []

    for index, row in enumerate(rows, start=1):
        x_value = _to_float(row.get("epoch"))
        if x_value is None:
            x_value = float(index)

        y_value = _to_float(row.get(key))
        if y_value is None:
            continue

        pairs.append((x_value, y_value))

    return pairs


def _save_svg_line_plot(
    path: str | Path,
    title: str,
    rows: list[dict[str, str]],
    series_keys: list[tuple[str, str]],
    y_label: str,
    y_min_fixed: float | None = None,
    y_max_fixed: float | None = None,
) -> bool:
    """간단한 SVG line plot을 저장합니다."""
    series_values: list[tuple[str, list[tuple[float, float]]]] = []
    for key, label in series_keys:
        values = _extract_series(rows, key)
        if values:
            series_values.append((label, values))

    if not series_values:
        return False

    all_x = [x_value for _, values in series_values for x_value, _ in values]
    all_y = [y_value for _, values in series_values for _, y_value in values]
    x_min = min(all_x)
    x_max = max(all_x)
    y_min = y_min_fixed if y_min_fixed is not None else min(all_y)
    y_max = y_max_fixed if y_max_fixed is not None else max(all_y)

    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    if y_min == y_max:
        pad = max(abs(y_min) * 0.05, 1e-6)
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.08
        if y_min_fixed is None:
            y_min -= pad
        if y_max_fixed is None:
            y_max += pad

    width = 960
    height = 560
    left = 88
    right = 28
    top = 64
    bottom = 76
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    grid_parts: list[str] = []
    for idx in range(6):
        frac = idx / 5
        x = left + frac * plot_w
        x_value = x_min + frac * (x_max - x_min)
        grid_parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        grid_parts.append(
            f'<text x="{x:.2f}" y="{top + plot_h + 28}" text-anchor="middle" '
            'font-size="12" fill="#4b5563">'
            f"{escape(_format_axis_value(x_value))}</text>"
        )

        y = top + frac * plot_h
        y_value = y_max - frac * (y_max - y_min)
        grid_parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        grid_parts.append(
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" '
            'font-size="12" fill="#4b5563">'
            f"{escape(_format_axis_value(y_value))}</text>"
        )

    line_parts: list[str] = []
    legend_parts: list[str] = []
    for idx, (label, values) in enumerate(series_values):
        color = colors[idx % len(colors)]
        points = " ".join(f"{sx(x_value):.2f},{sy(y_value):.2f}" for x_value, y_value in values)
        line_parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{points}"/>'
        )

        legend_x = left + idx * 150
        legend_y = height - 22
        legend_parts.append(
            f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 24}" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        legend_parts.append(
            f'<text x="{legend_x + 32}" y="{legend_y + 4}" font-size="13" fill="#111827">'
            f"{escape(label)}</text>"
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{left}" y="34" font-size="22" font-weight="700" fill="#111827">{escape(title)}</text>
  <text x="{left + plot_w / 2:.2f}" y="{height - 40}" text-anchor="middle" font-size="13" fill="#374151">epoch</text>
  <text transform="translate(24 {top + plot_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">{escape(y_label)}</text>
  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f9fafb" stroke="#d1d5db"/>
  {"".join(grid_parts)}
  {"".join(line_parts)}
  {"".join(legend_parts)}
</svg>
"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return True


def save_training_plots(log_path: str | Path, output_dir: str | Path) -> dict[str, str]:
    """학습 log.csv에서 주요 결과 그래프 SVG를 저장합니다."""
    rows = read_csv_rows(log_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not rows:
        return {}

    lr_series = [
        ("lr_adapter", "adapter"),
        ("lr_lora_A", "lora_A"),
        ("lr_lora_B", "lora_B"),
        ("lr_adapter_other", "other"),
        ("lr_head", "head"),
    ]
    if not any(_extract_series(rows, key) for key, _label in lr_series):
        lr_series = [("lr", "adapter"), ("head_lr", "head")]

    plot_specs = [
        (
            "accuracy",
            "Accuracy",
            [("train_acc", "train"), ("val_acc", "val")],
            "accuracy",
            0.0,
            1.0,
        ),
        (
            "loss",
            "Loss",
            [("train_loss", "train"), ("val_loss", "val")],
            "loss",
            0.0,
            None,
        ),
        (
            "learning_rate",
            "Learning Rate",
            lr_series,
            "lr",
            0.0,
            None,
        ),
        (
            "time",
            "Epoch Time",
            [("train_time_sec", "train"), ("val_time_sec", "val"), ("epoch_time_sec", "epoch")],
            "seconds",
            0.0,
            None,
        ),
        (
            "memory",
            "Memory Peak",
            [
                ("cpu_max_rss_mb", "cpu_rss"),
                ("cuda_max_memory_allocated_mb", "cuda_alloc"),
                ("cuda_max_memory_reserved_mb", "cuda_reserved"),
            ],
            "MB",
            0.0,
            None,
        ),
    ]

    saved: dict[str, str] = {}
    for name, title, series, y_label, y_min, y_max in plot_specs:
        path = output_dir / f"{name}.svg"
        if _save_svg_line_plot(
            path=path,
            title=title,
            rows=rows,
            series_keys=series,
            y_label=y_label,
            y_min_fixed=y_min,
            y_max_fixed=y_max,
        ):
            saved[name] = str(path)

    save_json(output_dir / "plot_manifest.json", saved)
    return saved


def make_optimizer(
    model: torch.nn.Module,
    lr: float,
    head_lr: float,
    weight_decay: float,
    lora_plus: bool = False,
    lora_plus_coef: float = 16.0,
):
    """LoRA adapter와 classifier head를 학습률 group으로 묶습니다."""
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

        # LoRA+는 B 행렬을 A 행렬보다 빠르게 학습시키는 설정입니다.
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
