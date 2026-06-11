from __future__ import annotations

import argparse
import gc
import traceback
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from loravit.data import (
    VTAB1K_DATASETS,
    VTAB1K_DEFAULT_ROOT,
    build_vtab1k_dataloaders,
)
from loravit.modeling import VIT_NPZ_PATHS, build_lora_vit_classifier, resolve_vit_name
from loravit.patch import lora_layer_summary
from loravit.utils import (
    append_csv,
    count_parameters,
    make_optimizer,
    memory_summary,
    optimizer_lr_summary,
    profile_forward_flops,
    reset_runtime_peaks,
    save_json,
    save_training_plots,
    set_seed,
    sync_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VTAB-1k 전체 dataset에서 ViT + 단일 LoRA를 fine-tuning합니다."
    )

    parser.add_argument("--data-root", type=str, default=VTAB1K_DEFAULT_ROOT)
    parser.add_argument(
        "--dataset",
        type=str,
        default="dtd",
        choices=[*VTAB1K_DATASETS, "all"],
        help="실행할 VTAB-1k dataset 이름입니다. all이면 전체 dataset을 순차 실행합니다.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="쉼표로 구분한 dataset 목록입니다. 지정하면 --dataset보다 우선합니다.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="단일 dataset 실행 시 출력 폴더입니다. 비워두면 자동 이름을 사용합니다.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="runs/vtab1k_lora_all",
        help="--dataset all 또는 --datasets 사용 시 dataset별 output을 담는 root 폴더입니다.",
    )
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "trainval"])
    parser.add_argument("--mean-std", type=str, default="google", choices=["google", "imagenet"])

    parser.add_argument("--vit-size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--vit-npz", type=str, default="")
    parser.add_argument("--pretrained-num-classes", type=int, default=21843)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--target-layers", type=str, default="mlp.fc1,mlp.fc2")
    parser.add_argument("--target-blocks", type=str, default="all")
    parser.add_argument("--train-norm", action="store_true")
    parser.add_argument(
        "--no-train-head",
        action="store_true",
        help="기본값은 classifier head를 LoRA와 함께 학습합니다. 이 옵션을 주면 head도 고정합니다.",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--LoRA_plus", action="store_true")
    parser.add_argument("--LoRA_plus_coef", type=float, default=16.0)

    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--skip-flop-profile", action="store_true")
    parser.add_argument("--flop-profile-batch-size", type=int, default=1)
    parser.add_argument(
        "--checkpoint-mode",
        type=str,
        default="adapter",
        choices=["adapter", "full", "none"],
        help="adapter는 LoRA/head/norm만 저장하고, full은 전체 모델을 저장합니다.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="output_dir에 test_metrics.json이 있으면 해당 dataset을 건너뜁니다.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="전체 실행 중 하나의 dataset에서 에러가 나면 즉시 중단합니다.",
    )

    return parser.parse_args()


def _autocast_context(device: torch.device, enabled: bool):
    # PyTorch 버전에 따라 autocast 호출 형태가 조금 달라질 수 있어 한 곳에 모읍니다.
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _make_scaler(device: torch.device, enabled: bool):
    # CUDA가 아닐 때는 scaler를 꺼서 같은 코드 경로를 유지합니다.
    if hasattr(torch, "amp"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _load_checkpoint(path: Path, device: torch.device):
    # 로컬에서 저장한 학습 checkpoint이므로 전체 payload를 다시 읽습니다.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """현재 학습 대상으로 켜진 parameter만 CPU tensor로 저장합니다."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _make_checkpoint(
    model: nn.Module,
    args: argparse.Namespace,
    run_args: dict,
    data: dict,
    total_params: int,
    trainable_params: int,
    epoch: int,
    val_acc: float,
) -> dict:
    """checkpoint-mode에 맞는 checkpoint payload를 만듭니다."""
    base_payload = {
        "epoch": int(epoch),
        "args": run_args,
        "classes": data["classes"],
        "class_to_idx": data["class_to_idx"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "val_acc": float(val_acc),
        "checkpoint_mode": args.checkpoint_mode,
    }

    if args.checkpoint_mode == "full":
        return {**base_payload, "model": model.state_dict()}

    return {
        **base_payload,
        "model_trainable": _trainable_state_dict(model),
        "checkpoint_note": "LoRA/head/norm trainable parameter만 저장한 adapter checkpoint입니다.",
    }


def _load_model_checkpoint(model: nn.Module, ckpt: dict) -> None:
    """full 또는 adapter checkpoint를 현재 모델에 로드합니다."""
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        return

    if "model_trainable" in ckpt:
        missing, unexpected = model.load_state_dict(ckpt["model_trainable"], strict=False)
        if unexpected:
            raise RuntimeError(f"checkpoint에 예상하지 못한 key가 있습니다: {unexpected}")

        # adapter checkpoint는 frozen backbone을 저장하지 않으므로 missing key가 정상적으로 많습니다.
        trainable_keys = {name for name, param in model.named_parameters() if param.requires_grad}
        missing_trainable = sorted(key for key in missing if key in trainable_keys)
        if missing_trainable:
            raise RuntimeError(f"checkpoint에서 학습 parameter가 빠졌습니다: {missing_trainable}")
        return

    raise KeyError("checkpoint에 model 또는 model_trainable key가 없습니다.")


def _selected_datasets(args: argparse.Namespace) -> list[str]:
    """CLI 인자에서 실행할 dataset 목록을 만듭니다."""
    if args.datasets.strip():
        names = [item.strip() for item in args.datasets.split(",") if item.strip()]
    elif args.dataset == "all":
        names = list(VTAB1K_DATASETS)
    else:
        names = [args.dataset]

    unknown = [name for name in names if name not in VTAB1K_DATASETS]
    if unknown:
        raise ValueError(f"지원하지 않는 VTAB-1k dataset입니다: {unknown}")

    return names


def _dataset_output_dir(args: argparse.Namespace, dataset_name: str, multi_run: bool) -> Path:
    """dataset별 output directory를 결정합니다."""
    if not multi_run and args.output_dir:
        return Path(args.output_dir).expanduser()

    if multi_run:
        return Path(args.output_root).expanduser() / dataset_name

    suffix = f"r{args.rank}_a{args.lora_alpha}_seed{args.seed}"
    return Path(f"runs/vtab1k_{dataset_name}_vit_{args.vit_size}_lora_{suffix}")


def _summarize_best_val(log_path: Path) -> tuple[float | None, int | None]:
    """log.csv에서 validation best accuracy와 epoch를 읽습니다."""
    if not log_path.is_file():
        return None, None

    import csv

    best_acc: float | None = None
    best_epoch: int | None = None
    with log_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("val_acc"):
                continue
            val_acc = float(row["val_acc"])
            if best_acc is None or val_acc > best_acc:
                best_acc = val_acc
                best_epoch = int(row["epoch"])

    return best_acc, best_epoch


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    scaler,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    """한 epoch 동안 LoRA/head parameter를 학습합니다."""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    use_amp = bool(args.amp and device.type == "cuda")

    progress = tqdm(loader, desc=f"train {epoch:03d}", ncols=120)

    for step, (images, targets) in enumerate(progress):
        if args.max_train_batches > 0 and step >= args.max_train_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad],
                args.grad_clip,
            )

        scaler.step(optimizer)
        scaler.update()

        batch_size = int(targets.numel())
        correct = int((logits.argmax(dim=1) == targets).sum().item())

        total_loss += float(loss.item()) * batch_size
        total_correct += correct
        total_count += batch_size

        progress.set_postfix(
            {
                "loss": f"{total_loss / total_count:.4f}",
                "acc": f"{total_correct / total_count:.4f}",
            }
        )

    return {
        "train_loss": total_loss / max(total_count, 1),
        "train_ce": total_loss / max(total_count, 1),
        "train_acc": total_correct / max(total_count, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    split_name: str,
    max_batches: int = 0,
) -> dict[str, float]:
    """validation 또는 test split을 평가합니다."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    progress = tqdm(loader, desc=split_name, ncols=120)

    for step, (images, targets) in enumerate(progress):
        if max_batches > 0 and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = int(targets.numel())
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_count += batch_size

        progress.set_postfix(
            {
                "loss": f"{total_loss / max(total_count, 1):.4f}",
                "acc": f"{total_correct / max(total_count, 1):.4f}",
            }
        )

    return {
        f"{split_name}_loss": total_loss / max(total_count, 1),
        f"{split_name}_acc": total_correct / max(total_count, 1),
    }


def run_one_dataset(
    args: argparse.Namespace,
    dataset_name: str,
    output_dir: Path,
) -> dict:
    """VTAB-1k dataset 하나에서 ViT + LoRA를 fine-tuning하고 summary를 반환합니다."""
    import time

    run_start_time = time.perf_counter()
    set_seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_existing and (output_dir / "test_metrics.json").is_file():
        print(f"[skip] {dataset_name}: 이미 test_metrics.json이 있습니다: {output_dir}")
        test_metrics = {}
        if (output_dir / "test_metrics.json").is_file():
            import json

            test_metrics = json.loads((output_dir / "test_metrics.json").read_text())
        best_val_acc, best_epoch = _summarize_best_val(output_dir / "log.csv")
        return {
            "dataset": dataset_name,
            "status": "skipped",
            "output_dir": str(output_dir),
            "test_acc": test_metrics.get("test_acc"),
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
        }

    model_name = resolve_vit_name(args.vit_size, args.model_name or None)
    vit_npz = args.vit_npz or VIT_NPZ_PATHS[args.vit_size]
    target_layers = [item.strip() for item in args.target_layers.split(",") if item.strip()]
    train_head = not bool(args.no_train_head)
    run_args = {
        **vars(args),
        "method": "lora_finetuning",
        "dataset": dataset_name,
        "dataset_protocol": "vtab1k",
        "output_dir": str(output_dir),
        "resolved_model_name": model_name,
        "resolved_vit_npz": vit_npz,
        "resolved_target_layers": target_layers,
        "train_head": train_head,
    }
    save_json(output_dir / "args.json", run_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_vtab1k_dataloaders(
        data_root=args.data_root,
        dataset_name=dataset_name,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean_std=args.mean_std,
        train_split=args.train_split,
    )
    save_json(output_dir / "classes.json", data["classes"])

    model = build_lora_vit_classifier(
        num_classes=data["num_classes"],
        vit_size=args.vit_size,
        model_name=model_name,
        vit_npz=vit_npz,
        pretrained_num_classes=args.pretrained_num_classes,
        target_layers=target_layers,
        target_blocks=args.target_blocks,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        train_head=train_head,
        train_norm=args.train_norm,
    )
    model.to(device)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    trainable_ratio = float(trainable_params) / float(max(total_params, 1))
    inserted_lora_layers = lora_layer_summary(model)
    replaced_layers = list(getattr(model, "lora_replaced_layers", []))

    flop_profile = {
        "enabled": False,
        "available": False,
        "reason": "skip_flop_profile=True",
    }
    if not args.skip_flop_profile:
        print(f"[{dataset_name}] forward FLOPs를 추정합니다.")
        flop_profile = profile_forward_flops(
            model=model,
            image_size=args.image_size,
            batch_size=args.flop_profile_batch_size,
            device=device,
            use_amp=bool(args.amp),
        )
        if flop_profile.get("available"):
            print(
                f"[{dataset_name}] forward_gflops_per_sample="
                f"{float(flop_profile['forward_gflops_per_sample']):.4f}"
            )
        else:
            print(f"[{dataset_name}] forward FLOPs 추정 실패 또는 미지원: {flop_profile.get('error')}")

    reset_runtime_peaks(device)
    measured_start_time = time.perf_counter()

    print(f"\n===== VTAB-1k {dataset_name} ViT + LoRA fine-tuning =====")
    print(f"device={device}")
    print(f"dataset_root={data['dataset_root']}")
    print(f"dataset_sizes={data['sizes']}")
    print(f"num_classes={data['num_classes']}")
    print(f"model={model_name}")
    print(f"vit_npz={vit_npz}")
    print(f"output_dir={output_dir}")
    print(f"lora_layers={len(inserted_lora_layers)}")
    print(f"total_params={total_params:,}")
    print(f"trainable_params={trainable_params:,}")
    print(f"trainable_ratio={trainable_ratio:.6f}")

    save_json(
        output_dir / "model_summary.json",
        {
            "method": "lora_finetuning",
            "dataset": dataset_name,
            "dataset_protocol": "vtab1k",
            "dataset_root": data["dataset_root"],
            "model_name": model_name,
            "vit_npz": vit_npz,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": trainable_ratio,
            "forward_flops_profile": flop_profile,
            "rank": int(args.rank),
            "lora_alpha": int(args.lora_alpha),
            "lora_dropout": float(args.lora_dropout),
            "target_layers": target_layers,
            "target_blocks": args.target_blocks,
            "train_head": train_head,
            "train_norm": bool(args.train_norm),
            "checkpoint_mode": args.checkpoint_mode,
            "replaced_layers": replaced_layers,
            "lora_layers": inserted_lora_layers,
        },
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(
        model,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        lora_plus=bool(args.LoRA_plus),
        lora_plus_coef=float(args.LoRA_plus_coef),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )
    scaler = _make_scaler(device, enabled=bool(args.amp and device.type == "cuda"))

    best_val_acc = -1.0
    best_epoch = -1
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    best_memory_checkpoint: dict | None = None
    train_time_total = 0.0
    val_time_total = 0.0

    for epoch in range(1, args.epochs + 1):
        sync_device(device)
        epoch_start_time = time.perf_counter()
        train_start_time = time.perf_counter()
        train_metrics = train_one_epoch(
            model=model,
            loader=data["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            args=args,
            epoch=epoch,
        )
        sync_device(device)
        train_epoch_time = time.perf_counter() - train_start_time
        train_time_total += train_epoch_time

        val_start_time = time.perf_counter()
        val_metrics = evaluate(
            model=model,
            loader=data["val"],
            criterion=criterion,
            device=device,
            split_name="val",
            max_batches=args.max_eval_batches,
        )
        sync_device(device)
        val_epoch_time = time.perf_counter() - val_start_time
        val_time_total += val_epoch_time
        epoch_time = time.perf_counter() - epoch_start_time
        lr_summary = optimizer_lr_summary(optimizer)
        mem = memory_summary(device)

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "train_time_sec": train_epoch_time,
            "val_time_sec": val_epoch_time,
            "epoch_time_sec": epoch_time,
            "cpu_max_rss_mb": mem["cpu_max_rss_mb"],
            "cuda_max_memory_allocated_mb": mem["cuda_max_memory_allocated_mb"],
            "cuda_max_memory_reserved_mb": mem["cuda_max_memory_reserved_mb"],
            "lr": lr_summary.get("lr_adapter", lr_summary.get("lr_lora_A", 0.0)),
            "head_lr": lr_summary.get("lr_head", 0.0),
            **lr_summary,
        }
        append_csv(output_dir / "log.csv", row)
        scheduler.step()

        val_acc = float(val_metrics["val_acc"])
        ckpt = _make_checkpoint(
            model=model,
            args=args,
            run_args=run_args,
            data=data,
            total_params=total_params,
            trainable_params=trainable_params,
            epoch=epoch,
            val_acc=val_acc,
        )

        if args.checkpoint_mode != "none":
            torch.save(ckpt, last_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            if args.checkpoint_mode == "none":
                best_memory_checkpoint = ckpt
            else:
                torch.save(ckpt, best_path)
            print(f"[{dataset_name} best] epoch={epoch}, val_acc={best_val_acc:.4f}")

    print(f"[{dataset_name}] best checkpoint로 test를 평가합니다.")
    if args.checkpoint_mode == "none":
        if best_memory_checkpoint is None:
            raise RuntimeError("메모리에 저장된 best checkpoint가 없습니다.")
        _load_model_checkpoint(model, best_memory_checkpoint)
    else:
        ckpt = _load_checkpoint(best_path, device)
        _load_model_checkpoint(model, ckpt)

    sync_device(device)
    test_start_time = time.perf_counter()
    test_metrics = evaluate(
        model=model,
        loader=data["test"],
        criterion=criterion,
        device=device,
        split_name="test",
        max_batches=args.max_eval_batches,
    )
    sync_device(device)
    test_time_sec = time.perf_counter() - test_start_time
    test_metrics["test_time_sec"] = test_time_sec
    save_json(output_dir / "test_metrics.json", test_metrics)
    print(test_metrics)

    sync_device(device)
    total_time_sec = time.perf_counter() - run_start_time
    measured_time_sec = time.perf_counter() - measured_start_time
    final_memory = memory_summary(device)
    runtime_summary = {
        "method": "lora_finetuning",
        "dataset": dataset_name,
        "dataset_protocol": "vtab1k",
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "dataset_sizes": data["sizes"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_ratio": trainable_ratio,
        "forward_flops_profile": flop_profile,
        "time_sec": {
            "total_including_setup_and_profiles": total_time_sec,
            "measured_after_initial_profile": measured_time_sec,
            "train": train_time_total,
            "validation": val_time_total,
            "test": test_time_sec,
        },
        "memory": final_memory,
    }

    flops_per_sample = flop_profile.get("forward_flops_per_sample")
    if isinstance(flops_per_sample, (float, int)):
        train_seen_per_epoch = data["sizes"]["train"]
        if args.max_train_batches > 0:
            train_seen_per_epoch = min(
                train_seen_per_epoch,
                args.max_train_batches * args.batch_size,
            )
        train_forward_flops = float(flops_per_sample) * float(train_seen_per_epoch) * float(args.epochs)
        runtime_summary["estimated_train_flops"] = {
            "forward_only": train_forward_flops,
            "forward_backward_rough_3x": train_forward_flops * 3.0,
            "note": "forward_backward_rough_3x는 단순 비교용 근사치입니다.",
        }

    save_json(output_dir / "runtime_summary.json", runtime_summary)
    plot_paths = save_training_plots(output_dir / "log.csv", output_dir / "plots")
    config = {
        "method": "lora_finetuning",
        "dataset": {
            "name": dataset_name,
            "protocol": "vtab1k",
            "root": data["dataset_root"],
            "sizes": data["sizes"],
            "num_classes": int(data["num_classes"]),
            "train_split": args.train_split,
            "mean_std": args.mean_std,
        },
        "model": {
            "vit_size": args.vit_size,
            "model_name": model_name,
            "vit_npz": vit_npz,
            "pretrained_num_classes": int(args.pretrained_num_classes),
            "image_size": int(args.image_size),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_ratio": trainable_ratio,
        },
        "lora": {
            "rank": int(args.rank),
            "lora_alpha": int(args.lora_alpha),
            "lora_dropout": float(args.lora_dropout),
            "target_layers": target_layers,
            "target_blocks": args.target_blocks,
            "num_lora_layers": len(inserted_lora_layers),
            "train_head": train_head,
            "train_norm": bool(args.train_norm),
            "LoRA_plus": bool(args.LoRA_plus),
            "LoRA_plus_coef": float(args.LoRA_plus_coef),
        },
        "optimization": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "head_lr": float(args.head_lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": float(args.label_smoothing),
            "grad_clip": float(args.grad_clip),
            "amp": bool(args.amp),
            "seed": int(args.seed),
            "scheduler": "CosineAnnealingLR",
            "optimizer": "AdamW",
            "checkpoint_mode": args.checkpoint_mode,
        },
        "result": {
            "best_val_acc": float(best_val_acc),
            "best_epoch": int(best_epoch),
            "test": test_metrics,
            "runtime": runtime_summary,
        },
        "artifacts": {
            "args": str(output_dir / "args.json"),
            "classes": str(output_dir / "classes.json"),
            "model_summary": str(output_dir / "model_summary.json"),
            "log": str(output_dir / "log.csv"),
            "best_checkpoint": str(best_path) if args.checkpoint_mode != "none" else None,
            "last_checkpoint": str(last_path) if args.checkpoint_mode != "none" else None,
            "runtime_summary": str(output_dir / "runtime_summary.json"),
            "test_metrics": str(output_dir / "test_metrics.json"),
            "plots": plot_paths,
        },
    }
    save_json(output_dir / "config.json", config)
    print(
        f"[{dataset_name}] runtime_summary: "
        f"total={total_time_sec:.2f}s, "
        f"train={train_time_total:.2f}s, "
        f"val={val_time_total:.2f}s, "
        f"test={test_time_sec:.2f}s"
    )
    print(
        f"[{dataset_name}] memory_summary: "
        f"cpu_max_rss={final_memory['cpu_max_rss_mb']:.1f}MB, "
        f"cuda_peak_allocated={final_memory['cuda_max_memory_allocated_mb']}MB, "
        f"cuda_peak_reserved={final_memory['cuda_max_memory_reserved_mb']}MB"
    )
    print(f"[{dataset_name}] config 저장: {output_dir / 'config.json'}")
    if plot_paths:
        print(f"[{dataset_name}] 결과 그래프 저장: {output_dir / 'plots'}")

    summary = {
        "dataset": dataset_name,
        "status": "completed",
        "method": "lora_finetuning",
        "output_dir": str(output_dir),
        "num_classes": int(data["num_classes"]),
        "dataset_sizes": data["sizes"],
        "best_val_acc": float(best_val_acc),
        "best_epoch": int(best_epoch),
        "test_acc": float(test_metrics["test_acc"]),
        "test_loss": float(test_metrics["test_loss"]),
        "vit_size": args.vit_size,
        "rank": int(args.rank),
        "lora_alpha": int(args.lora_alpha),
        "num_lora_layers": len(inserted_lora_layers),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_ratio": trainable_ratio,
        "time_sec": runtime_summary["time_sec"],
        "memory": final_memory,
        "config_file": str(output_dir / "config.json"),
        "plot_files": plot_paths,
    }
    save_json(output_dir / "summary.json", summary)

    del model, optimizer, scheduler, scaler, data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    args = parse_args()
    selected = _selected_datasets(args)
    multi_run = len(selected) > 1 or args.dataset == "all" or bool(args.datasets.strip())

    summary_root = Path(args.output_root).expanduser() if multi_run else None
    summaries: list[dict] = []

    if multi_run:
        summary_root.mkdir(parents=True, exist_ok=True)
        save_json(summary_root / "selected_datasets.json", selected)

    for dataset_name in selected:
        output_dir = _dataset_output_dir(args, dataset_name, multi_run=multi_run)
        try:
            summary = run_one_dataset(args, dataset_name, output_dir)
        except Exception as exc:
            summary = {
                "dataset": dataset_name,
                "status": "failed",
                "method": "lora_finetuning",
                "output_dir": str(output_dir),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[failed] {dataset_name}: {summary['error']}")
            if args.stop_on_error:
                raise
        summaries.append(summary)

        if multi_run and summary_root is not None:
            save_json(summary_root / "summary.json", summaries)
            append_csv(
                summary_root / "summary.csv",
                {
                    "dataset": summary.get("dataset"),
                    "status": summary.get("status"),
                    "method": summary.get("method"),
                    "vit_size": summary.get("vit_size"),
                    "rank": summary.get("rank"),
                    "lora_alpha": summary.get("lora_alpha"),
                    "test_acc": summary.get("test_acc"),
                    "test_loss": summary.get("test_loss"),
                    "best_val_acc": summary.get("best_val_acc"),
                    "best_epoch": summary.get("best_epoch"),
                    "num_classes": summary.get("num_classes"),
                    "train_size": (summary.get("dataset_sizes") or {}).get("train"),
                    "val_size": (summary.get("dataset_sizes") or {}).get("val"),
                    "test_size": (summary.get("dataset_sizes") or {}).get("test"),
                    "total_params": summary.get("total_params"),
                    "trainable_params": summary.get("trainable_params"),
                    "trainable_ratio": summary.get("trainable_ratio"),
                    "num_lora_layers": summary.get("num_lora_layers"),
                    "train_time_sec": (summary.get("time_sec") or {}).get("train"),
                    "test_time_sec": (summary.get("time_sec") or {}).get("test"),
                    "cuda_peak_allocated_mb": (summary.get("memory") or {}).get(
                        "cuda_max_memory_allocated_mb"
                    ),
                    "output_dir": summary.get("output_dir"),
                    "error": summary.get("error"),
                },
            )

    if multi_run and summary_root is not None:
        save_json(summary_root / "summary.json", summaries)
        print(f"전체 summary 저장 완료: {summary_root / 'summary.json'}")


if __name__ == "__main__":
    main()
