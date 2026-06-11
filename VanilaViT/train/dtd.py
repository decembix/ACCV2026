from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from vanilavit.data import DTD_DEFAULT_ROOT, VTAB1K_DEFAULT_ROOT, build_dtd_dataloaders
from vanilavit.modeling import VIT_NPZ_PATHS, build_vit_classifier, resolve_vit_name
from vanilavit.utils import (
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
    parser = argparse.ArgumentParser(description="DTD에서 VanilaViT를 full fine-tuning합니다.")

    parser.add_argument("--data-root", type=str, default=DTD_DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=str, default="runs/dtd_vit_base_full")
    parser.add_argument("--dataset-protocol", type=str, default="official", choices=["official", "vtab1k"])
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "trainval"])
    parser.add_argument("--mean-std", type=str, default="google", choices=["google", "imagenet"])
    parser.add_argument(
        "--augmentation",
        type=str,
        default="on",
        choices=["on", "off"],
        help="train transform augmentation입니다. off이면 Resize+CenterCrop만 사용합니다.",
    )

    parser.add_argument("--vit-size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--vit-npz", type=str, default="")
    parser.add_argument("--pretrained-num-classes", type=int, default=21843)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--skip-flop-profile", action="store_true")
    parser.add_argument("--flop-profile-batch-size", type=int, default=1)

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


def main() -> None:
    run_start_time = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)

    if args.dataset_protocol == "vtab1k" and args.data_root == DTD_DEFAULT_ROOT:
        args.data_root = VTAB1K_DEFAULT_ROOT

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = resolve_vit_name(args.vit_size, args.model_name or None)
    vit_npz = args.vit_npz or VIT_NPZ_PATHS[args.vit_size]

    run_args = {
        **vars(args),
        "method": "full_finetuning",
        "resolved_model_name": model_name,
        "resolved_vit_npz": vit_npz,
    }
    save_json(output_dir / "args.json", run_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = build_dtd_dataloaders(
        data_root=args.data_root,
        split_id=args.split_id,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean_std=args.mean_std,
        train_split=args.train_split,
        dataset_protocol=args.dataset_protocol,
        augmentation=args.augmentation,
    )
    save_json(output_dir / "classes.json", data["classes"])

    model = build_vit_classifier(
        num_classes=data["num_classes"],
        vit_size=args.vit_size,
        model_name=model_name,
        vit_npz=vit_npz,
        pretrained_num_classes=args.pretrained_num_classes,
    )
    model.to(device)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    trainable_ratio = float(trainable_params) / float(max(total_params, 1))

    flop_profile = {
        "enabled": False,
        "available": False,
        "reason": "skip_flop_profile=True",
    }
    if not args.skip_flop_profile:
        print("forward FLOPs를 추정합니다.")
        flop_profile = profile_forward_flops(
            model=model,
            image_size=args.image_size,
            batch_size=args.flop_profile_batch_size,
            device=device,
            use_amp=bool(args.amp),
        )
        if flop_profile.get("available"):
            print(
                "forward_gflops_per_sample="
                f"{float(flop_profile['forward_gflops_per_sample']):.4f}"
            )
        else:
            print(f"forward FLOPs 추정 실패 또는 미지원: {flop_profile.get('error')}")

    reset_runtime_peaks(device)
    measured_start_time = time.perf_counter()

    print(f"device={device}")
    print(f"dataset_sizes={data['sizes']}")
    print(f"num_classes={data['num_classes']}")
    print(f"model={model_name}")
    print(f"vit_npz={vit_npz}")
    print(f"total_params={total_params:,}")
    print(f"trainable_params={trainable_params:,}")
    print(f"trainable_ratio={trainable_ratio:.6f}")

    save_json(
        output_dir / "model_summary.json",
        {
            "method": "full_finetuning",
            "model_name": model_name,
            "vit_npz": vit_npz,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": trainable_ratio,
            "augmentation": args.augmentation,
            "forward_flops_profile": flop_profile,
        },
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(
        model,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )
    scaler = _make_scaler(device, enabled=bool(args.amp and device.type == "cuda"))

    best_val_acc = -1.0
    best_epoch = -1
    best_path = output_dir / "best.pt"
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
            "lr": lr_summary.get("lr_backbone", 0.0),
            "head_lr": lr_summary.get("lr_head", 0.0),
            **lr_summary,
        }
        append_csv(output_dir / "log.csv", row)
        scheduler.step()

        val_acc = float(val_metrics["val_acc"])
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "args": run_args,
            "classes": data["classes"],
            "class_to_idx": data["class_to_idx"],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "val_acc": val_acc,
        }
        torch.save(ckpt, output_dir / "last.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(ckpt, best_path)
            print(f"[best] epoch={epoch}, val_acc={best_val_acc:.4f}")

    print("best checkpoint로 test를 평가합니다.")
    ckpt = _load_checkpoint(best_path, device)
    model.load_state_dict(ckpt["model"], strict=True)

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
        "method": "full_finetuning",
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "dataset_sizes": data["sizes"],
        "augmentation": args.augmentation,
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
        "method": "full_finetuning",
        "dataset": {
            "name": "dtd",
            "protocol": args.dataset_protocol,
            "root": args.data_root,
            "sizes": data["sizes"],
            "num_classes": int(data["num_classes"]),
            "split_id": int(args.split_id),
            "train_split": args.train_split,
            "mean_std": args.mean_std,
            "augmentation": args.augmentation,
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
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(output_dir / "last.pt"),
            "runtime_summary": str(output_dir / "runtime_summary.json"),
            "test_metrics": str(output_dir / "test_metrics.json"),
            "plots": plot_paths,
        },
    }
    save_json(output_dir / "config.json", config)
    print(
        "runtime_summary: "
        f"total={total_time_sec:.2f}s, "
        f"train={train_time_total:.2f}s, "
        f"val={val_time_total:.2f}s, "
        f"test={test_time_sec:.2f}s"
    )
    print(
        "memory_summary: "
        f"cpu_max_rss={final_memory['cpu_max_rss_mb']:.1f}MB, "
        f"cuda_peak_allocated={final_memory['cuda_max_memory_allocated_mb']}MB, "
        f"cuda_peak_reserved={final_memory['cuda_max_memory_reserved_mb']}MB"
    )
    print(f"config 저장: {output_dir / 'config.json'}")
    if plot_paths:
        print(f"결과 그래프 저장: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()
