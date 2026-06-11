from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from vmole.data import DTD_DEFAULT_ROOT, VTAB1K_DEFAULT_ROOT, build_dtd_dataloaders
from vmole.modeling import VIT_NPZ_PATHS, build_vit_vmole, resolve_vit_name
from vmole.patch import (
    accumulate_vmole_router_distributions_from_last_forward,
    assert_vmole_trainable_policy,
    merge_vmole_into_linear,
    reset_vmole_router_distributions,
    vmole_aux_losses,
    vmole_router_stats,
)
from vmole.utils import (
    append_csv,
    count_parameters,
    make_optimizer,
    memory_summary,
    optimizer_lr_summary,
    profile_forward_flops,
    reset_runtime_peaks,
    save_json,
    set_seed,
    sync_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DTD에서 ViT + V-MoLE를 학습합니다.")

    parser.add_argument("--data-root", type=str, default=DTD_DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=str, default="runs/dtd_vit_base_vmole")
    parser.add_argument("--dataset-protocol", type=str, default="official", choices=["official", "vtab1k"])
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "trainval"])
    parser.add_argument("--mean-std", type=str, default="google", choices=["google", "imagenet"])

    parser.add_argument("--vit-size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--vit-npz", type=str, default="")
    parser.add_argument("--pretrained-num-classes", type=int, default=21843)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-layers", type=str, default="mlp.fc1,mlp.fc2")
    parser.add_argument("--target-blocks", type=str, default="all")
    parser.add_argument("--router-input-detach", action="store_true")
    parser.add_argument(
        "--expert-capacity-coef",
        type=float,
        default=1.5,
        help=(
            "expert별 최대 token 수를 ceil(total_tokens / num_experts * coef)로 정합니다. "
            "capacity를 넘는 token은 LoRA delta 없이 base FFN 경로만 통과합니다."
        ),
    )
    parser.add_argument(
        "--merge-method",
        type=str,
        default="router_running",
        choices=["router_running", "data_10pct", "svd", "none"],
        help=(
            "test 전 V-MoLE를 기존 Linear로 병합하는 방법입니다. "
            "현재 구현된 기본값은 학습 중 누적한 router softmax 분포를 쓰는 router_running입니다."
        ),
    )
    parser.add_argument(
        "--merge-data-ratio",
        type=float,
        default=0.1,
        help="data_10pct merge에서 router 분포를 다시 수집할 dataset 비율입니다.",
    )
    parser.add_argument(
        "--merge-data-split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="data_10pct merge에서 사용할 split입니다. 기본값은 test leakage를 피하기 위한 train입니다.",
    )
    parser.add_argument(
        "--merge-svd-rank",
        type=int,
        default=0,
        help="svd merge에서 유지할 rank입니다. 0이면 각 V-MoLE layer의 LoRA rank를 사용합니다.",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument(
        "--lora-plus",
        "--LoRA_plus",
        dest="lora_plus",
        action="store_true",
        help="LoRA+ 방식으로 LoRA B의 학습률을 LoRA A보다 크게 둡니다.",
    )
    parser.add_argument(
        "--lora-plus-coef",
        "--LoRA_plus_coef",
        dest="lora_plus_coef",
        type=float,
        default=16.0,
        help="LoRA+ 사용 시 LoRA B lr = LoRA A lr * lora_plus_coef입니다.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument(
        "--balance-coef",
        type=float,
        default=0.02,
        help="expert 사용량 collapse를 줄이는 balance_loss 계수입니다. 0이면 끕니다.",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.005,
        help="token별 router 분포를 더 선명하게 만드는 entropy_loss 계수입니다. 0이면 끕니다.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--train-norm", action="store_true")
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
    total_ce = 0.0
    total_balance = 0.0
    total_entropy = 0.0
    total_correct = 0
    total_count = 0
    use_amp = bool(args.amp and device.type == "cuda")

    # best checkpoint에 현재 epoch의 train token 분포만 저장되도록 매 epoch 초기화합니다.
    reset_vmole_router_distributions(model)

    progress = tqdm(loader, desc=f"train {epoch:03d}", ncols=120)

    for step, (images, targets) in enumerate(progress):
        if args.max_train_batches > 0 and step >= args.max_train_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, use_amp):
            logits = model(images)
            ce_loss = criterion(logits, targets)
            aux = vmole_aux_losses(model)
            loss = (
                ce_loss
                + args.balance_coef * aux["balance"]
                + args.entropy_coef * aux["entropy"]
            )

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
        total_ce += float(ce_loss.item()) * batch_size
        total_balance += float(aux["balance"].item()) * batch_size
        total_entropy += float(aux["entropy"].item()) * batch_size
        total_correct += correct
        total_count += batch_size

        stats = vmole_router_stats(model)
        postfix = {
            "loss": f"{total_loss / total_count:.4f}",
            "ce": f"{total_ce / total_count:.4f}",
            "acc": f"{total_correct / total_count:.4f}",
            "bal": f"{float(aux['balance'].item()):.3f}",
            "ent": f"{float(aux['entropy'].item()):.3f}",
        }
        for expert_idx in range(args.num_experts):
            key = f"prob_e{expert_idx}"
            if key in stats:
                postfix[f"p{expert_idx}"] = f"{stats[key]:.2f}"
        if "capacity_dropped_frac" in stats:
            postfix["drop"] = f"{stats['capacity_dropped_frac']:.3f}"
        progress.set_postfix(postfix)

    return {
        "train_loss": total_loss / max(total_count, 1),
        "train_ce": total_ce / max(total_count, 1),
        "train_balance_loss": total_balance / max(total_count, 1),
        "train_entropy_loss": total_entropy / max(total_count, 1),
        "train_acc": total_correct / max(total_count, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    split_name: str,
    num_experts: int,
    max_batches: int = 0,
) -> dict[str, float]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    stat_count = 0
    router_stats_sum: dict[str, float] = {}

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

        stats = vmole_router_stats(model)
        if stats:
            stat_count += 1
            for key, value in stats.items():
                router_stats_sum[key] = router_stats_sum.get(key, 0.0) + float(value)

        progress.set_postfix(
            {
                "loss": f"{total_loss / max(total_count, 1):.4f}",
                "acc": f"{total_correct / max(total_count, 1):.4f}",
            }
        )

    out = {
        f"{split_name}_loss": total_loss / max(total_count, 1),
        f"{split_name}_acc": total_correct / max(total_count, 1),
    }

    if stat_count > 0:
        for key, value in sorted(router_stats_sum.items()):
            out[f"{split_name}_{key}"] = value / stat_count

        for expert_idx in range(num_experts):
            out.setdefault(f"{split_name}_prob_e{expert_idx}", 0.0)
            out.setdefault(f"{split_name}_top1_e{expert_idx}", 0.0)

    return out


@torch.no_grad()
def collect_router_distribution_for_merge(
    model: nn.Module,
    loader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    """merge 직전 일부 dataset을 통과시켜 router softmax 분포를 다시 수집합니다."""
    model.eval()
    reset_vmole_router_distributions(model)

    dataset_size = len(loader.dataset)
    target_samples = max(1, int(math.ceil(dataset_size * args.merge_data_ratio)))
    seen_samples = 0
    batches = 0
    token_updates = 0
    use_amp = bool(args.amp and device.type == "cuda")

    progress = tqdm(
        loader,
        desc=f"merge-data {args.merge_data_split}",
        ncols=120,
    )

    for images, _targets in progress:
        if seen_samples >= target_samples:
            break

        images = images.to(device, non_blocking=True)

        with _autocast_context(device, use_amp):
            model(images)

        seen_samples += int(images.shape[0])
        batches += 1
        token_updates += accumulate_vmole_router_distributions_from_last_forward(model)

        progress.set_postfix(
            {
                "samples": f"{seen_samples}/{target_samples}",
                "tokens": token_updates,
            }
        )

        if seen_samples >= target_samples:
            break

    return {
        "merge_data_split": args.merge_data_split,
        "merge_data_ratio": float(args.merge_data_ratio),
        "target_samples": int(target_samples),
        "seen_samples": int(seen_samples),
        "batches": int(batches),
        "token_updates_across_layers": int(token_updates),
    }


def main() -> None:
    run_start_time = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)

    if args.dataset_protocol == "vtab1k" and args.data_root == DTD_DEFAULT_ROOT:
        args.data_root = VTAB1K_DEFAULT_ROOT

    if args.merge_data_ratio <= 0.0 or args.merge_data_ratio > 1.0:
        raise ValueError("merge_data_ratio는 0보다 크고 1 이하이어야 합니다.")
    if args.merge_svd_rank < 0:
        raise ValueError("merge_svd_rank는 0 이상이어야 합니다.")
    if args.expert_capacity_coef < 0.0:
        raise ValueError("expert_capacity_coef는 0 이상이어야 합니다. 0이면 capacity를 끕니다.")

    if args.num_experts != 4:
        print(f"[알림] 기본 설계는 4 experts입니다. 현재 num_experts={args.num_experts}")

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = resolve_vit_name(args.vit_size, args.model_name or None)
    vit_npz = args.vit_npz or VIT_NPZ_PATHS[args.vit_size]
    target_layers = [item.strip() for item in args.target_layers.split(",") if item.strip()]

    run_args = {
        **vars(args),
        "resolved_model_name": model_name,
        "resolved_vit_npz": vit_npz,
        "resolved_target_layers": target_layers,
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
    )
    save_json(output_dir / "classes.json", data["classes"])

    model, replaced = build_vit_vmole(
        num_classes=data["num_classes"],
        vit_size=args.vit_size,
        model_name=model_name,
        vit_npz=vit_npz,
        pretrained_num_classes=args.pretrained_num_classes,
        target_layers=target_layers,
        target_blocks=args.target_blocks,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        num_experts=args.num_experts,
        dropout=args.lora_dropout,
        router_input_detach=args.router_input_detach,
        expert_capacity_coef=args.expert_capacity_coef,
        freeze_base=True,
        train_head=True,
        train_norm=args.train_norm,
    )
    model.to(device)
    assert_vmole_trainable_policy(model)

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
    print(f"replaced_layers={len(replaced)}")
    for name in replaced:
        print(f"  - {name}")
    print(f"total_params={total_params:,}")
    print(f"trainable_params={trainable_params:,}")
    print(f"trainable_ratio={trainable_ratio:.6f}")

    save_json(
        output_dir / "model_summary.json",
        {
            "model_name": model_name,
            "vit_npz": vit_npz,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": trainable_ratio,
            "replaced_layers": replaced,
            "forward_flops_profile": flop_profile,
        },
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(
        model,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        lora_plus=args.lora_plus,
        lora_plus_coef=args.lora_plus_coef,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )
    scaler = _make_scaler(device, enabled=bool(args.amp and device.type == "cuda"))

    best_val_acc = -1.0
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
            num_experts=args.num_experts,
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
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "args": run_args,
            "classes": data["classes"],
            "class_to_idx": data["class_to_idx"],
            "replaced_layers": replaced,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "val_acc": val_acc,
        }
        torch.save(ckpt, output_dir / "last.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, best_path)
            print(f"[best] epoch={epoch}, val_acc={best_val_acc:.4f}")

    print("best checkpoint로 test를 평가합니다.")
    ckpt = _load_checkpoint(best_path, device)
    model.load_state_dict(ckpt["model"], strict=True)

    sync_device(device)
    merge_start_time = time.perf_counter()
    if args.merge_method != "none":
        print(f"test 전 V-MoLE를 nn.Linear로 merge합니다: {args.merge_method}")
    merge_collection_summary = {}
    if args.merge_method == "data_10pct":
        merge_loader = data[args.merge_data_split]
        merge_collection_summary = collect_router_distribution_for_merge(
            model=model,
            loader=merge_loader,
            device=device,
            args=args,
        )

    merge_summary = merge_vmole_into_linear(
        model,
        merge_method=args.merge_method,
        svd_rank=args.merge_svd_rank,
    )
    if merge_collection_summary:
        merge_summary["merge_data_collection"] = merge_collection_summary
    merge_summary["total_params_after_merge"] = count_parameters(model)
    merge_summary["trainable_params_after_merge"] = count_parameters(
        model,
        trainable_only=True,
    )
    sync_device(device)
    merge_time_sec = time.perf_counter() - merge_start_time
    merge_summary["merge_time_sec"] = merge_time_sec
    save_json(output_dir / "merge_summary.json", merge_summary)
    print(
        "merged_layers="
        f"{merge_summary['num_merged_layers']}, "
        "vmole_after_merge="
        f"{merge_summary['num_vmole_after_merge']}, "
        "total_params_after_merge="
        f"{merge_summary['total_params_after_merge']:,}"
    )

    sync_device(device)
    test_start_time = time.perf_counter()
    test_metrics = evaluate(
        model=model,
        loader=data["test"],
        criterion=criterion,
        device=device,
        split_name="test",
        num_experts=args.num_experts,
        max_batches=args.max_eval_batches,
    )
    sync_device(device)
    test_time_sec = time.perf_counter() - test_start_time
    test_metrics["test_time_sec"] = test_time_sec
    save_json(output_dir / "test_metrics.json", test_metrics)
    print(test_metrics)

    merged_flop_profile = {
        "enabled": False,
        "available": False,
        "reason": "skip_flop_profile=True",
    }
    if not args.skip_flop_profile:
        print("merge 후 forward FLOPs를 추정합니다.")
        merged_flop_profile = profile_forward_flops(
            model=model,
            image_size=args.image_size,
            batch_size=args.flop_profile_batch_size,
            device=device,
            use_amp=bool(args.amp),
        )

    sync_device(device)
    total_time_sec = time.perf_counter() - run_start_time
    measured_time_sec = time.perf_counter() - measured_start_time
    final_memory = memory_summary(device)
    runtime_summary = {
        "method": "vmole",
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "dataset_sizes": data["sizes"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_ratio": trainable_ratio,
        "total_params_after_merge": int(merge_summary["total_params_after_merge"]),
        "trainable_params_after_merge": int(merge_summary["trainable_params_after_merge"]),
        "forward_flops_profile": flop_profile,
        "merged_forward_flops_profile": merged_flop_profile,
        "time_sec": {
            "total_including_setup_and_profiles": total_time_sec,
            "measured_after_initial_profile": measured_time_sec,
            "train": train_time_total,
            "validation": val_time_total,
            "merge": merge_time_sec,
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
    print(
        "runtime_summary: "
        f"total={total_time_sec:.2f}s, "
        f"train={train_time_total:.2f}s, "
        f"val={val_time_total:.2f}s, "
        f"merge={merge_time_sec:.2f}s, "
        f"test={test_time_sec:.2f}s"
    )
    print(
        "memory_summary: "
        f"cpu_max_rss={final_memory['cpu_max_rss_mb']:.1f}MB, "
        f"cuda_peak_allocated={final_memory['cuda_max_memory_allocated_mb']}MB, "
        f"cuda_peak_reserved={final_memory['cuda_max_memory_reserved_mb']}MB"
    )


if __name__ == "__main__":
    main()
