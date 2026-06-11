from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from vmole.data import DTD_DEFAULT_ROOT, VTAB1K_DEFAULT_ROOT, build_dtd_dataloaders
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

from .modeling import VIT_NPZ_PATHS, build_vit_mora, resolve_vit_name
from .patch import (
    assert_learned_coeff_policy,
    assert_mora_trainable_policy,
    make_learned_coeff_optimizer,
    merge_mora_into_linear,
    mora_aux_losses,
    mora_router_stats,
    prepare_learned_coeff_training,
    reset_mora_router_distributions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DTD에서 ViT + Micro-LoRA Basis Merge를 학습합니다.")

    parser.add_argument("--data-root", type=str, default=VTAB1K_DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=str, default="vtab1k_dtd_vit_base_mora_learned_coeff")
    parser.add_argument("--dataset-protocol", type=str, default="vtab1k", choices=["official", "vtab1k"])
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "trainval"])
    parser.add_argument("--mean-std", type=str, default="google", choices=["google", "imagenet"])

    parser.add_argument("--vit-size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--vit-npz", type=str, default="")
    parser.add_argument("--pretrained-num-classes", type=int, default=21843)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-layers", type=str, default="mlp.fc1,mlp.fc2")
    parser.add_argument("--target-blocks", type=str, default="all")
    parser.add_argument("--router-input-detach", action="store_true")
    parser.add_argument(
        "--router-beta-prior",
        action="store_true",
        help="router logits에 layer별 merge beta logits를 더해 train-time routing과 test-time merge를 맞춥니다.",
    )
    parser.add_argument(
        "--expert-capacity-coef",
        type=float,
        default=1.25,
        help="expert별 capacity를 ceil(total_tokens / num_experts * coef)로 정합니다. 0이면 capacity를 끕니다.",
    )
    parser.add_argument(
        "--merge-method",
        type=str,
        default="learned_coeff",
        choices=["learned_coeff", "router_running", "none"],
        help="test 전 Micro-LoRA를 plain FFN Linear로 병합하는 방법입니다.",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--merge-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--merge-lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--merge-weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--balance-coef", type=float, default=0.02)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument(
        "--merge-align-coef",
        type=float,
        default=0.0,
        help="batch 평균 router 분포와 softmax(beta)를 맞추는 KL loss 계수입니다.",
    )
    parser.add_argument(
        "--router-residual-coef",
        type=float,
        default=0.0,
        help="beta prior에서 벗어나는 token_router logits의 L2 penalty 계수입니다.",
    )
    parser.add_argument(
        "--merge-coeff-init",
        type=str,
        default="running",
        choices=["running", "beta_prior"],
        help="2단계 learned_coeff beta/gamma 초기화 방법입니다.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--merge-grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--train-norm", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--skip-flop-profile", action="store_true")
    parser.add_argument("--flop-profile-batch-size", type=int, default=1)

    return parser.parse_args()


def _autocast_context(device: torch.device, enabled: bool):
    # PyTorch 버전 차이를 피하려고 autocast 호출을 한 곳에 모읍니다.
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _make_scaler(device: torch.device, enabled: bool):
    # CUDA가 아닐 때는 scaler를 비활성화한 채 같은 코드 경로를 유지합니다.
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except TypeError:
        return torch.amp.GradScaler(enabled=enabled)


def _load_checkpoint(path: Path, device: torch.device):
    # 로컬 학습 checkpoint를 통째로 다시 읽습니다.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _resolve_mora_output_dir(raw_output_dir: str) -> Path:
    """상대 경로 output은 항상 mora_output 아래로 보냅니다."""
    path = Path(raw_output_dir).expanduser()
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "mora_output":
        return path
    return Path("mora_output") / path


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
    reset_mora_router_distributions(model)

    total_loss = 0.0
    total_ce = 0.0
    total_balance = 0.0
    total_entropy = 0.0
    total_align = 0.0
    total_router_residual = 0.0
    total_correct = 0
    total_count = 0
    use_amp = bool(args.amp and device.type == "cuda")

    progress = tqdm(loader, desc=f"mora train {epoch:03d}", ncols=120)
    for step, (images, targets) in enumerate(progress):
        if args.max_train_batches > 0 and step >= args.max_train_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, use_amp):
            logits = model(images)
            ce_loss = criterion(logits, targets)
            aux = mora_aux_losses(model)
            loss = (
                ce_loss
                + args.balance_coef * aux["balance"]
                + args.entropy_coef * aux["entropy"]
                + args.merge_align_coef * aux["align"]
                + args.router_residual_coef * aux["router_residual"]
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
        total_loss += float(loss.item()) * batch_size
        total_ce += float(ce_loss.item()) * batch_size
        total_balance += float(aux["balance"].item()) * batch_size
        total_entropy += float(aux["entropy"].item()) * batch_size
        total_align += float(aux["align"].item()) * batch_size
        total_router_residual += float(aux["router_residual"].item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_count += batch_size

        stats = mora_router_stats(model)
        postfix = {
            "loss": f"{total_loss / max(total_count, 1):.4f}",
            "ce": f"{total_ce / max(total_count, 1):.4f}",
            "acc": f"{total_correct / max(total_count, 1):.4f}",
        }
        if "capacity_dropped_frac" in stats:
            postfix["drop"] = f"{stats['capacity_dropped_frac']:.3f}"
        if args.merge_align_coef > 0:
            postfix["align"] = f"{float(aux['align'].item()):.3f}"
        progress.set_postfix(postfix)

    return {
        "train_loss": total_loss / max(total_count, 1),
        "train_ce": total_ce / max(total_count, 1),
        "train_balance_loss": total_balance / max(total_count, 1),
        "train_entropy_loss": total_entropy / max(total_count, 1),
        "train_merge_align_loss": total_align / max(total_count, 1),
        "train_router_residual_loss": total_router_residual / max(total_count, 1),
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

        stats = mora_router_stats(model)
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


def train_learned_coeff(
    model: nn.Module,
    data: dict,
    criterion,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[dict, float, float]:
    """best MoRA checkpoint 위에서 beta/gamma만 짧게 학습합니다."""
    init_summary = prepare_learned_coeff_training(
        model,
        init_method=args.merge_coeff_init,
    )
    assert_learned_coeff_policy(model)

    if args.merge_epochs <= 0:
        return {
            "enabled": True,
            "epochs": 0,
            "best_val_acc": None,
            "init": init_summary,
        }, 0.0, 0.0

    optimizer = make_learned_coeff_optimizer(
        model,
        lr=args.merge_lr,
        weight_decay=args.merge_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.merge_epochs)
    scaler = _make_scaler(device, enabled=bool(args.amp and device.type == "cuda"))
    use_amp = bool(args.amp and device.type == "cuda")
    best_val_acc = -1.0
    best_path = output_dir / "merge_coeff_best.pt"
    merge_train_time = 0.0
    merge_val_time = 0.0

    for epoch in range(1, args.merge_epochs + 1):
        sync_device(device)
        train_start = time.perf_counter()

        # backbone dropout을 끄기 위해 eval 모드로 두되, beta/gamma gradient는 그대로 계산합니다.
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        progress = tqdm(data["train"], desc=f"merge beta/gamma {epoch:03d}", ncols=120)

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
            if args.merge_grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad],
                    args.merge_grad_clip,
                )
            scaler.step(optimizer)
            scaler.update()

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

        sync_device(device)
        train_time = time.perf_counter() - train_start
        merge_train_time += train_time

        val_start = time.perf_counter()
        val_metrics = evaluate(
            model,
            data["val"],
            criterion,
            device,
            split_name="merge_val",
            num_experts=args.num_experts,
            max_batches=args.max_eval_batches,
        )
        sync_device(device)
        val_time = time.perf_counter() - val_start
        merge_val_time += val_time
        lr_summary = optimizer_lr_summary(optimizer)

        row = {
            "merge_epoch": epoch,
            "merge_train_loss": total_loss / max(total_count, 1),
            "merge_train_acc": total_correct / max(total_count, 1),
            **val_metrics,
            "merge_train_time_sec": train_time,
            "merge_val_time_sec": val_time,
            **lr_summary,
        }
        append_csv(output_dir / "merge_coeff_log.csv", row)

        val_acc = float(val_metrics["merge_val_acc"])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "init_summary": init_summary,
                },
                best_path,
            )
            print(f"[merge best] epoch={epoch}, val_acc={best_val_acc:.4f}")

        scheduler.step()

    ckpt = _load_checkpoint(best_path, device)
    model.load_state_dict(ckpt["model"], strict=True)

    return {
        "enabled": True,
        "epochs": int(args.merge_epochs),
        "best_val_acc": float(best_val_acc),
        "init": init_summary,
    }, merge_train_time, merge_val_time


def main() -> None:
    run_start_time = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)

    if args.dataset_protocol == "vtab1k" and args.data_root == DTD_DEFAULT_ROOT:
        args.data_root = VTAB1K_DEFAULT_ROOT
    if args.expert_capacity_coef < 0.0:
        raise ValueError("expert_capacity_coef는 0 이상이어야 합니다.")
    if args.merge_epochs < 0:
        raise ValueError("merge_epochs는 0 이상이어야 합니다.")
    if args.merge_align_coef < 0.0:
        raise ValueError("merge_align_coef는 0 이상이어야 합니다.")
    if args.router_residual_coef < 0.0:
        raise ValueError("router_residual_coef는 0 이상이어야 합니다.")
    if args.merge_coeff_init == "beta_prior" and not args.router_beta_prior:
        raise ValueError("merge_coeff_init=beta_prior는 --router-beta-prior와 함께 사용해야 합니다.")

    output_dir = _resolve_mora_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = resolve_vit_name(args.vit_size, args.model_name or None)
    vit_npz = args.vit_npz or VIT_NPZ_PATHS[args.vit_size]
    target_layers = [item.strip() for item in args.target_layers.split(",") if item.strip()]
    run_args = {
        **vars(args),
        "output_dir": str(output_dir),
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

    model, replaced = build_vit_mora(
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
        use_router_beta_prior=args.router_beta_prior,
        train_head=True,
        train_norm=args.train_norm,
    )
    model.to(device)
    assert_mora_trainable_policy(model, train_merge_beta=args.router_beta_prior)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    trainable_ratio = float(trainable_params) / float(max(total_params, 1))

    flop_profile = {"enabled": False, "available": False, "reason": "skip_flop_profile=True"}
    if not args.skip_flop_profile:
        print("MoRA forward FLOPs를 추정합니다.")
        flop_profile = profile_forward_flops(
            model,
            image_size=args.image_size,
            batch_size=args.flop_profile_batch_size,
            device=device,
            use_amp=bool(args.amp),
        )
        if flop_profile.get("available"):
            print(f"forward_gflops_per_sample={float(flop_profile['forward_gflops_per_sample']):.4f}")

    reset_runtime_peaks(device)
    measured_start_time = time.perf_counter()

    print(f"device={device}")
    print(f"dataset_sizes={data['sizes']}")
    print(f"num_classes={data['num_classes']}")
    print(f"model={model_name}")
    print(f"vit_npz={vit_npz}")
    print(f"output_dir={output_dir}")
    print(f"replaced_layers={len(replaced)}")
    print(f"total_params={total_params:,}")
    print(f"trainable_params={trainable_params:,}")
    print(f"trainable_ratio={trainable_ratio:.6f}")

    save_json(
        output_dir / "model_summary.json",
        {
            "method": "mora_micro_lora_basis",
            "model_name": model_name,
            "vit_npz": vit_npz,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": trainable_ratio,
            "replaced_layers": replaced,
            "rank": int(args.rank),
            "num_experts": int(args.num_experts),
            "expert_capacity_coef": float(args.expert_capacity_coef),
            "router_beta_prior": bool(args.router_beta_prior),
            "merge_align_coef": float(args.merge_align_coef),
            "router_residual_coef": float(args.router_residual_coef),
            "merge_coeff_init": args.merge_coeff_init,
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = _make_scaler(device, enabled=bool(args.amp and device.type == "cuda"))

    best_val_acc = -1.0
    best_path = output_dir / "best.pt"
    train_time_total = 0.0
    val_time_total = 0.0

    for epoch in range(1, args.epochs + 1):
        train_start = time.perf_counter()
        train_metrics = train_one_epoch(model, data["train"], criterion, optimizer, scaler, device, args, epoch)
        sync_device(device)
        train_time = time.perf_counter() - train_start
        train_time_total += train_time

        val_start = time.perf_counter()
        val_metrics = evaluate(
            model,
            data["val"],
            criterion,
            device,
            split_name="val",
            num_experts=args.num_experts,
            max_batches=args.max_eval_batches,
        )
        sync_device(device)
        val_time = time.perf_counter() - val_start
        val_time_total += val_time
        lr_summary = optimizer_lr_summary(optimizer)
        mem = memory_summary(device)

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "train_time_sec": train_time,
            "val_time_sec": val_time,
            "cpu_max_rss_mb": mem["cpu_max_rss_mb"],
            "cuda_max_memory_allocated_mb": mem["cuda_max_memory_allocated_mb"],
            "cuda_max_memory_reserved_mb": mem["cuda_max_memory_reserved_mb"],
            "lr": lr_summary.get("lr_adapter", 0.0),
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

    print("best checkpoint를 로드합니다.")
    ckpt = _load_checkpoint(best_path, device)
    model.load_state_dict(ckpt["model"], strict=True)

    merge_coeff_summary = {"enabled": False}
    merge_coeff_train_time = 0.0
    merge_coeff_val_time = 0.0
    if args.merge_method == "learned_coeff":
        print("beta/gamma learned_coeff merge 학습을 시작합니다.")
        merge_coeff_summary, merge_coeff_train_time, merge_coeff_val_time = train_learned_coeff(
            model=model,
            data=data,
            criterion=criterion,
            device=device,
            args=args,
            output_dir=output_dir,
        )

    sync_device(device)
    merge_start_time = time.perf_counter()
    if args.merge_method != "none":
        print(f"test 전 Micro-LoRA를 nn.Linear로 merge합니다: {args.merge_method}")
    merge_summary = merge_mora_into_linear(model, merge_method=args.merge_method)
    merge_summary["learned_coeff_training"] = merge_coeff_summary
    merge_summary["total_params_after_merge"] = count_parameters(model)
    merge_summary["trainable_params_after_merge"] = count_parameters(model, trainable_only=True)
    sync_device(device)
    merge_time_sec = time.perf_counter() - merge_start_time
    merge_summary["merge_time_sec"] = merge_time_sec
    save_json(output_dir / "merge_summary.json", merge_summary)

    print(
        "merged_layers="
        f"{merge_summary['num_merged_layers']}, "
        "mora_after_merge="
        f"{merge_summary['num_mora_after_merge']}, "
        "total_params_after_merge="
        f"{merge_summary['total_params_after_merge']:,}"
    )

    test_start = time.perf_counter()
    test_metrics = evaluate(
        model,
        data["test"],
        criterion,
        device,
        split_name="test",
        num_experts=args.num_experts,
        max_batches=args.max_eval_batches,
    )
    sync_device(device)
    test_time = time.perf_counter() - test_start
    test_metrics["test_time_sec"] = test_time
    save_json(output_dir / "test_metrics.json", test_metrics)
    print(test_metrics)

    merged_flop_profile = {"enabled": False, "available": False, "reason": "skip_flop_profile=True"}
    if not args.skip_flop_profile:
        print("merge 후 forward FLOPs를 추정합니다.")
        merged_flop_profile = profile_forward_flops(
            model,
            image_size=args.image_size,
            batch_size=args.flop_profile_batch_size,
            device=device,
            use_amp=bool(args.amp),
        )

    total_time = time.perf_counter() - run_start_time
    measured_time = time.perf_counter() - measured_start_time
    final_memory = memory_summary(device)
    runtime_summary = {
        "method": "mora_micro_lora_basis",
        "device": str(device),
        "epochs": int(args.epochs),
        "merge_epochs": int(args.merge_epochs),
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
            "total_including_setup_and_profiles": total_time,
            "measured_after_initial_profile": measured_time,
            "adapter_train": train_time_total,
            "adapter_validation": val_time_total,
            "merge_coeff_train": merge_coeff_train_time,
            "merge_coeff_validation": merge_coeff_val_time,
            "merge_materialize": merge_time_sec,
            "test": test_time,
        },
        "memory": final_memory,
    }
    save_json(output_dir / "runtime_summary.json", runtime_summary)

    print(
        "runtime_summary: "
        f"total={total_time:.2f}s, "
        f"adapter_train={train_time_total:.2f}s, "
        f"merge_coeff_train={merge_coeff_train_time:.2f}s, "
        f"merge={merge_time_sec:.2f}s, "
        f"test={test_time:.2f}s"
    )
    print(
        "memory_summary: "
        f"cpu_max_rss={final_memory['cpu_max_rss_mb']:.1f}MB, "
        f"cuda_peak_allocated={final_memory['cuda_max_memory_allocated_mb']}MB, "
        f"cuda_peak_reserved={final_memory['cuda_max_memory_reserved_mb']}MB"
    )


if __name__ == "__main__":
    main()
