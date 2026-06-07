from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from vmole.data import DTD_DEFAULT_ROOT, build_dtd_dataloaders
from vmole.modeling import VIT_NPZ_PATHS, build_vit_vmole, resolve_vit_name
from vmole.patch import (
    assert_vmole_trainable_policy,
    vmole_aux_losses,
    vmole_router_stats,
)
from vmole.utils import (
    append_csv,
    count_parameters,
    make_optimizer,
    optimizer_lr_summary,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DTD에서 ViT + V-MoLE를 학습합니다.")

    parser.add_argument("--data-root", type=str, default=DTD_DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=str, default="runs/dtd_vit_base_vmole")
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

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
        freeze_base=True,
        train_head=True,
        train_norm=args.train_norm,
    )
    model.to(device)
    assert_vmole_trainable_policy(model)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)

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

    save_json(
        output_dir / "model_summary.json",
        {
            "model_name": model_name,
            "vit_npz": vit_npz,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "replaced_layers": replaced,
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

    for epoch in range(1, args.epochs + 1):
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
        val_metrics = evaluate(
            model=model,
            loader=data["val"],
            criterion=criterion,
            device=device,
            split_name="val",
            num_experts=args.num_experts,
            max_batches=args.max_eval_batches,
        )
        lr_summary = optimizer_lr_summary(optimizer)

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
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

    test_metrics = evaluate(
        model=model,
        loader=data["test"],
        criterion=criterion,
        device=device,
        split_name="test",
        num_experts=args.num_experts,
        max_batches=args.max_eval_batches,
    )
    save_json(output_dir / "test_metrics.json", test_metrics)
    print(test_metrics)


if __name__ == "__main__":
    main()
