# LoRA ViT Baseline

이 폴더는 VTAB-1k 전체 dataset에서 ViT + 단일 LoRA adapter를 학습하기 위한 baseline 코드입니다.
VanilaViT와 같은 VTAB split, timm ViT, Google ImageNet-21k `.npz` checkpoint, validation best 후 test 평가 protocol을 사용합니다.

기존 ViT backbone은 고정하고, 지정한 FFN Linear layer에 붙인 LoRA A/B와 classifier head만 기본적으로 학습합니다.

## 구조

```text
LoRA/
├── README.md
├── requirements.txt
├── train
│   ├── __init__.py
│   └── vtab.py
└── loravit
    ├── __init__.py
    ├── data.py
    ├── layers.py
    ├── modeling.py
    ├── patch.py
    └── utils.py
```

주요 파일은 다음과 같습니다.

- `loravit/layers.py`: `base Linear + LoRA B A` 계산을 수행하는 `LoraLinear`입니다.
- `loravit/patch.py`: timm ViT의 `blocks.{i}.mlp.fc1`, `blocks.{i}.mlp.fc2`를 `LoraLinear`로 교체합니다.
- `loravit/modeling.py`: ViT-Base/Large를 만들고 Google `.npz` checkpoint를 로드한 뒤 LoRA를 삽입합니다.
- `loravit/data.py`: VTAB-1k `train800`, `val200`, `test` split을 읽습니다.
- `train/vtab.py`: VTAB-1k 단일/여러/전체 dataset 학습과 평가를 수행합니다.

## 설치

현재 코드는 `vmoe` conda 환경에서 실행하는 것을 기준으로 합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/LoRA
python -m pip install -r requirements.txt
```

## 지원 ViT Checkpoint

```python
VIT_MODEL_NAMES = {
    "base": "vit_base_patch16_224",
    "large": "vit_large_patch16_224",
}

VIT_NPZ_PATHS = {
    "base": "/home/xyzysh/work/ACCV/pretest/checkpoints/vit_imagenet21k/ViT-B_16.npz",
    "large": "/home/xyzysh/work/ACCV/pretest/checkpoints/vit_imagenet21k/ViT-L_16.npz",
}
```

## 단일 Dataset 실행

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/LoRA

python -m train.vtab \
  --dataset dtd \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir runs/vtab1k_dtd_vit_base_lora_r8_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 8 \
  --lora-alpha 16 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp
```

## 전체 VTAB-1k 실행

ViT-Base 전체 dataset 실행입니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/LoRA

python -m train.vtab \
  --dataset all \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_lora_base_r8_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 8 \
  --lora-alpha 16 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp \
  --skip-existing
```

ViT-Large 전체 dataset 실행입니다. VRAM이 부족하면 `--batch-size`를 줄이면 됩니다.

```bash
python -m train.vtab \
  --dataset all \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_lora_large_r8_seed1 \
  --vit-size large \
  --epochs 30 \
  --batch-size 16 \
  --num-workers 4 \
  --rank 8 \
  --lora-alpha 16 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp \
  --skip-existing
```

일부 dataset만 실행하려면 `--datasets`에 쉼표로 적습니다.

```bash
python -m train.vtab \
  --datasets dtd,eurosat,svhn \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_lora_subset_base_r8_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --rank 8 \
  --lora-alpha 16 \
  --amp \
  --skip-existing
```

## LoRA 설정

기본 설정은 모든 transformer block의 FFN 두 Linear layer에 LoRA를 붙입니다.

```bash
--target-layers mlp.fc1,mlp.fc2
--target-blocks all
```

ViT-Base의 뒤 절반 block에만 붙이려면 다음처럼 지정합니다.

```bash
--target-blocks 6,7,8,9,10,11
```

ViT-Large의 뒤 절반 block은 다음과 같습니다.

```bash
--target-blocks 12,13,14,15,16,17,18,19,20,21,22,23
```

LoRA+ 방식으로 B 행렬 학습률을 A 행렬보다 크게 두려면 다음 옵션을 추가합니다.

```bash
--LoRA_plus \
--LoRA_plus_coef 16
```

## Checkpoint 저장 정책

기본 `--checkpoint-mode adapter`는 `best.pt`, `last.pt` 파일 이름을 유지하되 LoRA/head/norm 학습 parameter만 저장합니다.
frozen ViT backbone은 Google `.npz`에서 다시 로드하므로, dataset마다 전체 ViT를 중복 저장하지 않아도 됩니다.

전체 모델 state dict를 저장하고 싶으면 다음 옵션을 사용합니다.

```bash
--checkpoint-mode full
```

디스크가 부족해 checkpoint를 전혀 저장하지 않고 test만 수행하려면 다음 옵션을 사용합니다.

```bash
--checkpoint-mode none
```

이 경우에도 `args.json`, `config.json`, `log.csv`, `runtime_summary.json`, `test_metrics.json`, `plots/*.svg`, `summary.json`은 저장됩니다.

## 출력 파일

dataset별 output 폴더에는 VanilaViT와 유사한 파일이 저장됩니다.

- `args.json`: 실행 인자와 실제 사용한 checkpoint/model 이름
- `config.json`: dataset/model/LoRA/optimization/result/artifact를 묶은 실험 config와 최종 결과 요약
- `classes.json`: class 목록
- `model_summary.json`: parameter 수, LoRA layer 목록, FLOPs profile
- `log.csv`: epoch별 train/val metric, learning rate, 시간, RAM/VRAM peak
- `best.pt`: validation accuracy가 가장 높은 checkpoint
- `last.pt`: 마지막 epoch checkpoint
- `runtime_summary.json`: 전체/학습/검증/test 시간, peak RAM/VRAM, forward FLOPs 추정치
- `test_metrics.json`: best checkpoint로 평가한 test metric
- `plots/accuracy.svg`: train/validation accuracy 그래프
- `plots/loss.svg`: train/validation loss 그래프
- `plots/learning_rate.svg`: optimizer group별 learning rate 그래프
- `plots/time.svg`: epoch별 train/validation/전체 시간 그래프
- `plots/memory.svg`: epoch별 RAM/VRAM peak 그래프

`--dataset all` 또는 `--datasets`로 여러 dataset을 실행하면 `--output-root` 아래에 다음 파일이 추가됩니다.

- `selected_datasets.json`: 실제 실행 대상으로 선택된 dataset 목록
- `summary.csv`: dataset별 best validation accuracy, test accuracy, 시간, VRAM 요약
- `summary.json`: dataset별 상세 요약

## Smoke Test

코드 경로만 빠르게 확인하려면 다음처럼 실행합니다.

```bash
python -m train.vtab \
  --dataset dtd \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir /tmp/loravit_dtd_smoke \
  --epochs 1 \
  --batch-size 1 \
  --num-workers 0 \
  --max-train-batches 1 \
  --max-eval-batches 1 \
  --skip-flop-profile
```
