# VanilaViT

VanilaViT는 V-MoLE와 같은 DTD split, timm ViT, Google ImageNet-21k `.npz` checkpoint, validation best 후 test 평가 protocol로 ViT 전체 fine-tuning을 실행하기 위한 baseline 코드입니다.

이 baseline은 adapter를 붙이지 않습니다. ViT backbone과 classifier head를 모두 학습합니다.

## 구조

```text
VanilaViT/
├── README.md
├── requirements.txt
├── train
│   ├── __init__.py
│   ├── dtd.py
│   └── vtab.py
└── vanilavit
    ├── __init__.py
    ├── data.py
    ├── modeling.py
    └── utils.py
```

## 설치

현재 코드는 `vmoe` conda 환경에서 실행하는 것을 기준으로 합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/VanilaViT
python -m pip install -r requirements.txt
```

## DTD Full Fine-Tuning

V-MoLE와 비교하기 좋은 기본 명령입니다. 같은 DTD split과 같은 `google` normalization을 사용합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/VanilaViT

python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size base \
  --output-dir runs/dtd_vit_base_full \
  --split-id 1 \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --amp
```

## VTAB-1k DTD Full Fine-Tuning

VTAB-1k DTD는 `train800`, `val200`, `test` split을 사용합니다. V-MoLE의 `--dataset-protocol vtab1k` 실험과 같은 조건으로 비교할 때는 아래 명령을 사용합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/VanilaViT

python -m train.dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --vit-size base \
  --output-dir runs/vtab1k_dtd_vit_base_full \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --amp
```

`--train-split trainval`을 주면 train800+val200 총 1000장으로 학습합니다. 이 경우 validation best 선택의 의미가 달라지므로, 800/200 protocol 결과와 분리해서 기록하는 것을 권장합니다.

기존 vanilla fine-tuning 실험과 더 비슷하게 ImageNet normalization을 사용하고 싶으면 다음 옵션을 추가합니다.

```bash
--mean-std imagenet
```

## VTAB-1k 전체 Dataset Full Fine-Tuning

DTD뿐 아니라 `/home/xyzysh/work/data/VTAB-1k` 아래의 VTAB-1k dataset을 공통 entrypoint로 실행할 수 있습니다.
사용 가능한 dataset 이름은 다음과 같습니다.

```text
caltech101, cifar, clevr_count, clevr_dist, diabetic_retinopathy,
dmlab, dsprites_loc, dsprites_ori, dtd, eurosat, kitti,
oxford_flowers102, oxford_iiit_pet, patch_camelyon, resisc45,
smallnorb_azi, smallnorb_ele, sun397, svhn
```

dataset 하나만 실행하려면 `--dataset`으로 이름을 지정합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/VanilaViT

python -m train.vtab \
  --dataset svhn \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir runs/vtab1k_svhn_vit_base_full_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp
```

몇 개만 묶어서 실행하려면 `--datasets`에 쉼표로 적습니다.

```bash
python -m train.vtab \
  --datasets dtd,eurosat,svhn \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_full_subset_seed1 \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp \
  --skip-existing
```

전체 dataset을 순차 실행하려면 `--dataset all`을 사용합니다. dataset별 결과는 `--output-root/{dataset_name}` 아래에 저장되고, 전체 요약은 `--output-root/summary.csv`와 `--output-root/summary.json`에 모입니다.

```bash
python -m train.vtab \
  --dataset all \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_full_all_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --seed 1 \
  --amp \
  --skip-existing
```

`--skip-existing`은 이미 `test_metrics.json`이 있는 dataset을 건너뜁니다. 전체 실행이 중간에 끊겼을 때 이어서 돌리기 좋습니다.

## Structured Task Augmentation Ablation

기본 train transform은 `RandomResizedCrop + RandomHorizontalFlip`을 사용합니다. 그러나 `dsprites_loc`, `dsprites_ori`, `clevr_dist`처럼 위치, 방향, 거리 cue가 label인 structured task에서는 augmentation이 label 의미를 깨뜨릴 수 있습니다.

이 경우 `--augmentation off`를 사용하면 train transform도 eval transform과 같은 `Resize + CenterCrop`만 사용합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/VanilaViT

python -m train.vtab \
  --datasets dsprites_loc,dsprites_ori,clevr_dist \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_structured_noaug_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --augmentation off \
  --seed 1 \
  --amp \
  --skip-existing
```

기존 augmentation 설정과 직접 비교하려면 같은 세 dataset을 `--augmentation on`으로 별도 output에 저장합니다.

```bash
python -m train.vtab \
  --datasets dsprites_loc,dsprites_ori,clevr_dist \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-root runs/vtab1k_structured_aug_on_seed1 \
  --vit-size base \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 2e-5 \
  --head-lr 1e-3 \
  --weight-decay 0.05 \
  --label-smoothing 0.1 \
  --augmentation on \
  --seed 1 \
  --amp \
  --skip-existing
```

빠르게 코드 경로만 확인하는 smoke run은 다음처럼 실행할 수 있습니다.

```bash
python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size base \
  --output-dir /tmp/vanilavit_dtd_smoke \
  --epochs 1 \
  --batch-size 1 \
  --num-workers 0 \
  --max-train-batches 1 \
  --max-eval-batches 1
```

## V-MoLE와 비교할 때 맞춰야 할 인자

두 실험을 같은 선에서 보려면 아래 인자를 동일하게 맞추는 것을 권장합니다.

- `--data-root`
- `--split-id`
- `--train-split`
- `--mean-std`
- `--augmentation`
- `--vit-size`
- `--image-size`
- `--epochs`
- `--batch-size`
- `--num-workers`
- `--weight-decay`
- `--label-smoothing`

학습률은 full fine-tuning과 adapter fine-tuning의 안정 구간이 다르므로 보통 다르게 둡니다. 이 baseline의 기본값은 backbone `2e-5`, head `1e-3`입니다.

## 출력 파일

학습이 끝나면 `--output-dir` 아래에 다음 파일이 저장됩니다.

- `args.json`: 실행 인자와 실제 사용한 checkpoint/model 이름
- `config.json`: dataset/model/optimization/result/artifact를 묶은 실험 config와 최종 결과 요약
- `classes.json`: DTD class 목록
- `model_summary.json`: 전체 parameter 수와 학습 parameter 수
- `log.csv`: epoch별 train/val metric, optimizer group별 학습률, epoch 시간, RAM/VRAM peak
- `best.pt`: validation accuracy가 가장 높은 checkpoint
- `last.pt`: 마지막 epoch checkpoint
- `runtime_summary.json`: 전체/학습/검증/test 시간, peak RAM/VRAM, forward FLOPs 추정치, trainable parameter 비율
- `test_metrics.json`: best checkpoint로 평가한 test metric
- `plots/accuracy.svg`: train/validation accuracy 그래프
- `plots/loss.svg`: train/validation loss 그래프
- `plots/learning_rate.svg`: optimizer group별 learning rate 그래프
- `plots/time.svg`: epoch별 train/validation/전체 시간 그래프
- `plots/memory.svg`: epoch별 RAM/VRAM peak 그래프

`python -m train.vtab --dataset all` 또는 `--datasets`로 여러 dataset을 실행하면 추가로 `--output-root` 아래에 다음 파일이 저장됩니다.

- `selected_datasets.json`: 실제 실행 대상으로 선택된 dataset 목록
- `summary.csv`: dataset별 best validation accuracy, test accuracy, 시간, VRAM 요약
- `summary.json`: dataset별 상세 요약

FLOPs 추정은 PyTorch profiler의 `with_flops=True`를 사용합니다. profiler 오버헤드를 빼고 싶으면 다음 옵션을 사용합니다.

```bash
--skip-flop-profile
```
