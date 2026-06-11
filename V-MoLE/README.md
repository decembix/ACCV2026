# V-MoLE

V-MoLE는 ViT의 FFN Linear layer 위에 붙이는 capacity-aware MoE-LoRA adapter입니다.
하나의 V-MoLE adapter는 하나의 router와 4개의 LoRA expert를 가지며, 각 expert는 `A` 행렬과 `B` 행렬로 구성됩니다.

Router는 token별 softmax 확률을 만들고, 기본 설정에서는 top-1 expert에만 token을 보냅니다. 각 expert는 `ceil(total_tokens / num_experts * expert_capacity_coef)`개 token까지만 받고, capacity를 초과한 token은 LoRA delta 없이 기존 FFN 경로만 통과합니다. 기본 `expert_capacity_coef`는 `1.5`입니다.

## 구조

```text
V-MoLE/
├── README.md
├── requirements.txt
├── mora
│   ├── __init__.py
│   ├── layers.py
│   ├── modeling.py
│   ├── patch.py
│   └── train_dtd.py
├── train
│   ├── dtd.py
│   ├── eurosat.py
│   ├── flowers.py
│   └── pets.py
└── vmole
    ├── __init__.py
    ├── data.py
    ├── layers.py
    ├── modeling.py
    ├── patch.py
    └── utils.py
```

주요 파일은 다음과 같습니다.

- `vmole/layers.py`: `VMoleLinear` 구현입니다. `base Linear + capacity-limited top-1 router * LoRA expert` 계산을 수행합니다.
- `vmole/patch.py`: timm ViT의 `blocks.{i}.mlp.fc1`, `blocks.{i}.mlp.fc2`를 `VMoleLinear`로 교체합니다.
- `vmole/modeling.py`: ViT-Base/Large를 timm으로 만들고 Google `.npz` checkpoint를 로드한 뒤 V-MoLE를 삽입합니다.
- `vmole/data.py`: DTD 공식 split 또는 VTAB-1k DTD split을 읽어 train/val/test dataloader를 만듭니다.
- `train/dtd.py`: DTD 학습, validation best checkpoint 저장, test 평가를 수행합니다.
- `train/eurosat.py`, `train/flowers.py`, `train/pets.py`: 이후 VTAB dataset 학습 entrypoint 자리입니다.
- `mora/`: Micro-LoRA basis를 학습한 뒤 `beta/gamma` learned coefficient로 하나의 dense FFN update에 merge하는 별도 실험 코드입니다.

## 설치

현재 코드는 `vmoe` conda 환경에서 실행합니다. 환경을 활성화한 뒤 필요한 패키지를 설치합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/V-MoLE
python -m pip install -r requirements.txt
```

## DTD 학습 명령어

ViT-Base에 V-MoLE를 붙여 DTD split 1을 학습하는 기본 명령입니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/V-MoLE

python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size base \
  --output-dir runs/dtd_vit_base_vmole \
  --split-id 1 \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 8 \
  --lora-alpha 16 \
  --num-experts 4 \
  --expert-capacity-coef 1.5 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --amp
```

기본 test는 학습된 V-MoLE를 그대로 평가하지 않고, LoRA expert를 기존 FFN Linear에 merge한 뒤 router를 제거한 모델로 평가합니다. 이 기본 merge는 학습 중 실제 LoRA delta에 쓰인 capacity-limited gate 평균을 expert 가중치로 사용합니다.

```bash
--merge-method router_running
```

현재 구현된 merge method는 다음과 같습니다.

- `router_running`: best epoch의 train forward 중 누적된 capacity-limited gate 평균으로 expert를 가중합합니다.
- `data_10pct`: best checkpoint를 로드한 뒤 지정 split의 앞쪽 일부 데이터를 다시 forward해서 capacity-limited gate 평균을 수집하고 expert를 가중합합니다. 기본값은 `--merge-data-split train --merge-data-ratio 0.1`입니다.
- `svd`: `router_running` 방식으로 만든 delta weight를 SVD로 분해한 뒤 낮은 rank로 재구성해서 기존 FFN에 더합니다. 기본 rank는 각 V-MoLE layer의 LoRA rank이며, `--merge-svd-rank`로 바꿀 수 있습니다.
- `none`: merge하지 않고 기존 V-MoLE 모듈 그대로 평가합니다.

예를 들어 train split 앞 10%로 router 분포를 다시 수집하려면 다음 옵션을 추가합니다.

```bash
--merge-method data_10pct \
--merge-data-split train \
--merge-data-ratio 0.1
```

SVD merge에서 rank 4만 남기고 싶다면 다음처럼 지정합니다.

```bash
--merge-method svd \
--merge-svd-rank 4
```

ViT-Large를 쓰려면 `--vit-size large`로 바꾸면 됩니다.

```bash
python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size large \
  --output-dir runs/dtd_vit_large_vmole \
  --split-id 1 \
  --epochs 30 \
  --batch-size 16 \
  --num-experts 4 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --amp
```

LoRA+ 방식으로 LoRA B의 학습률을 LoRA A보다 크게 두고 싶으면 다음 옵션을 추가합니다.

```bash
python -m train.dtd \
  --lora-plus \
  --lora-plus-coef 16
```

이때 optimizer는 V-MoLE parameter를 `lora_A`, `lora_B`, `router/기타 adapter` group으로 나누고, `lora_B`의 시작 학습률을 `lr * lora_plus_coef`로 설정합니다. Cosine scheduler는 각 group의 상대 비율을 유지한 채 학습률을 줄입니다.

특정 transformer block 하나에만 붙여 ablation을 하고 싶다면 다음처럼 지정합니다.

```bash
python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size base \
  --output-dir runs/dtd_vit_base_vmole_block11 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks 11 \
  --epochs 30 \
  --batch-size 32 \
  --amp
```

빠르게 코드 경로만 확인하는 smoke run은 다음처럼 실행할 수 있습니다.

```bash
python -m train.dtd \
  --data-root /home/xyzysh/work/data/dtd \
  --vit-size base \
  --output-dir /tmp/vmole_smoke \
  --target-blocks 11 \
  --epochs 1 \
  --batch-size 1 \
  --num-workers 0 \
  --max-train-batches 1 \
  --max-eval-batches 1
```

## VTAB-1k DTD 학습 명령어

VTAB-1k DTD는 `train800`, `val200`, `test` split을 사용합니다. 데이터는 `/home/xyzysh/work/data/VTAB-1k/vtab-1k/dtd` 아래에 있어야 합니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/V-MoLE

python -m train.dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --vit-size base \
  --output-dir runs/vtab1k_dtd_vit_base_vmole \
  --epochs 30 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 8 \
  --lora-alpha 16 \
  --num-experts 4 \
  --expert-capacity-coef 1.5 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --amp
```

VTAB-1k 논문/PEFT 표와 맞춰 보려면 `train`은 800장, `val`은 200장, 최종 평가는 `test` 1880장 기준으로 해석합니다. `--train-split trainval`을 주면 train+val 1000장으로 학습하지만, validation 기준 checkpoint 선택이 애매해지므로 비교표에는 별도 protocol로 기록하는 것을 권장합니다.

```bash
python -m train.dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir runs/vtab1k_dtd_vit_base_vmole_trainval \
  --train-split trainval \
  --epochs 30 \
  --batch-size 32 \
  --amp
```

## Micro-LoRA Basis Merge

`mora/`는 기존 `vmole/` 코드를 최대한 건드리지 않기 위해 분리한 실험 경로입니다. 목표는 작은 LoRA expert들을 하나의 큰 adapter처럼 쓰기보다, 여러 개의 작은 basis update로 학습한 뒤 test 전에 의미 있는 하나의 dense FFN update로 합치는 것입니다.

학습은 두 단계로 진행됩니다.

```text
1단계: Micro-LoRA basis 학습
  y = base_FFN(x) + router_capacity(x) * 작은 LoRA experts

2단계: learned_coeff merge 학습
  backbone, head, LoRA, router를 모두 고정
  각 FFN layer의 beta/gamma만 train split에서 5~10 epoch 학습

최종 merge:
  ΔW = gamma * sum_e softmax(beta)_e * B_e A_e
  W_FFN' = W_FFN + (alpha / rank) * ΔW
```

즉 최종 test 모델에는 router와 LoRA expert가 남지 않고, 기존 ViT와 같은 크기의 FFN `nn.Linear`만 남습니다. MoRA 실험 결과는 V-MoLE의 `runs/`와 섞이지 않도록 기본적으로 `mora_output/` 아래에 저장됩니다.

VTAB-1k DTD에서 기본 설계를 돌리는 명령은 다음과 같습니다.

```bash
conda activate vmoe
cd /home/xyzysh/work/ACCV/V-MoLE

python -m mora.train_dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --vit-size base \
  --output-dir vtab1k_dtd_vit_base_mora_r4_e8_cap125_seed1 \
  --epochs 30 \
  --merge-epochs 5 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 4 \
  --lora-alpha 8 \
  --num-experts 8 \
  --expert-capacity-coef 1.25 \
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --merge-method learned_coeff \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --merge-lr 1e-2 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --seed 1 \
  --amp
```

현재 MoRA에는 merge를 고려한 두 가지 개선이 들어가 있습니다.

- learned_coeff forward는 먼저 `ΔW = gamma * sum_e softmax(beta)_e * B_e A_e`를 만든 뒤 `F.linear(x, ΔW)`로 계산합니다. 이전처럼 `[tokens, experts, out_features]` tensor를 만들지 않아 2단계 beta/gamma 학습의 VRAM peak를 줄입니다.
- `--router-beta-prior`를 켜면 1단계 router가 `router_logits(x) = token_router(x) + beta` 형태로 동작합니다. 여기에 `--merge-align-coef`를 주면 batch 평균 router 분포와 `softmax(beta)`를 KL loss로 맞춰, train-time routing과 test-time dense merge coefficient가 덜 어긋나도록 합니다.

priority 1만 확인하려면 beta prior 없이 learned_coeff forward 최적화만 적용된 기본 경로를 돌립니다.

```bash
python -m mora.train_dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --vit-size base \
  --output-dir vtab1k_dtd_mora_p1_fast_merge_seed1 \
  --epochs 30 \
  --merge-epochs 5 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 4 \
  --lora-alpha 8 \
  --num-experts 8 \
  --expert-capacity-coef 1.25 \
  --merge-method learned_coeff \
  --merge-coeff-init running \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --merge-lr 1e-2 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --seed 1 \
  --amp
```

priority 2까지 확인하려면 router beta prior와 merge align loss를 함께 켭니다.

```bash
python -m mora.train_dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --vit-size base \
  --output-dir vtab1k_dtd_mora_p2_beta_prior_align_seed1 \
  --epochs 30 \
  --merge-epochs 5 \
  --batch-size 32 \
  --num-workers 4 \
  --rank 4 \
  --lora-alpha 8 \
  --num-experts 8 \
  --expert-capacity-coef 1.25 \
  --merge-method learned_coeff \
  --router-beta-prior \
  --merge-align-coef 0.05 \
  --router-residual-coef 0.001 \
  --merge-coeff-init beta_prior \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --merge-lr 1e-2 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --seed 1 \
  --amp
```

위 명령의 실제 출력 위치는 다음과 같습니다.

```text
/home/xyzysh/work/ACCV/V-MoLE/mora_output/vtab1k_dtd_vit_base_mora_r4_e8_cap125_seed1
```

capacity를 더 강하게 보려면 `--expert-capacity-coef 1.0`으로 바꿉니다.

```bash
python -m mora.train_dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir vtab1k_dtd_vit_base_mora_r4_e8_cap100_seed1 \
  --rank 4 \
  --num-experts 8 \
  --expert-capacity-coef 1.0 \
  --merge-epochs 10 \
  --merge-method learned_coeff \
  --seed 1 \
  --amp
```

빠른 smoke run은 다음처럼 실행합니다.

```bash
python -m mora.train_dtd \
  --dataset-protocol vtab1k \
  --data-root /home/xyzysh/work/data/VTAB-1k \
  --output-dir smoke_mora \
  --target-blocks 11 \
  --epochs 1 \
  --merge-epochs 1 \
  --batch-size 1 \
  --num-workers 0 \
  --rank 2 \
  --num-experts 4 \
  --max-train-batches 1 \
  --max-eval-batches 1 \
  --skip-flop-profile
```

MoRA 출력 파일은 다음과 같습니다.

- `log.csv`: 1단계 Micro-LoRA basis 학습/검증 metric과 router/capacity 통계
- `merge_coeff_log.csv`: 2단계 beta/gamma 학습 metric
- `best.pt`: 1단계 validation best checkpoint
- `merge_coeff_best.pt`: 2단계 validation best beta/gamma checkpoint
- `merge_summary.json`: layer별 `beta`, `gamma`, expert weight, merge 후 parameter 수
- `runtime_summary.json`: 1단계 학습, 2단계 coefficient 학습, merge, test 시간과 memory 요약
- `test_metrics.json`: 최종 dense FFN merge 모델의 test metric

## 계산식

입력 token feature를 `x`, frozen base Linear를 `W`, router 확률을 `p_e(x)`, expert별 LoRA 행렬을 `A_e`, `B_e`라고 하면 V-MoLE 출력은 다음과 같습니다. `m_e(x)`는 top-1 routing과 expert capacity를 통과한 token에만 1이고, capacity를 초과한 token에는 모든 expert에서 0입니다.

```text
y = x W^T + b + (alpha / rank) * sum_e m_e(x) * p_e(x) * B_e A_e x
p(x) = softmax(router(x))
capacity = ceil(total_tokens / num_experts * expert_capacity_coef)
```

capacity를 초과해 drop된 token은 LoRA delta가 0이므로 기존 FFN 출력만 다음 layer로 전달됩니다. 이전 dense softmax 가중합 ablation을 보고 싶으면 `--expert-capacity-coef 0`으로 capacity routing을 끌 수 있습니다.

기존 FFN Linear weight/bias는 `VMoleLinear.base` 안에 보관되며 학습되지 않습니다. V-MoLE 내부에서는 LoRA A/B와 router만 학습 대상이 됩니다. 분류 head는 downstream dataset class 수에 맞춰 새로 만든 뒤 학습합니다.

학습 loss는 기본적으로 다음과 같습니다.

```text
loss = cross_entropy
     + balance_coef * balance_loss
     + entropy_coef * entropy_loss
```

- `cross_entropy`: DTD class 예측을 직접 학습하는 기본 분류 loss입니다.
- `balance_loss`: batch 전체 softmax 평균 확률이 한 expert로 collapse되지 않도록 합니다. 값이 낮을수록 expert 사용량이 균등합니다.
- `entropy_loss`: token별 router softmax 분포의 entropy입니다. 양수 계수로 더하면 더 선명한 expert 선택을 유도합니다.

`train_loss`는 위 세 항을 모두 더한 최종 최적화 대상입니다. `log.csv`에는 해석을 위해 `train_ce`, `train_balance_loss`, `train_entropy_loss`도 따로 저장됩니다. 따라서 실험 중에는 `train_loss`가 내려가는지뿐 아니라, 분류 loss가 내려가는지와 router가 collapse되는지도 같이 확인할 수 있습니다.

각 보조 loss의 영향은 실행 시 args로 조절합니다.

```bash
python -m train.dtd \
  --balance-coef 0.02 \
  --entropy-coef 0.005
```

보조 loss를 끄고 싶으면 해당 값을 `0`으로 둡니다.

## 출력 파일

학습이 끝나면 `--output-dir` 아래에 다음 파일이 저장됩니다.

- `args.json`: 실행 인자와 실제 사용한 checkpoint/model 이름
- `classes.json`: DTD class 목록
- `model_summary.json`: 교체된 layer 목록, 전체 parameter 수, 학습 parameter 수
- `log.csv`: epoch별 train/val metric, router 통계, optimizer group별 학습률, epoch 시간, RAM/VRAM peak. LoRA+ 사용 시 `lr_lora_A`, `lr_lora_B`, `lr_adapter_other`, `lr_head` 컬럼이 기록됩니다.
- `best.pt`: validation accuracy가 가장 높은 checkpoint
- `last.pt`: 마지막 epoch checkpoint
- `merge_summary.json`: test 전 V-MoLE를 `nn.Linear`로 merge한 방법, layer별 expert gate weight, merge 후 parameter 수
- `runtime_summary.json`: 전체/학습/검증/merge/test 시간, peak RAM/VRAM, forward FLOPs 추정치, trainable parameter 비율
- `test_metrics.json`: best checkpoint로 평가한 test metric

FLOPs 추정은 PyTorch profiler의 `with_flops=True`를 사용합니다. 환경에서 profiler가 FLOPs를 제공하지 못하면 값은 `null`로 저장되고 학습은 계속됩니다. profiler 오버헤드를 빼고 싶으면 다음 옵션을 사용합니다.

```bash
--skip-flop-profile
```

## 현재 지원 범위

현재는 DTD만 구현되어 있습니다. 이후 VTAB의 eurosat, flowers, pets는 `vmole/data.py`에 dataset loader를 추가하고 `train/{dataset}.py` entrypoint를 구현하는 방식으로 확장하면 됩니다.
