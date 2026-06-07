# V-MoLE

V-MoLE는 ViT의 FFN Linear layer 위에 붙이는 softmax MoE-LoRA adapter입니다.
하나의 V-MoLE adapter는 하나의 router와 4개의 LoRA expert를 가지며, 각 expert는 `A` 행렬과 `B` 행렬로 구성됩니다.

이 구현은 Top-k routing을 쓰지 않습니다. Router가 낸 logits에 softmax를 적용하고, 네 LoRA expert의 출력을 softmax 확률로 가중합합니다.

## 구조

```text
V-MoLE/
├── README.md
├── requirements.txt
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

- `vmole/layers.py`: `VMoleLinear` 구현입니다. `base Linear + softmax(router) * LoRA experts` 계산을 수행합니다.
- `vmole/patch.py`: timm ViT의 `blocks.{i}.mlp.fc1`, `blocks.{i}.mlp.fc2`를 `VMoleLinear`로 교체합니다.
- `vmole/modeling.py`: ViT-Base/Large를 timm으로 만들고 Google `.npz` checkpoint를 로드한 뒤 V-MoLE를 삽입합니다.
- `vmole/data.py`: DTD 공식 split 파일을 읽어 train/val/test dataloader를 만듭니다.
- `train/dtd.py`: DTD 학습, validation best checkpoint 저장, test 평가를 수행합니다.
- `train/eurosat.py`, `train/flowers.py`, `train/pets.py`: 이후 VTAB dataset 학습 entrypoint 자리입니다.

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
  --target-layers mlp.fc1,mlp.fc2 \
  --target-blocks all \
  --lr 3e-4 \
  --head-lr 1e-3 \
  --balance-coef 0.02 \
  --entropy-coef 0.005 \
  --amp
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

## 계산식

입력 token feature를 `x`, frozen base Linear를 `W`, router 확률을 `p_e(x)`, expert별 LoRA 행렬을 `A_e`, `B_e`라고 하면 V-MoLE 출력은 다음과 같습니다.

```text
y = x W^T + b + (alpha / rank) * sum_e p_e(x) * B_e A_e x
p(x) = softmax(router(x))
```

이때 `p_e(x)`는 Top-k로 잘라내지 않은 전체 softmax 확률입니다.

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
- `log.csv`: epoch별 train/val metric, router 통계, optimizer group별 학습률. LoRA+ 사용 시 `lr_lora_A`, `lr_lora_B`, `lr_adapter_other`, `lr_head` 컬럼이 기록됩니다.
- `best.pt`: validation accuracy가 가장 높은 checkpoint
- `last.pt`: 마지막 epoch checkpoint
- `test_metrics.json`: best checkpoint로 평가한 test metric

## 현재 지원 범위

현재는 DTD만 구현되어 있습니다. 이후 VTAB의 eurosat, flowers, pets는 `vmole/data.py`에 dataset loader를 추가하고 `train/{dataset}.py` entrypoint를 구현하는 방식으로 확장하면 됩니다.
