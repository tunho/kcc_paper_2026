# BCNN Squat Posture Classification

> 📄 **Poster (KIISE 2026 게재 확정):** [KIISE2026_poster.pdf](./KIISE2026_poster.pdf)
> — 단일 RGB 카메라 스쿼트 자세 분석을 위한 MC-Dropout 기반 불확실성 추정 및 OOD 안전성 평가
> · 이준호(제1저자·발표자), 강동준, 이경수(교신저자), 전북대학교 컴퓨터인공지능학부

이 프로젝트는 나중에 수집될 유튜브 CC 기반의 스쿼트 이미지 데이터를 분류하기 위한 Bayesian Convolutional Neural Network (BCNN) 시스템입니다.

## 핵심 요구사항 구현 내용
1. **BCNN 구현**: `torchbnn` 라이브러리를 통해 Bayesian Conv2d 및 Linear 레이어를 사용한 모델을 구현했습니다 (`models/bcnn.py`).
2. **O/X/Unknown 분류 (Unknown 처리 핵심)**: BCNN은 단일 가중치가 아닌 확률 분포를 학습합니다. 추론 시 여러 번 샘플링(Stochastic Pass)을 거쳐 출력의 분산(Variance/Std)을 계산합니다. 불확실성(Uncertainty) 수치가 임계값(Threshold)을 넘어가면 **Unknown**으로 분류합니다 (`predict.py`).
3. **베이스라인 비교 모델 3종**: 성능을 비교하기 위한 표준 (Deterministic) 모델인 `ResNet18`, `VGG16`, `MobileNetV2`를 구현했습니다 (`models/baselines.py`).
4. **추후 논문 작성용 데이터 구조**: 추후 수집될 데이터를 대비하여 PyTorch의 `ImageFolder` 방식을 통해 `data/train/O`, `data/train/X` 등의 폴더 구조만 맞추면 즉시 실행되도록 `dataset.py`를 구축해 두었습니다.

## 세팅 방법 (가상 환경 사용 권장)
```bash
pip install -r requirements.txt
```

## 데이터 구조 준비 (추후 유튜브 영상 데이터 수집 후)
프로젝트 내 `data` 폴더를 생성하고 아래와 같은 구조로 O/X 이미지를 배치하세요. Unknown 데이터는 훈련할 필요 없이, O/X 사이에 애매한 데이터가 입력될 때 모델이 자동으로 모델 불확실성을 통해 `Unknown`을 내뱉습니다.
```
data/
  train/
    O/
      image_1.jpg ...
    X/
      image_2.jpg ...
  val/
    O/
    X/
```

## 훈련 방법 (Training)
```bash
# BCNN 모델 학습
python train.py --model bcnn --data_dir ./data --epochs 20

# 비교용 모델 학습 (예: ResNet18)
python train.py --model resnet18 --data_dir ./data --epochs 20
```

## 추론 방법 (Inference - "Unknown" 출력)
```bash
# BCNN 모델을 사용하여 단일 이미지 추론 (Uncertainty 연산 포함)
python predict.py --model bcnn --weights bcnn_squat_weights.pth --image_path sample_image.jpg --threshold 0.15

# 비교용 모델 추론 (Unknown 기능 없이 O/X 두 클래스만 판별)
python predict.py --model resnet18 --weights resnet18_squat_weights.pth --image_path sample_image.jpg
```

이 코드는 BCNN의 가장 중요한 메커니즘을 반영하여 "알 수 없는(Unknown) 동작"이나 "학습하지 않은 분포(Out-of-Distribution - OOD)" 데이터를 성공적으로 걸러낼 수 있도록 설계되었습니다. 향후 논문에서 "기존 ResNet 등의 모델은 신뢰도가 낮은 상태에서도 강제로 O/X 중 하나를 판단하여 오진출을 야기하지만, 제안하는 BCNN은 스스로의 불확실성을 평가하여 Unknown (분석 불가/재측정 요구)으로 보수적인(Safe) 판단을 할 수 있다"는 강력한 논거로 활용 가능합니다.

## 저장소 구조 (Repository Structure)
```
.
├── models/          # BCNN 및 베이스라인(ResNet18/VGG16/MobileNetV2) 모델 정의
├── dataset.py       # ImageFolder 기반 데이터 로더
├── train.py         # 통합 학습 엔트리포인트
├── predict.py       # 불확실성 기반 O/X/Unknown 추론
├── experiments/     # 논문 실험 코드: LOSO 학습·OOD 평가·벤치마크·ablation·threshold 분석
├── plots/           # 논문 그림/표 생성 스크립트
├── results/         # 실험 산출 결과(JSON) — experiments/ 스크립트가 읽고 씀
├── visuals/         # 포스터/논문용 최종 그림 (스켈레톤·표·ablation·benchmark)
└── utils/           # 데이터 전처리(영상→프레임, 스켈레톤 추출 등)
```
> 실험/플롯 스크립트는 **저장소 루트에서 실행**하세요 (예: `python experiments/ABLATION_MC_SAMPLES.py`). 결과 JSON 경로는 `results/` 기준으로 배선되어 있습니다. 학습 가중치(`*.pth`)와 데이터셋(`data/`, `extracted_*`)은 용량/재배포 문제로 저장소에서 제외되어 있어, 일부 스크립트는 해당 자산이 있어야 동작합니다.
