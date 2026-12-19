# 투구 팔 각도(Arm Slot) 분류

투구 영상에서 MediaPipe로 3D 키포인트를 뽑아, 투수의 팔 각도를 세 클래스로 분류하는 PyTorch 프로젝트입니다.

| 클래스 | 기준 (Statcast arm angle) |
|---|---|
| `overhand` | 50° 이상 90° 미만 |
| `three_quarter` | 30° 이상 45° 미만 |
| `low` (사이드암·언더핸드) | 20° 미만 |

- **학습 데이터:** YouTube의 MLB 투수 27명, 28클립. 라벨은 영상과 같은 시즌의 Statcast arm angle로 정했습니다. 경계 구간(20–30°, 45–50°)의 투수 6명은 학습에서 빼고 분석에만 썼습니다.
- **테스트 데이터:** 직접 촬영한 투구 13개. 라벨은 측정값이 아니라 의도한 투구 자세입니다.
- **원본 영상은 저장소에 없습니다.** 키포인트, 라벨, 학습된 모델이 들어 있어 영상 없이도 아래 과정을 실행할 수 있습니다.

## 결과

투수를 한 명씩 빼고 평가하는 교차검증(Leave-One-Pitcher-Out)의 클립 정확도입니다. seed 5개의 평균이며, 모델 구조는 모두 같은 MLP입니다.

| 설정 | 클립 정확도 |
|---|---|
| 베이스라인 | 0.31 |
| + 시간 정규화 | 0.36 |
| + 시점 정규화 | 0.46 |
| **+ 좌우 반전 증강 (최종)** | **0.53** |

최종 모델은 직접 촬영한 테스트 클립 13개 중 **7개(0.54)** 를 맞혔습니다.

| 실제 \ 예측 | overhand | three_quarter | low |
|---|---|---|---|
| overhand | 4 | 0 | 0 |
| three_quarter | 4 | 0 | 0 |
| low | 2 | 0 | 3 |

`three_quarter`는 4개 모두 `overhand`로 예측했습니다. 릴리스 순간의 어깨 기울기가 평균 27.9°로, 학습 데이터의 `three_quarter`(21.0°)보다 `overhand`(34.9°)에 가까웠습니다.

## 설치

Python 3.12.2에서 개발했습니다. GPU는 필요 없습니다.

```bash
git clone https://github.com/antin0my17/AIML_finalproject.git
cd AIML_finalproject
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Windows에서는 가상환경 경로에 한글이 있으면 MediaPipe가 실행되지 않습니다. 이때는 영문 경로에 가상환경을 만드세요.

## 실행

저장소 폴더에서 순서대로 실행합니다. 1번과 2번은 예측과 데모에도 필요한 파일을 만들기 때문에 먼저 실행해야 합니다.

```bash
# 1. 전처리: 시간 정규화 + 시점 정규화
python scripts/p1_2_post_processing.py --time-norm --view-norm

# 2. 데이터셋 생성: 30프레임 창, 좌우 반전 클립 포함
python scripts/p2_create_dataset.py

# 3. 최종 모델 학습 -> checkpoints/final_mlp.pth
python scripts/p3_train_mlp.py --final

# 4. 테스트 클립 13개 예측
python scripts/p4_predict.py
```

| 단계 | 입력 | 출력 |
|---|---|---|
| p1 (영상 필요) | `data/clips.csv`의 영상 | `data/full_keypoints/` |
| p1_1 | `data/full_keypoints/` | `data/raw_keypoints/`, `test_keypoints/`, `ambiguous_keypoints/` |
| analysis_mirror `--extract-only` (영상 필요) | 학습 영상 | `data/mirror_keypoints/` |
| p1_2 | 위 클립 키포인트 | `data/processed/` (클립당 90프레임) |
| p2 | `data/processed/` | `data/dataset/` (30프레임 창) |
| p3 `--final` | `data/dataset/` | `checkpoints/final_mlp.pth` |
| p4 | `data/processed/test/`, 최종 모델 | 클립별 예측 (화면 출력) |

p1, p1_1, analysis_mirror의 결과는 저장소에 이미 들어 있습니다. 학습된 모델도 들어 있으므로 예측만 하려면 3번은 건너뛰어도 됩니다.

### 데모 실행

1번과 2번을 실행한 뒤:

```bash
python scripts/p7_demo.py                       # 전체 -> data/output/demo.mp4
python scripts/p7_demo.py --clips low_1 low_4   # 일부 클립만
```

스켈레톤, 예측 라벨, 클래스별 확신도, 정답 여부를 표시한 영상을 만듭니다. 원본 영상이 없으면 단색 배경에 스켈레톤만 그립니다. ffmpeg가 있으면 H.264로, 없으면 OpenCV로 저장합니다.

클립 하나만 예측할 수도 있습니다.

```bash
python scripts/p4_predict.py --input data/test_keypoints/low/self__self_low_1.npz
```

### 교차검증 재현

```bash
python scripts/p5_cross_validate.py --configs baseline time_norm view_norm flip_aug --seeds 0 1 2 3 4
python scripts/p6_plot_cv.py --configs view_norm flip_aug
```

결과는 `results/cv/`에 저장됩니다. 보고서의 실험과 `--configs` 이름은 다음과 같습니다.

| `--configs` | 실험 | 클립 정확도 |
|---|---|---|
| `baseline` | 베이스라인 | 0.31 |
| `time_norm` | 실험 1: 시간 정규화 | 0.36 |
| `view_norm` | 실험 2: + 시점 정규화 | 0.46 |
| `features` / `coords_features` | 실험 3: 각도 특징만 / 좌표 + 특징 | 0.31 / 0.47 |
| `cnn_coords` / `cnn_features` / `cnn_coords_features` | 실험 4: 1D-CNN | 0.43 / 0.39 / 0.42 |
| `flip_aug` | 실험 5: 좌우 반전 증강 (최종) | 0.53 |
| `flip_aug_tta` | 실험 5: + 예측 때도 반전 평균 (미채택) | 0.49 |

## 모델

- **입력:** (배치, 30프레임, 99) = 33개 관절 × xyz
- **구조:** Flatten(2970) → 128 → ReLU → 64 → ReLU → 3
- **학습:** Adam, learning rate 0.001, batch 16, 30 epoch, 마지막 epoch 사용
- **클립 예측:** 클립당 창 5개의 softmax 확률을 평균

## 폴더 구성

```
checkpoints/             학습된 모델 (final_mlp.pth가 최종)
data/
  clips.csv              클립 목록: 출처, 구간, 라벨, 투수, Statcast 각도
  label.json             클래스 번호
  label_rules.json       각도별 라벨 기준
  full_keypoints/        영상 전체의 키포인트
  raw_keypoints/         학습 클립 키포인트
  test_keypoints/        테스트 클립 키포인트
  ambiguous_keypoints/   경계 구간 투수 (분석용)
  mirror_keypoints/      좌우 반전 영상에서 다시 뽑은 키포인트
  statcast/              라벨 근거가 된 Statcast 자료
results/                 교차검증, 테스트, 분석 결과
scripts/
  p1, p1_1               영상에서 키포인트 추출, 클립 자르기
  p1_2, p2               전처리, 데이터셋 생성
  p3_train_mlp, p4       학습, 예측
  p3_train_cnn           비교 실험용 1D-CNN
  p5, p6                 교차검증, 그래프
  p7_demo                데모 영상 생성
  analysis_*             실패 원인 분석
utils/                   키포인트 입출력, 이벤트 검출, 각도 특징
```
