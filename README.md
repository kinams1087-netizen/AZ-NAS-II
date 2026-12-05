# AZ-NAS II

**AZ-NAS의 Zero-cost Proxy를 분석·개선하여, 학습 없이 더 정확하게 모델 구조를 찾는 Architecture Search 연구**

> 2026 연세대학교 공학대학원 인공지능 전공 AI SHOWCASE · Team **TransSearch**
> 정기성 · 맹진호 · 홍건아 (지도교수: 함범섭 교수님)

---

## 목차

1. [배경 및 목적](#1-배경-및-목적)
2. [Related Work](#2-related-work)
3. [AZ-NAS의 Zero-cost Proxy](#3-az-nas의-zero-cost-proxy)
4. [개선 지표 ①~④](#4-개선-지표-)
5. [실험 절차](#5-실험-절차)
6. [실험 결과](#6-실험-결과)
7. [결과 해석](#7-결과-해석)
8. [Conclusion](#8-conclusion)
9. [재현 방법](#9-재현-방법)
10. [저장소 구성](#10-저장소-구성)
11. [References](#11-references)

---

## 1. 배경 및 목적

- **온디바이스 AI의 확산:** AI 탑재 셋톱박스처럼 기기 안에서 AI가 동작하는 환경이 늘면서, 연산량·메모리 제약에 맞는 경량 모델 구조가 필요해졌습니다.
- **기존 방식의 한계:** 사람이 직접 구조를 설계하면 기기마다 시행착오가 반복되고, 이를 자동화한 NAS(Neural Architecture Search)도 후보 학습이나 슈퍼넷 학습에 큰 GPU 비용이 듭니다.
- **연구 목적:** 학습 없이 구조를 평가하는 **Zero-cost 방식(AZ-NAS)**의 지표를 분석하고 개선하여, **낮은 탐색 비용으로 더 정확한 아키텍처 탐색**을 목표로 합니다.

| 방법 | 탐색 방식 | 탐색 비용 (GPU-days) | ImageNet Top-1 (450M) |
|---|---|---|---|
| NASNet-B | Multi-shot | 1800 | 72.8 |
| OFA | One-shot | 50 | 77.7 |
| **AZ-NAS** | **Zero-shot** | **0.4** | **78.6** |

<sub>수치: AZ-NAS 논문 Table 2</sub>

## 2. Related Work

| 논문 | 핵심 아이디어 | 본 연구에서의 활용 |
|---|---|---|
| **OFA** (ICLR 2020) | 모든 후보를 포함한 슈퍼넷을 한 번만 학습하고, 가중치를 공유하는 서브넷을 재학습 없이 잘라서 사용 (One-shot NAS) | 실험 2의 비교 기준 |
| **AZ-NAS** (CVPR 2024) | 학습 없이 4가지 Zero-cost 지표를 계산하고, 비선형 순위 결합으로 구조를 평가 (순전파·역전파 각 1회) | **본 연구의 기반 방법** |

## 3. AZ-NAS의 Zero-cost Proxy

AZ-NAS는 랜덤 초기화된 네트워크에 노이즈 입력을 **한 번 통과**시켜 네 가지 지표를 계산합니다.

| 지표 | 질문 | 수식 |
|---|---|---|
| 표현력 (Expressivity) | 출력 특징이 얼마나 고르게 퍼져 있는가 | $E = \sum_l H_l,\quad H_l = -\sum_i \tilde\lambda_i \log \tilde\lambda_i$ |
| 점진성 (Progressivity) | 층이 깊어질수록 표현력이 꾸준히 커지는가 | $P = \min_l (E_l - E_{l-1})$ |
| 학습가능성 (Trainability) | 기울기가 안정적으로 전파되는가 | $T = -\frac{1}{L}\sum_l (\sigma_l + \sigma_l^{-1} - 2)$ |
| 복잡도 (Complexity) | 계산 자원을 얼마나 활용하는가 | $C = \text{FLOPs}$ |

네 지표는 **비선형 순위 결합**으로 합칩니다: $AZ = \sum_{m \in \{E,P,T,C\}} \log(\text{Rank}_m / N)$

## 4. 개선 지표 ①~④

| | 대상 | 기존 | 변경 | 의도 |
|---|---|---|---|---|
| ① | 표현력 | $E = \sum_l H_l$ | $E' = \sum_l H_l / \log c_l$ ($c_l$: 채널 수) | 채널이 많을수록 점수가 커지는 효과 제거 |
| ② | 점진성 | $\min_l (E_l - E_{l-1})$ | **하위 10% 분위수** $Q_{10\%}(E_l - E_{l-1})$ | 랜덤 초기화로 생긴 이상치 하나의 영향 완화 |
| ③ | 학습가능성 | 최대 특이값 하나의 벌점 | **모든 특이값** 벌점의 평균 | 일부 방향의 기울기 증폭·소실까지 반영 |
| ④ | 지표 결합 | 동일 가중치 | $w_m \propto 1 - \text{mean}\lvert\tau\rvert$ | 다른 지표와 덜 겹치는 지표에 더 큰 가중치 |

복잡도(C)는 변경하지 않았습니다.

## 5. 실험 절차

| 단계 | 탐색 공간 | 데이터 | 비교 | 평가 지표 | 상태 |
|---|---|---|---|---|---|
| 실험 1 | NAS-Bench-201 | CIFAR-10/100, ImageNet16-120 | ①~④ vs AZ-NAS | Kendall τ, Spearman ρ, 선택 구조 정확도 | 완료 |
| 실험 2 | MobileNetV2 | ImageNet-1k (FLOPs 450M·600M·1G) | AZ-NAS(재현), OFA 등 | Top-1 정확도 | 완료 |
| 실험 3 | AutoFormer (ViT) | ImageNet-1k | AZ-NAS, AutoFormer | Top-1, 파라미터·FLOPs | Future Work |

**실험 2 설정:** 진화 탐색 800회 (population 64), 탐색된 구조를 **20 epoch** 학습, 각 조건 1회 실행 (원 논문 AZ-NAS는 480 epoch). 따라서 **절대 정확도가 아니라 같은 조건의 AZ-NAS(재현) 대비 변화**로 비교합니다.

## 6. 실험 결과

### 실험 1 · NAS-Bench-201

| Method | C10 KT | C10 SPR | C10 Acc. | C100 KT | C100 SPR | C100 Acc. | IN16 KT | IN16 SPR | IN16 Acc. |
|---|---|---|---|---|---|---|---|---|---|
| Synflow | 0.571 | 0.769 | 93.06 ± 0.83 | 0.565 | 0.761 | 69.24 ± 2.07 | 0.555 | 0.747 | 40.51 ± 5.70 |
| NASWOT | 0.557 | 0.743 | 92.67 ± 0.47 | 0.579 | 0.769 | 69.91 ± 0.27 | 0.573 | 0.760 | 44.45 ± 0.83 |
| TE-NAS | 0.536 | 0.731 | 92.30 ± 0.33 | 0.535 | 0.728 | 67.87 ± 1.05 | 0.492 | 0.680 | 40.49 ± 2.16 |
| ZiCo | 0.589 | 0.784 | 93.50 ± 0.18 | 0.590 | 0.785 | 70.62 ± 0.26 | 0.584 | 0.778 | 42.04 ± 0.82 |
| AZ-NAS (논문) | 0.741 | 0.913 | 93.53 ± 0.15 | 0.723 | 0.900 | 70.75 ± 0.48 | 0.710 | 0.886 | 45.43 ± 0.29 |
| AZ-NAS (재현) | 0.740 | 0.912 | 93.42 ± 0.22 | 0.723 | 0.900 | 70.43 ± 0.54 | 0.695 | 0.877 | 44.34 ± 0.97 |
| ① 표현력 정규화 | 0.640 | 0.832 | 93.13 ± 0.47 | 0.635 | 0.826 | 70.13 ± 0.63 | 0.600 | 0.793 | 42.32 ± 3.14 |
| **② 점진성 분위수** | **0.757** | **0.924** | 93.22 ± 0.42 | **0.742** | **0.913** | 69.66 ± 1.10 | **0.720** | **0.895** | 44.25 ± 0.87 |
| ③ 전체 특이값 | 0.706 | 0.889 | **93.87 ± 0.17** | 0.692 | 0.878 | **71.61 ± 0.84** | 0.658 | 0.849 | 43.62 ± 2.14 |
| ④ 가중 결합 | 0.734 | 0.909 | 93.42 ± 0.22 | 0.717 | 0.897 | 70.43 ± 0.54 | 0.699 | 0.881 | 44.34 ± 0.97 |
| ②+③ | 0.721 | 0.899 | 93.74 ± 0.22 | 0.710 | 0.891 | 71.14 ± 1.12 | 0.678 | 0.865 | 43.56 ± 2.31 |
| ①②③④ 전체 | 0.643 | 0.836 | 92.83 ± 0.50 | 0.640 | 0.833 | 69.02 ± 0.93 | 0.603 | 0.800 | 43.85 ± 0.91 |
| Ground truth | - | - | 94.29 ± 0.13 | - | - | 73.25 ± 0.26 | - | - | 47.05 ± 0.30 |

<sub>KT/SPR: 실제 정확도와의 순위 상관도 · Acc.: 선택된 구조의 정확도 (5회 평균) · 비교 방법과 논문 수치: AZ-NAS 논문 Table 1 · 원본: [`results/nasbench201_ablation.csv`](results/nasbench201_ablation.csv)</sub>

### 실험 2 · MobileNetV2 탐색 공간 (ImageNet Top-1 %, 괄호는 재현 대비 변화)

| Method | 450M | 600M | 1G |
|---|---|---|---|
| OFA (OS) | 77.7 | 78.7 | - |
| ZiCo (ZS) | 78.1 | 79.4 | 80.5 |
| AZ-NAS (논문, 480 epoch) | 78.6 | 79.9 | 81.1 |
| AZ-NAS (재현, 20 epoch) | 63.49 | 62.35 | 66.74 |
| ① 표현력 정규화 | 61.98 (−1.51) | 61.63 (−0.72) | 62.86 (−3.88) |
| **② 점진성 분위수** | **63.84 (+0.35)** | **65.07 (+2.72)** | **68.94 (+2.20)** |
| ③ 전체 특이값 | **65.17 (+1.68)** | **65.58 (+3.23)** | 63.31 (−3.43) |
| ④ 가중 결합 | 60.86 (−2.63) | 63.72 (+1.37) | 64.13 (−2.61) |
| ①②③④ 전체 | 63.68 (+0.19) | 62.07 (−0.28) | 63.96 (−2.78) |

<sub>OS: One-shot · ZS: Zero-shot · 탐색된 구조의 FLOPs·파라미터 수: [`results/`](results/)</sub>

### 실험 2 · 학습 곡선 (20 epoch)

| 450M | 600M | 1G |
|---|---|---|
| ![450M](figures/imagenet_450M_curves.png) | ![600M](figures/imagenet_600M_curves.png) | ![1G](figures/imagenet_1G_curves.png) |

<sub>그래프 범례: A1=①, A2=②, A3=③, A4=④, ALL_combined=①②③④ 전체</sub>

## 7. 결과 해석

| 옵션 | 판정 | 가설 | 결과 | 드러난 AZ-NAS의 한계 |
|---|---|---|---|---|
| ② 점진성 분위수 | **가설 확인** | 최솟값은 랜덤 초기화 이상치 하나에 좌우됨 | NB201 KT 모두 상승(논문 초과), ImageNet 전 조건 상승 | 단일 샘플의 **극단값 의존** → 잡음에 취약 |
| ③ 전체 특이값 | 부분 확인 | 최대 특이값만 보면 일부 방향의 소실을 놓침 | KT는 하락, 선택 구조 정확도는 상승 (1G 제외) | 전체 순위 ≠ 최상위 선택 → **평가 기준 불일치** |
| ① 표현력 정규화 | 가설 기각 | 표현력이 채널 많은 구조를 과대평가 | 모든 실험에서 하락 | 점진성이 표현력으로 계산 → **지표 간 의존성** |
| ④ 가중 결합 | 가설 기각 | 겹치는 지표의 중복 반영이 선택을 왜곡 | 최종 선택 구조 거의 변화 없음 | log 순위 결합이 이미 최악 지표에 좌우 → 중복은 주된 문제 아님 |

## 8. Conclusion

- **Performance** — 점진성 분위수(②)는 NAS-Bench-201 세 데이터셋 모두에서 순위 상관도를 논문 수치 이상으로 높였고(KT 최대 0.757), ImageNet 450M·600M·1G에서도 재현한 AZ-NAS 대비 각각 +0.35, +2.72, +2.20%p 높인 유일한 옵션이었다. 전체 특이값(③)은 순위 상관도는 낮아졌지만 선택한 구조의 정확도는 가장 높았다(1G 제외).
- **Utility** — 개선 지표는 추가 학습 없이 기존 순전파·역전파 결과의 처리 방식만 바꾸므로, 낮은 탐색 비용을 유지한 채 기존 AZ-NAS 파이프라인에 바로 적용할 수 있다.
- **Generalization** — ②의 효과는 서로 다른 탐색 공간, 데이터셋, FLOPs 조건 전반에서 일관되게 나타났다. 다만 ③은 모델 규모에 따라 효과가 달랐고, Transformer(ViT)에서의 일반화는 아직 검증하지 않았다.
- **Future Work** — 잡음에 강한 통계와 상위 후보 중심 평가를 기반으로 새로운 Zero-cost 지표를 설계하고, 지표 간 의존성을 분리해 재검증한 뒤, ViT 탐색 공간과 온디바이스(지연 시간·메모리) 제약으로 확장할 계획이다.

**한계:** 실험 2는 20 epoch·단일 실행 결과이며, 구조당 실행 시간은 측정하지 않았다.

## 9. 재현 방법

모든 실험은 Google Colab 노트북으로 작성되어 있으며, 실행 시 [AZ-NAS 공식 코드](https://github.com/cvlab-yonsei/az-nas)를 내려받아 사용합니다.

| 노트북 | 내용 | 권장 GPU |
|---|---|---|
| [`01_nasbench201_proxy_ablation.ipynb`](notebooks/01_nasbench201_proxy_ablation.ipynb) | 실험 1: NAS-Bench-201에서 ①~④ 지표 비교 (논문 Table 1 프로토콜) | T4 |
| [`02_imagenet_mbv2_450M.ipynb`](notebooks/02_imagenet_mbv2_450M.ipynb) | 실험 2: FLOPs 450M 탐색 + ImageNet 학습 | A100 |
| [`02_imagenet_mbv2_600M.ipynb`](notebooks/02_imagenet_mbv2_600M.ipynb) | 실험 2: FLOPs 600M | A100 |
| [`02_imagenet_mbv2_1G.ipynb`](notebooks/02_imagenet_mbv2_1G.ipynb) | 실험 2: FLOPs 1G | A100 |

### 데이터 준비

데이터는 저장소에 포함되어 있지 않으며, 노트북이 실행 중에 직접 내려받습니다.

**실험 1 — NAS-Bench-201 벤치마크 파일** (`NATS-tss-v1_0-3ffb9-simple.tar`)

15,625개 아키텍처의 실제 정확도가 담긴 파일로, 노트북 2번 섹션이 아래 순서로 준비합니다. 지표 계산에는 랜덤 입력을 쓰므로 CIFAR 이미지는 따로 받지 않습니다.

1. 내 Google Drive(최상위 또는 `az_nas_nb201_cache` 폴더)에 파일이 있으면 복사해서 사용
2. 없으면 [NATS-Bench 공식 Google Drive](https://drive.google.com/drive/folders/1zjB6wMANiKwB2A1yil2hQ8H_qyeSe2yt)에서 `gdown`으로 다운로드하고, 다음 실행을 위해 내 Drive에도 저장

> **"Too many users have viewed or downloaded this file recently" 오류가 나면:** 브라우저에서 위 공식 폴더를 열고 `NATS-tss-v1_0-3ffb9-simple.tar`를 오른쪽 클릭 → **사본 만들기**를 한 뒤 셀을 다시 실행하세요. ([NATS-Bench 공식 안내](https://github.com/D-X-Y/NATS-Bench#preparation-and-download))

**실험 2 — ImageNet-1k** (Hugging Face [`ILSVRC/imagenet-1k`](https://huggingface.co/datasets/ILSVRC/imagenet-1k))

1. Hugging Face에 로그인한 뒤 데이터셋 페이지에서 이용 약관에 동의합니다.
2. [Access Token 페이지](https://huggingface.co/settings/tokens)에서 **Read** 권한 토큰(`hf_...`)을 만듭니다.
3. 노트북을 실행하면 토큰 입력창(`getpass`)이 뜹니다. 토큰은 노트북에 저장되지 않습니다.
4. 데이터는 큰 zip 하나가 아니라 **작은 조각(샤드) 단위로 스트리밍**하며 `/content/imagenet_data`에 쌓습니다. 진행 상황은 `train.progress`, `val.progress` 파일로 확인할 수 있습니다.

### 실행 팁

- **중간 저장:** 체크포인트와 캐시는 Google Drive(`/content/drive/MyDrive/...`)에 저장되어, 세션이 끊겨도 이어서 실행할 수 있습니다.
- **학습 곡선 다시 그리기:** `python scripts/plot_curves.py results/imagenet_training_history_600M_1G.json figures/`

## 10. 저장소 구성

```
AZ-NAS-II/
├── notebooks/   # 실험 1·2 Colab 노트북
├── results/     # 결과 CSV, 학습 기록(JSON)
├── figures/     # 학습 곡선 그래프
├── scripts/     # 그래프 생성 스크립트
└── docs/        # 발표 자료
```

## 11. References

1. J. Lee and B. Ham, "AZ-NAS: Assembling Zero-Cost Proxies for Network Architecture Search," *CVPR*, 2024. [[code]](https://github.com/cvlab-yonsei/az-nas)
2. H. Cai, C. Gan, T. Wang, Z. Zhang, and S. Han, "Once-for-All: Train One Network and Specialize it for Efficient Deployment," *ICLR*, 2020.
3. M. Chen, H. Peng, J. Fu, and H. Ling, "AutoFormer: Searching Transformers for Visual Recognition," *ICCV*, 2021.
4. X. Dong and Y. Yang, "NAS-Bench-201: Extending the Scope of Reproducible Neural Architecture Search," *ICLR*, 2020.
5. M. Lin et al., "Zen-NAS: A Zero-Shot NAS for High-Performance Image Recognition," *ICCV*, 2021.
6. G. Li, Y. Yang, K. Bhardwaj, and R. Marculescu, "ZiCo: Zero-shot NAS via Inverse Coefficient of Variation on Gradients," *ICLR*, 2023.

본 저장소의 실험 코드는 AZ-NAS 공식 구현을 기반으로 지표 계산 부분을 수정한 것입니다.
