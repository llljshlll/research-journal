# 부위 간 외관 간섭을 줄이기 위한 표면 보정 : Counterfactual Surface Adapter

**요약**

- Counterfactual Surface Adapter(CSA)를 구현하여 치아 메쉬 7개로 학습하고, 학습에 쓰지 않은 치아 메쉬 3개로 평가하였다. 처음에는 치아와 잇몸에 수식으로 만든 단색·줄무늬를 그대로 입힌 합성 데이터(Simple 합성)로 학습했는데, realistic reference에서 출력이 지나치게 밝아지는 문제가 있어, 이를 개선하기 위해 생성 텍스처를 편집해 입힌 Realistic 합성 학습 데이터를 구성하였다.
- Realistic 합성 평가에서 CSA (Realistic으로 학습)는 ③ 대비 목표 부위 색상 오차를 32.3%, 보호 부위 변화를 79.0% 줄였으며, 비가시 영역에서도 유사한 개선 경향을 확인하였다.
- 다만 두 생성 결과의 차이 성분과 Coefficient Supervision Loss의 독립적인 기여는 확인되지 않았고, 세부 재질과 무늬의 전달 성능은 아직 불충분하다.

## 1. 연구 목적

- 12/22까지의 결과
  - ③은 치아에 잇몸색이 도는 면적을 TRELLIS.2의 약 절반으로 줄였다(15.7 → 8.8%).
  - reference에 보이지 않는 치아에도 바꾼 색이 보이는 치아와 비슷하게 반영되었다.
  - 그러나 치아 색만 바꿔도 잇몸 색상이 반대 방향으로 변화하는 문제는 ③이나 reference 일부 가림으로 해결되지 않았다.
- 생성 모델 내부의 attention 제한만으로는 부위 간 간섭을 없애기 어렵다고 보고, 생성 모델은 고정한 채 생성 결과 위에서 부위 간 외관 간섭을 줄이는 표면 보정을 학습하기로 하였다.
- 목표는 목표 부위의 외관은 정확히 전달하면서 보호 부위의 변화는 줄이는 것이며, 이를 가시·비가시 영역으로 나누어 확인한다.

**용어**

| 용어 | 뜻 |
| :-- | :-- |
| ③ | 3D의 각 부위가 reference에서 동일 부위의 이미지 토큰만 참조하도록 cross-attention을 제한한 생성 |
| 목표 부위 / 보호 부위 | reference에서 외관을 바꾼 부위 / 바꾸지 않은 부위 |
| 가시 영역 / 비가시 영역 | reference 카메라에서 직접 보이는 표면 / 보이지 않는 표면 |
| CSA (Simple) / (Realistic) / (Mixed) | 단색·줄무늬를 입힌 합성 / 생성 텍스처를 편집해 입힌 합성 / 두 데이터를 함께 학습한 CSA(3절) |

## 2. 제안 방법

**전체 흐름** (예: Realistic 합성, 평가 치아 3, 치아만 바꿈)

| 1. 정답 재질 | 2. reference 렌더 | 3. 생성 (위 TRELLIS.2, 아래 ③) | 4. CSA 보정 | 5. 정답과 비교 |
| :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_labial.png" width="130" alt="정답 재질"> | <img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D10.png" width="130" alt="reference 렌더"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_E0_labial.png" width="130" alt="TRELLIS.2 생성"><br><img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_labial.png" width="130" alt="③ 생성"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_labial.png" width="130" alt="CSA (Mixed) 보정"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_labial.png" width="130" alt="정답 재질"> |

- 3D 치아 메쉬 표면에 정답 재질을 정하고, 이를 렌더해 reference 이미지를 만든다. reference와 메쉬만 넣어 기본 trellis2와 ③으로 각각 한번, 총 두 번 생성한 뒤(정답은 넣지 않음) CSA가 두 결과를 보정한다. 학습 때는 정답과의 차이를 손실로 쓰고, 평가 때는 오차를 잰다.
- R01 평가는 정답 재질 없이 reference만 있다. reference는 위 45° 시점, 나머지 그림은 앞니 정면이다.

- **입력과 출력** : reference 한 장으로 TRELLIS.2와 ③을 같은 initial noise에서 한 번씩 생성한다. CSA는 표면점 20만 개마다 ③의 base color(L\*a\*b\*)와 roughness를 보정한다. 생성 모델은 학습하지 않으며, CSA의 학습 파라미터는 약 2.6만 개이다.
- **Multi-scale 분해** : 같은 부위 안의 이웃 표면점 평균으로 외관을 저주파·중주파·고주파 성분으로 나눈다. Fourier 변환이 아니라 이웃 48개와 8개의 평균을 이용한 분해이다.
- **부위별 reference 패치** : 각 표면점은 reference에서 동일 부위의 패치 32개만 attention으로 참조한다. 치아 점은 치아 패치만, 잇몸 점은 잇몸 패치만 본다.
- **보정식** : 출력 = Σ<sub>성분</sub> [(1 + α)·③ + β·(TRELLIS.2 − ③)] + residual
  - α는 ③의 각 성분을 키우거나 줄이는 계수, β는 두 생성 결과의 차이를 섞는 계수이다.
  - 학습 시작 시점의 출력은 ③과 같다.
- **학습 단위** : 치아 메쉬 하나에 대해 원래, 치아만 바꿈, 잇몸만 바꿈, 둘 다 바꿈의 reference 네 장과 표면 전체의 정답 재질을 사용한다.

| 핵심 손실 | 역할 |
| :-- | :-- |
| Target Loss | 목표 부위의 편집 전후 출력 변화가 정답 재질의 변화와 일치하도록 학습 |
| Protect Loss | 보호 부위의 편집 전후 출력 변화가 0이 되도록 학습 |
| Joint Loss | 두 부위를 함께 바꾼 결과가 한 부위씩 바꾼 효과의 합과 일치하도록 학습 |
| Coefficient Supervision Loss | 정답 재질의 변화로 미리 계산한 α·β를 예측 계수가 따르도록 학습 |

- 이 밖에 출력과 정답 재질의 차이(Reconstruction Loss), 이웃 점 사이 색 차이(Detail Loss)를 함께 학습한다. Target·Protect·Joint Loss를 묶어 Paired Loss라 부른다.
- 세부 구조와 손실 가중치는 Appendix A에 정리하였다. 손실 가중치는 지침서의 초기 설계값이며, 값을 바꿔 비교하지는 않았다.

## 3. 학습 데이터 구성 및 개선

### 3.1 데이터와 7:3 분할

- 치아 메쉬 10개(12/22 노트의 lower 제외)를 무작위로 학습 7개, 평가 3개로 나누었다. 환자 ID 11개가 모두 달라 학습과 평가에 같은 환자가 들어가지 않는다.
- 재질 편집은 색 편집, roughness 편집, 줄무늬 방향 편집, 복합 외관 편집의 네 종류이다.

| 평가 데이터 | 내용 | 정답 재질 |
| :-- | :-- | :-: |
| Simple 합성 | 수식으로 만든 재질(3.2) | 있음 |
| Realistic 합성 | 생성 텍스처를 편집한 재질(3.2) | 있음 |
| R01 | 평가 치아 메쉬 3개의 Gemini realistic 이미지와, 잇몸 색조만 옮긴 이미지 | 없음 |

### 3.2 Simple 합성과 Realistic 합성

두 데이터 모두 **정답 재질을 먼저 정하고 그것을 렌더해 reference를 만든다.** 정답은 조명이 없는 base color와 roughness이며, reference에서 가려진 면에도 있다. Realistic 합성은 Simple 합성의 문제(4.1)를 줄이려고 만들었고, 실제 촬영 데이터가 아니다.

| | Simple 합성 | Realistic 합성 |
| :-- | :-- | :-- |
| 바탕 재질 | 수식으로 만든 부위별 단색 | 각 치아 메쉬의 기존 생성 텍스처(R01 원래 이미지 결과) |
| 편집 | 색·roughness·줄무늬 | 부위별 밝기·색조·채도·roughness·줄무늬 |
| 렌더 (카메라 동일) | 빛 두 개 | HDRI 조명, SSAO, tone mapping |
| 정답 − reference 밝기 (치아 / 잇몸) | +9.6 / +8.1 | +0.4 / −0.6 (노출을 맞춤) |

**Realistic 합성을 만드는 순서** : 한 시점의 이미지를 덧씌우는 것이 아니라, 3D 메쉬 표면 전체의 재질을 바꾼 뒤 렌더한다.

1. R01 원래 이미지로 이미 생성해 둔 3D 결과 6개(TRELLIS.2·③ × seed 0·1·42) 중 하나를 고른다. 품질 기준 없이 무작위로 고르되, 치아 메쉬와 묶음 번호로 난수를 고정해 다시 만들어도 같다. 한 묶음의 reference 네 장은 같은 결과를 바탕으로 한다.
2. 표면점 20만 개마다 그 결과의 가장 가까운 점에서 색과 roughness를 가져온다.
3. 치아와 잇몸을 따로 편집한다. 이 결과가 **정답 재질**이다.
4. 정답 재질을 입힌 메쉬를 위 45°에서 렌더해 **reference**를 만든다.

바탕이 생성 결과이고 편집은 점 사이의 색 차이를 유지하므로, 원래의 얼룩이나 색 번짐이 정답에 일부 남을 수 있다(정도는 확인하지 않았다).

| | 원래 | 치아만 바꿈 | 잇몸만 바꿈 | 둘 다 바꿈 |
| :-- | :-: | :-: | :-: | :-: |
| Realistic 합성 reference (색 편집) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D00_ref.png" width="130" alt="Realistic 합성 색 편집, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D10_ref.png" width="130" alt="Realistic 합성 색 편집, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D01_ref.png" width="130" alt="Realistic 합성 색 편집, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D11_ref.png" width="130" alt="Realistic 합성 색 편집, 둘 다 바꿈"> |
| 정답 base color (색 편집) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D00_gt.png" width="130" alt="정답 색 편집, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D10_gt.png" width="130" alt="정답 색 편집, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D01_gt.png" width="130" alt="정답 색 편집, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D11_gt.png" width="130" alt="정답 색 편집, 둘 다 바꿈"> |

- 위 그림은 색 편집 묶음 하나의 reference와 정답이다. CSA (Mixed)는 두 데이터를 함께 학습한 모델이며, 모델 구조, 손실, 7:3 분할은 세 모델 모두 같다. 다른 예시는 Appendix D에 있다.

## 4. 실험 결과

### 4.1 Simple 합성 학습에서 드러난 문제

- Simple 합성 평가에서 CSA (Simple)는 ③ 대비 목표 부위 색상 오차를 12.61에서 5.33으로, 보호 부위 변화를 3.93에서 0.27로 줄였다. 다만 Simple 합성은 학습과 평가가 같은 색 범위를 공유하므로, 새 형상에 대한 검증에 해당한다.
- **밝기 과다** : R01에서 치아 L\* 82, 잇몸 74로 reference(70, 60)보다 크게 밝았다.
  - Coefficient Supervision Loss를 끈 같은 조건에서 Target Loss를 포함한 네 실행은 모두 밝기가 넘쳤고(치아 79\~81), 포함하지 않은 네 실행은 reference 수준이었다(치아 69\~71).
  - Simple 합성 데이터는 정답 base color가 reference 이미지보다 L\* 8\~10 밝다.
  - Target Loss와 Simple 합성 데이터의 reference–정답 밝기 차이가 출력의 과도한 밝기 상승에 영향을 미친 것으로 판단된다. 두 요소의 영향을 뒷받침하는 결과이며, 인과관계를 완전히 입증한 것은 아니다(Appendix B.1·B.2).
- **무늬 소실** : 줄무늬 방향 편집에서 정답의 무늬 세기는 치아 1.17, 잇몸 1.34였지만 CSA (Simple)는 0.28, 0.17이었다. Simple 합성 정답이 대부분 단색이어서, ③의 고주파 성분을 지우도록 학습된 것으로 보인다(R01 치아 L\* 분해에서 72% 제거, Appendix B.3).

### 4.2 정량 비교

| 평가 치아 메쉬 3개 평균 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Realistic 합성 색상 오차 (ΔE00) ↓** 전체 | 13.10 | 12.18 | 10.44 | 11.75 | **8.24** | 8.45 |
| 　가시 / 비가시 | 12.66 / 13.89 | 11.87 / 12.74 | 10.52 / 10.28 | 12.26 / 10.81 | **7.93** / 8.81 | 8.38 / **8.59** |
| **Realistic 합성 보호 부위 변화 (ΔE00) ↓** 전체 | 3.53 | 3.33 | 2.74 | **0.39** | 0.70 | 0.61 |
| 　가시 / 비가시 | 3.38 / 3.79 | 3.17 / 3.62 | 2.60 / 3.00 | **0.39 / 0.39** | 0.67 / 0.74 | 0.58 / 0.66 |
| **Realistic 합성 roughness 오차 ↓** | 0.325 | 0.325 | 0.325 | **0.190** | 0.228 | 0.213 |
| **R01 잇몸 색상 변화 추종도** (1이 이상적) | 0.49 | 0.48 | 1.00 | **1.00** | 0.94 | **1.00** |
| **R01 보호 부위 변화 (ΔE00) ↓** | 2.91 | 2.80 | 2.31 | **0.22** | 0.54 | 0.36 |
| **R01 잇몸색 침범 면적 ↓** 전체 | 10.2% | 8.1% | 14.7% | **0%** | 2.0% | **0%** |
| 　가시 / 비가시 | 8.2 / 19.7% | 6.8 / 14.5% | 11.9 / 28.3% | **0 / 0%** | 1.6 / 3.6% | **0 / 0%** |
| **R01 밝기 L\*** 치아 / 잇몸 (reference 70 / 60) | 63 / 49 | 65 / 47 | 65 / 47 | 82 / 74 | **68 / 58** | **69** / 63 |

- R01 잇몸 색상 변화 추종도는 잇몸 색만 바꾼 Gemini realistic reference에서 출력 잇몸이 바꾼 색 방향으로 움직인 비율이고, R01 보호 부위 변화는 그때 치아가 움직인 정도이다. 평균색 보정은 ③ 결과의 부위 평균 색을 reference에 맞춘 비교군이다.
- **색상 오차** : CSA (Realistic)·(Mixed)가 가장 낮고 서로 비슷하다. CSA (Simple)는 ③과 큰 차이가 없다.
- **보호 부위 변화** : CSA 세 모델 모두 ③보다 79\~88% 작다. CSA (Simple)가 가장 작고 침범 면적도 0%이지만, 출력 전체가 밝아진 영향이 섞여 있다.
- **밝기와 채도** : CSA (Realistic)·(Mixed)의 밝기는 reference와 3.1 이내로 맞지만, 채도는 더 높다(R01 치아 28\~29, reference 16).
- **가시·비가시 영역** : 비가시 영역에서도 개선된다(CSA (Realistic)는 ③ 대비 색상 오차 −30.8%, 보호 부위 변화 −79.6%). 다만 오차는 가시 영역보다 조금 크다.
- **평균색 보정** : 색상 오차를 14%만 줄이고 침범 면적은 늘어난다. CSA의 개선은 평균 색 맞추기만으로는 설명되지 않는다.

### 4.3 대표 사례

**색상 전달 성공 사례** : Realistic 합성, 평가 치아 3, 치아만 바꿈(색 편집)

| 시점 | reference | ③ | CSA (Simple) | CSA (Realistic) | CSA (Mixed) | 정답 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 앞니 정면 | <img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D10.png" width="120" alt="치아만 바꿈 reference"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_labial.png" width="120" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_old_projected_labial.png" width="120" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_projected_labial.png" width="120" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_labial.png" width="120" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_labial.png" width="120" alt="치아만 바꿈, 정답, 앞니 정면"> |

- 정답은 노란 치아와 자홍색 잇몸이다. CSA (Realistic)와 (Mixed)는 두 색이 정답에 가깝지만, CSA (Simple)는 잇몸이 연분홍으로 바랬다.

**비가시 영역의 색상 침범 개선 사례** : R01, 평가 치아 3, 잇몸만 바꾼 reference

| 시점 | reference | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 앞니 정면 | <img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_B.png" width="120" alt="잇몸만 바꿈 reference"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_labial.png" width="120" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_labial.png" width="120" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_labial.png" width="120" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_labial.png" width="120" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_labial.png" width="120" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> |
| 뒤쪽 |  | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_lingual.png" width="120" alt="잇몸만 바꿈, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_lingual.png" width="120" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_lingual.png" width="120" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_lingual.png" width="120" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_lingual.png" width="120" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

- 이 치아 메쉬의 비가시 영역 침범 면적은 ③ 23.0%, 평균색 보정 42.5%, CSA (Simple) 0%, CSA (Realistic) 8.7%, CSA (Mixed) 0%이다(seed 세 회 평균).
- ③은 잇몸이 reference보다 붉고 진하며, 평균색 보정은 잇몸과 어금니 주변이 보랏빛이다. CSA (Realistic)의 분홍 잇몸이 reference와 가장 비슷하고, CSA (Simple)는 전체가 하얗게 바랬다.

**무늬 전달 실패 사례** : Realistic 합성, 평가 치아 1, 잇몸만 바꿈(줄무늬 방향 편집)

| 시점 | reference | ③ | CSA (Simple) | CSA (Realistic) | CSA (Mixed) | 정답 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 앞니 정면 | <img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778p_D01.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집 reference"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_ON_labial.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_old_projected_labial.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_projected_labial.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_mix_labial.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_GT_labial.png" width="120" alt="잇몸만 바꿈, 줄무늬 방향 편집, 정답, 앞니 정면"> |

- 정답 잇몸에는 뚜렷한 사선 줄무늬가 있고, ③에도 reference 방향의 줄무늬가 일부 남아 있다. CSA 세 모델은 모두 줄무늬가 거의 사라졌다.
- CSA (Realistic)의 무늬 세기는 정답 무늬의 유무와 관계없이 ③의 약 30\~50%로 일정했다. 무늬를 전달하는 것이 아니라 ③의 결을 일부 남기는 수준이므로, 무늬 전달 성능이 불충분하다(Appendix C.1).

### 4.4 Ablation Study

| Realistic 합성으로 학습 | Realistic 합성 색상 오차 | 보호 부위 변화 | R01 밝기 치아 / 잇몸 | R01 잇몸 색상 변화 추종도 |
| :-- | :-: | :-: | :-: | :-: |
| CSA | 8.24 | 0.70 | 68 / 58 | 0.94 |
| Coefficient Supervision Loss 제거 | 8.82 | 0.47 | 67 / 58 | 0.89 |
| ③만 입력 (TRELLIS.2 − ③ 입력 제거) | 8.58 | 0.58 | 67 / 57 | 0.90 |
| Target·Coefficient Supervision Loss 제거 | 8.88 | 0.36 | 60 / 51 | 0.82 |
| Paired·Coefficient Supervision Loss 제거 | 7.51 | 1.75 | 65 / 54 | 0.89 |

- 색상 변화 추종도는 reference에서 바꾼 색 방향으로 출력이 움직인 비율이며, 1이 가장 좋다.
- **Coefficient Supervision Loss** : 제거하면 색상 오차는 나빠지고 보호 부위 변화는 좋아져, 독립적인 기여가 확인되지 않는다(Appendix B.3·B.4).
- **두 생성 결과의 차이** : ③만 입력해도 CSA와 비슷하여, 두 번 생성하는 비용을 정당화하기 어렵다.
- **Target Loss** : Realistic 학습에서 Coefficient Supervision Loss에 더해 이것까지 빼면 출력이 reference보다 어두워지고 추종도가 떨어진다. 밝기에 주는 영향은 학습 데이터에 따라 방향이 다르다(Appendix B.1·B.2).
- **Paired Loss** : 모두 빼면 색상 오차는 가장 낮지만 보호 부위 변화가 2.5배로 커진다. 보호 부위 유지에 필요하다.
- 구조 요소(부위별 패치 attention, Multi-scale 분해, 경계 인접 표시)의 ablation은 아직 하지 않았다.

## 5. 결론 및 향후 계획

**성과**

- 학습하지 않은 치아 메쉬에서 목표 부위 외관 정확도와 보호 부위 유지를 함께 개선하였고, 비가시 영역에서도 같은 경향을 보였다.
- Simple 합성 학습의 밝기 과다 원인을 좁혔고, 학습 데이터를 바꾸어 밝기를 reference 수준으로 맞추었다.
- 현재 평가 결과를 종합하면 가장 균형 잡힌 모델은 CSA (Mixed)이다. Simple 합성 평가에서 색상 오차가 가장 낮았고(5.12, Appendix C.1), Realistic 합성 평가와 R01 침범 면적에서도 CSA (Realistic)와 비슷하거나 더 나았다.

**한계**

- Coefficient Supervision Loss와 두 생성 결과 차이 성분의 독립적인 기여가 확인되지 않았다.
- 무늬 전달 성능이 불충분하고, 채도가 reference보다 높다.
- CSA (Realistic)는 CSA (Simple)보다 보호 부위 변화가 크다.
- 학습 seed 한 개, 평가 치아 메쉬 3개의 결과이므로 모델 간 작은 차이는 통계적으로 확인하지 않았다.

**다음 실험**

- residual 경로를 제한하거나 고주파 성분을 보존하는 손실을 더해 무늬 전달 개선을 시도한다.
- 구조 요소 ablation과 여러 학습 seed 반복을 진행한다.
- 교수님이 정하신 순서에 따라 소파·셔츠의 같은 범주 학습·평가를 진행하고, 이후 범주 간 평가로 넘어간다.

## Appendix

<details>
<summary><b>A. 세부 구현</b></summary>

**Multi-scale 분해**

| 성분 | 정의 |
| :-- | :-- |
| 저주파 | 같은 부위의 가까운 점 48개 평균 |
| 중주파 | 가까운 점 8개 평균 − 48개 평균 |
| 고주파 | 원래 값 − 가까운 점 8개 평균 |

- 보정 채널은 L\*, a\*, b\*(100으로 나눈 값)와 roughness이며, metallic은 ③을 그대로 쓴다.
- ③ 결과와 TRELLIS.2 − ③ 차이에 같은 분해를 적용한다.

**Feature와 구조**

| 구성 | 내용 |
| :-- | :-- |
| 표면점 feature (33) | ③의 세 성분 × 네 채널(12), ③의 부위 평균(4), TRELLIS.2 − ③의 같은 구성(16), 다른 부위와의 인접 여부(1) |
| 부위별 reference 패치 (32 × 14) | 부위 영역을 면적 기준으로 나눈 패치 32개. 패치마다 Lab 평균 3, Lab 표준편차 3, 결 세기 4, 위치 2, 면적 비율 1, 상수 1 |
| query MLP | 33 → 64 → 64 |
| key·value MLP | 14 → 64 → 128 (key 64, value 64) |
| attention | 단일 head, 동일 부위 패치 32개 |
| 출력 MLP | query 64 + attention 결과 64 + 기준값 4 → 64 → 28 |

- 기준값은 reference 부위 평균 Lab − ③ 부위 평균 Lab(3)과 부위 존재 표시(1)이다.
- 출력 28개는 네 채널 × (세 성분 × 계수 두 개 + residual 한 개)이다. α, β는 tanh로 −1\~1에 제한한다.
- 출력 MLP의 마지막 층을 0으로 초기화하여, 학습 시작 시 출력이 ③과 같게 하였다. 학습 파라미터는 25,948개이다.

**손실과 최적화**

| 손실 | 가중치 |
| :-- | :-: |
| Reconstruction Loss | 1 |
| Target Loss | 1 |
| Protect Loss | 2 |
| Joint Loss | 0.25 |
| Detail Loss | 0.5 |
| Coefficient Supervision Loss | 0.1 |

- 거리는 Lab/100 절대 오차 평균에 roughness 절대 오차 × 0.25를 더한 값이다.
- 1,200 step, 한 번에 표면점 512개(치아·잇몸 절반씩, 가시·비가시 영역 고르게) × 네 장, AdamW, 학습률 0.001, 학습 seed 47을 사용하였다.
- 추론에는 reference 한 장만 필요하며, 정답과 편집 쌍은 쓰지 않는다. 처리 시간은 TRELLIS.2 약 9초, ③ 약 10초, 보정 1\~2초이다.

**Realistic 합성 데이터**

- 생성 텍스처는 R01 원래 이미지로 이미 생성한 TRELLIS.2·③ 결과(seed 0·1·42) 6개 중 하나를 쓴다.
- 색 편집은 목표 부위 a\*b\* 이동 10\~24, 밝기 ±12이다. 원래 재질도 밝기 −4\~+14, 채도 ×0.5\~1.05 범위로 뽑아 Gemini 이미지 수준의 연한 색을 포함시켰다. 나머지 편집은 Simple 합성과 같은 방식이다.
- 렌더는 위 45° orthographic 카메라(512px), forest HDRI, SSAO(세기 1.5), ACES tone mapping을 쓰고, 편집마다 해 방향을 ±60° 돌렸다. 노출 상수는 0.70이다.

**평가 지표**

| 지표 | 정의 | 좋은 방향 |
| :-- | :-- | :-: |
| 목표 부위 색상 오차 | 목표 부위 표면점의 출력–정답 ΔE00 평균 | 낮음 |
| 보호 부위 변화 | 다른 부위만 바꾼 두 reference 사이 보호 부위 표면점의 ΔE00 평균 | 0 |
| roughness 오차 | 목표 부위 출력–정답 roughness 절대 오차(0\~1) | 낮음 |
| 무늬 세기 | 같은 부위 가까운 이웃 점과의 L\* 차이 평균 | 정답에 가까움 |
| 밝기 L\* / 채도 C\* | 출력 부위 평균, reference 이미지 부위 평균과 비교 | reference에 가까움 |
| 색상 변화 추종도 | reference에서 바꾼 색 방향으로 출력의 같은 부위가 움직인 비율 | 1 |
| 반대 방향 이동 | 바꾸지 않은 부위가 바꾼 색의 반대 방향으로 움직인 비율 | 0 |
| 잇몸색 침범 면적 | 출력 치아 중 치아색보다 잇몸색에 가까운 표면 비율(a\*b\* 색조 기준) | 낮음 |

- 수치는 평가 치아 메쉬별로 평균한 뒤 세 개를 평균한 값이다. 생성은 seed 42 한 회이며, R01 평가만 기존 생성 결과(seed 0·1·42)를 다시 써서 세 회를 평균하였다.
- R01 잇몸색 침범 면적의 가시 영역 값은 저장된 전체·비가시 영역 값과 치아 표면점 수 비율로 계산하였다.

</details>

<details>
<summary><b>B. 원인 분석</b></summary>

**B.1 손실 8조합 (Simple 합성 학습, Coefficient Supervision Loss 제외, CPU 학습)**

| 사용 손실 (Reconstruction·Detail 공통) | Simple 합성 색상 오차 (비가시) | Simple 합성 보호 부위 변화 (비가시) | R01 잇몸 색상 변화 추종도 | R01 보호 부위 변화 | R01 밝기 치아 / 잇몸 (reference 70 / 60) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ③ | 12.61 (12.67) | 3.93 (3.97) | 0.48 | 2.80 | 65 / 47 |
| 없음 | 4.98 (5.12) | 1.07 (1.07) | 0.94 | 0.72 | 69 / 61 |
| Target | 4.79 (4.97) | 0.55 (0.55) | 0.98 | 0.37 | **79 / 71** |
| Protect | **4.24 (4.28)** | 0.19 (0.18) | 0.92 | 0.16 | 69 / 61 |
| Joint | 4.45 (4.58) | 0.77 (0.77) | 0.92 | 0.48 | 69 / 63 |
| Target + Protect | 4.66 (4.78) | 0.22 (0.21) | 0.98 | 0.23 | **80 / 72** |
| Target + Joint | 4.53 (4.70) | 0.48 (0.47) | 0.98 | 0.32 | **80 / 71** |
| Protect + Joint | 4.33 (4.37) | **0.14 (0.14)** | 0.94 | **0.14** | 71 / 62 |
| Target + Protect + Joint | 4.75 (4.86) | 0.21 (0.21) | 0.99 | 0.19 | **81 / 72** |

- Target Loss를 포함하면 밝기가 9\~11 높아졌고, Protect·Joint Loss는 밝기에 거의 영향을 주지 않았다.
- 보호 부위 변화는 주로 Protect Loss로 줄었으며(1.07 → 0.19), Joint Loss는 Protect Loss와 함께 쓸 때 가장 낮았다(0.14).
- 이 비교만 CPU로 학습하였다. 같은 구성을 GPU로 학습한 Coefficient Supervision Loss 제거 모델(5.15 / 0.20)과 색상 오차가 0.4 차이 나므로, 이 표 안에서만 비교한다.
- R01 잇몸색 침범 면적은 손실 없음 0.2%, Joint만 0.03%, 나머지 0%였다.

**B.2 학습 데이터의 밝기 관계 (학습 치아 메쉬 7개 × 편집 4종 × reference 네 장, 부위 평균 L\*)**

| 학습 데이터 | reference 이미지 | ③ 출력 | 정답 base color | 정답 − reference |
| :-- | :-: | :-: | :-: | :-: |
| Simple 합성 : 치아 / 잇몸 | 66.2 / 50.1 | 67.2 / 42.1 | 75.7 / 58.2 | +9.6 / +8.1 |
| Realistic 합성 : 치아 / 잇몸 | 64.3 / 46.8 | 61.2 / 43.6 | 64.8 / 46.2 | +0.4 / −0.6 |

- 정답 − ③을 reference − ③에 회귀하면 Simple 합성은 치아 기울기 0.95·절편 9.5, 잇몸 1.09·7.4이고, Realistic 합성은 치아 0.78·1.1, 잇몸 0.68·0.4이다.
- 이 관계를 R01에 적용한 예측은 Simple 합성 치아 약 80·잇몸 약 69, Realistic 합성 치아 약 70·잇몸 약 56이다. 각각 Target Loss를 쓴 실행의 실제 밝기와 가깝다.
- 편집 전후 변화의 비(정답 변화 / reference 변화, 색·복합 외관 편집)는 Simple 합성 1.14, Realistic 합성 1.16으로 비슷하다. 두 데이터의 주된 차이는 절편이다.

**B.3 출력 분해 (R01 원래 reference, seed 42, 평가 치아 메쉬 3개 평균, 치아 L\*)**

| 실행 | ③ 저주파 계수 α | 저주파 기여 | residual 기여 | TRELLIS.2 − ③ 기여 | ③ 고주파 계수 α | 출력 − ③ |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| CSA (Simple) | −0.55 | −33.5 | +55.0 | −0.2 | −0.72 | +21.5 |
| Coefficient Supervision Loss 제거 (Simple 학습) | −0.74 | −45.5 | +65.4 | −0.1 | −0.96 | +20.0 |
| Paired·Coefficient Supervision Loss 제거 (Simple 학습) | −0.37 | −22.7 | +31.1 | −0.6 | −0.90 | +8.0 |
| CSA (Realistic) | −0.45 | −27.3 | +34.2 | −0.2 | −0.62 | +6.8 |
| CSA (Mixed) | −0.57 | −34.8 | +42.4 | −0.2 | −0.72 | +7.5 |

- 모든 실행에서 ③ 저주파 성분을 37\~74% 줄이고, 그 자리를 residual(reference 패치에서 나온 값)로 채웠다. ③ 고주파 성분은 62\~96% 지웠다.
- 설계 의도는 ③의 성분을 성분별로 키우고 줄이는 것이었지만, R01 치아 L\*에서는 residual이 출력 색의 주된 출처였다. 다른 채널과 평가에서는 분해하지 않았다.

**B.4 Coefficient Supervision Loss 점검**

- 식은 지침서와 일치한다. 편집 쌍 4개, 성분, 채널마다 2×2 ridge(목표 1 / 보호 2, λ = 0.05·trace + 0.002²), clip ±1, 신뢰도 가중을 쓰며, 입력 채널 위치도 보정식과 맞다.
- 학습 중 이 손실은 0.30에서 0.36으로 줄지 않았고, 같은 기간 Reconstruction Loss는 0.23에서 0.05로 줄었다.
- 정답으로 푼 계수는 색 편집에서 β +0.35를 요구하지만, 모델 예측은 0 근처였다.
- 중주파·고주파 성분의 신뢰도는 0.07\~0.38로 낮아, 사실상 저주파 성분만 지도한다.

**B.5 색 변환 점검**

- sRGB 0.5 회색은 L\* 53.39, 흰색은 100으로 표준값과 같고, sRGB → Lab → sRGB round-trip 오차는 1e−14이다.
- 모델 입력, 출력, reference 패치가 모두 Lab/100의 같은 단위여서, 밝기 과다는 변환 문제가 아니다.

**B.6 학습·평가 분리 점검**

- 같은 환자의 위·아래턱은 같은 ID를 쓴다. ID 11개가 모두 달라 환자 중복이 없다.
- Simple 합성 재질은 학습(편집 index 0\~3)과 평가(4\~7)가 같은 치아다운 색 범위를 공유한다. 따라서 Simple 합성 평가는 새 재질 색에 대한 검증이 아니다.
- R01 이미지와 평가 치아 메쉬는 학습에 쓰지 않았다. 다만 Realistic 합성 평가 데이터는 평가 치아 메쉬의 R01 원래 이미지로 만든 생성 텍스처를 바탕으로 하므로, R01 평가와 완전히 독립적이지는 않다.

</details>

<details>
<summary><b>C. 전체 수치</b></summary>

**C.1 목표 부위 외관**

| 평가 치아 메쉬 3개 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Simple 합성 색상 오차 (비가시) | 12.16 (12.10) | 12.61 (12.67) | 10.84 (10.86) | 5.33 (5.47) | 7.84 (7.86) | **5.12 (5.22)** |
| Simple 합성 roughness 오차 | 0.164 | 0.166 | 0.166 | **0.079** | 0.085 | 0.090 |
| Simple 합성 색 편집 : 치아 무늬 세기 (정답 0.14) | 1.22 | 1.48 | 1.48 | 0.19 | 0.74 | 0.34 |
| Simple 합성 줄무늬 방향 편집 : 치아 / 잇몸 무늬 세기 (정답 1.17 / 1.34) | 2.36 / 0.97 | 2.29 / 0.92 | 2.29 / 0.92 | 0.28 / 0.17 | 1.13 / 0.53 | 0.71 / 0.41 |
| Realistic 합성 줄무늬 방향 편집 : 치아 / 잇몸 무늬 세기 (정답 3.04 / 1.68) | 4.11 / 1.75 | 4.40 / 1.77 | 4.40 / 1.77 | 0.43 / 0.23 | 1.21 / 0.66 | 1.22 / 0.68 |
| R01 잇몸 색상 변화 추종도 (비가시) | 0.49 (0.49) | 0.48 (0.48) | 1.00 (1.00) | 1.00 (1.00) | 0.94 (0.94) | 1.00 (1.00) |
| R01 채도 C\* 치아 / 잇몸 (reference 16 / 27) | 27 / 39 | 27 / 39 | 16 / 27 | 24 / 34 | 29 / 36 | 28 / 36 |
| lower 색상 변화 추종도 치아 / 잇몸 | 0.55 / 0.85 | 0.63 / 0.90 | 1.00 / 1.00 | 0.70 / 0.84 | 0.75 / 0.95 | 0.87 / 0.89 |
| lower 밝기 L\* 치아 / 잇몸 (reference 78 / 63) | 52 / 39 | 54 / 37 | 54 / 37 | 90 / 77 | 73 / 56 | **78 / 64** |
| lower 채도 C\* 치아 / 잇몸 (reference 15 / 25) | 36 / 42 | 32 / 40 | 15 / 25 | 19 / 31 | 27 / 33 | 24 / 34 |

- lower는 12/22 노트의 학습하지 않은 치아 메쉬와 realistic reference(정면·사선·위쪽 × 원래·치아만·잇몸만·둘 다 바꿈)이다.
- 평균색 보정의 색상 변화 추종도는 정의상 1이다.
- CSA (Realistic)의 Simple 합성 치아 무늬 세기는 색 편집(정답 0.14)에서 0.74, 줄무늬 방향 편집(정답 1.17)에서 1.13으로 모두 ③의 약 50%이다. 줄무늬 방향 편집에서 수치가 정답에 가까운 것은 줄무늬를 전달해서가 아니라 ③의 결이 일부 남은 결과이다.

**C.2 보호 부위와 침범**

| 평가 치아 메쉬 3개 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Simple 합성 보호 부위 변화 (비가시) | 4.00 (4.03) | 3.93 (3.97) | 3.33 (3.38) | **0.27 (0.26)** | 1.24 (1.25) | 0.62 (0.62) |
| R01 보호 부위(치아) 변화 : 전체 / 가시 / 비가시 | 2.91 / 2.91 / 2.92 | 2.80 / 2.79 / 2.84 | 2.31 / 2.29 / 2.36 | **0.22 / 0.20 / 0.28** | 0.54 / 0.54 / 0.55 | 0.36 / 0.35 / 0.39 |
| R01 치아 반대 방향 이동 | −0.08 | −0.08 | 0.00 | 0.01 | 0.00 | 0.01 |
| lower 잇몸 반대 방향 이동 (치아만 바꿈, 비가시) | −0.41 (−0.38) | −0.47 (−0.45) | 0.00 (0.02) | 0.00 (0.00) | −0.11 (−0.10) | −0.03 (−0.03) |
| lower 치아 반대 방향 이동 (잇몸만 바꿈) | −0.13 | −0.24 | 0.00 | 0.01 | −0.04 | 0.00 |
| lower 잇몸색 침범 면적 (비가시) | 22.3% (37.2%) | 10.4% (20.9%) | 17.8% (38.8%) | 0% (0%) | 0.5% (1.3%) | 0% (0%) |

- 12/22의 남은 문제였던 lower의 잇몸 반대 방향 이동은 ③ −0.47에서 CSA (Mixed) −0.03으로 줄었다.

**C.3 Ablation 전체**

| 실행 | Target | Protect | Joint | Coefficient | TRELLIS.2 − ③ 입력 | Simple 학습 : Simple 합성 색상 오차 / 보호 | Simple 학습 : R01 보호 / 밝기 | Realistic 학습 : Simple 합성 색상 오차 / 보호 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| CSA | ✓ | ✓ | ✓ | ✓ | ✓ | 5.33 / 0.27 | 0.22 / 82·74 | 7.84 / 1.24 |
| Coefficient Supervision Loss 제거 | ✓ | ✓ | ✓ | | ✓ | 5.15 / 0.20 | 0.19 / 81·73 | 8.21 / 1.05 |
| ③만 입력 | ✓ | ✓ | ✓ | ✓ | | 5.45 / 0.19 | 0.19 / 83·73 | 8.27 / 1.19 |
| Target·Coefficient Supervision Loss 제거 | | ✓ | ✓ | | ✓ | 4.33 / 0.14 \* | 0.14 / 71·62 \* | 10.89 / 0.65 |
| Protect Loss만 | | ✓ | | | ✓ | 4.24 / 0.19 \* | 0.16 / 69·61 \* | 10.27 / 0.75 |
| Paired·Coefficient Supervision Loss 제거 | | | | | ✓ | 4.56 / 1.01 | 0.69 / 69·61 | 8.60 / 2.16 |

- \* B.1의 CPU 학습 결과이다. 모든 실행에 Reconstruction·Detail Loss가 공통으로 들어간다.
- Realistic 학습의 Protect Loss만 모델은 Realistic 합성 색상 오차 8.57, 보호 부위 변화 0.44, R01 밝기 61 / 51이다.
- Simple 학습에서 Coefficient Supervision Loss 제거는 평가 치아 메쉬 3개 모두에서 CSA보다 색상 오차가 0.18, 보호 부위 변화가 0.06 낮았다. CSA가 앞선 것은 roughness 오차(0.079 vs 0.083)뿐이다.

**C.4 치아 메쉬별**

| 평가 치아 | 지표 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | Simple 합성 색상 오차 / 보호 | 11.20 / 3.86 | 10.68 / 3.92 | 9.75 / 3.58 | 5.85 / 0.24 | 8.01 / 1.12 | 5.01 / 0.55 |
| 2 | Simple 합성 색상 오차 / 보호 | 13.63 / 3.61 | 14.43 / 3.34 | 11.65 / 3.08 | 5.03 / 0.27 | 7.84 / 1.16 | 5.46 / 0.58 |
| 3 | Simple 합성 색상 오차 / 보호 | 11.66 / 4.53 | 12.73 / 4.52 | 11.13 / 3.33 | 5.10 / 0.29 | 7.67 / 1.43 | 4.91 / 0.72 |
| 1 | Realistic 합성 색상 오차 / 보호 | 12.71 / 3.39 | 11.23 / 2.98 | 9.58 / 2.57 | 11.11 / 0.33 | 8.09 / 0.63 | 7.69 / 0.58 |
| 2 | Realistic 합성 색상 오차 / 보호 | 13.06 / 4.25 | 13.11 / 3.94 | 11.33 / 3.12 | 13.13 / 0.42 | 8.56 / 0.95 | 8.64 / 0.73 |
| 3 | Realistic 합성 색상 오차 / 보호 | 13.54 / 2.94 | 12.21 / 3.08 | 10.42 / 2.54 | 11.00 / 0.41 | 8.08 / 0.52 | 9.04 / 0.51 |
| 1 | R01 보호 / 침범 면적 | 2.43 / 6.4% | 2.31 / 4.1% | 1.91 / 9.9% | 0.16 / 0% | 0.44 / 0.45% | 0.30 / 0% |
| 2 | R01 보호 / 침범 면적 | 2.74 / 9.1% | 2.55 / 8.1% | 1.78 / 12.4% | 0.22 / 0% | 0.52 / 1.3% | 0.31 / 0% |
| 3 | R01 보호 / 침범 면적 | 3.57 / 15.1% | 3.56 / 12.2% | 3.24 / 21.8% | 0.27 / 0% | 0.66 / 4.2% | 0.47 / 0% |
| 1 | R01 밝기 치아 / 잇몸 (reference 69 / 58) | 63 / 50 | 64 / 48 | 64 / 48 | 81 / 71 | 67 / 57 | 68 / 62 |
| 2 | R01 밝기 치아 / 잇몸 (reference 71 / 63) | 59 / 46 | 61 / 45 | 61 / 45 | 82 / 75 | 69 / 60 | 69 / 65 |
| 3 | R01 밝기 치아 / 잇몸 (reference 71 / 60) | 66 / 51 | 68 / 49 | 68 / 49 | 83 / 74 | 69 / 59 | 69 / 63 |

- 평가 치아 1은 0166M778, 2는 FJPU30RL, 3은 01J4YSDX이다.

</details>

<details>
<summary><b>D. 전체 이미지</b></summary>

**학습 reference 예시**

| | Simple 합성 reference (색 묶음) | Realistic 합성 reference (복합 외관 편집) | 정답 base color (복합 외관 편집) | 같은 치아 메쉬의 R01 reference (평가 전용) |
| :-- | :-: | :-: | :-: | :-: |
| 원래 | <img src="../../docs/assets/meetings/20261227/csa/oldtrain_0_D00_ref.png" width="150" alt="Simple 합성, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D00_ref.png" width="150" alt="Realistic 합성 복합 외관 편집, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D00_gt.png" width="150" alt="정답 복합 외관 편집, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/ref_r01_211UTGV1_A.png" width="150" alt="R01 reference"> |
| 치아만 바꿈 | <img src="../../docs/assets/meetings/20261227/csa/oldtrain_0_D10_ref.png" width="150" alt="Simple 합성, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D10_ref.png" width="150" alt="Realistic 합성 복합 외관 편집, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D10_gt.png" width="150" alt="정답 복합 외관 편집, 치아만 바꿈"> |  |
| 잇몸만 바꿈 |  | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D01_ref.png" width="150" alt="Realistic 합성 복합 외관 편집, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D01_gt.png" width="150" alt="정답 복합 외관 편집, 잇몸만 바꿈"> |  |
| 둘 다 바꿈 |  | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D11_ref.png" width="150" alt="Realistic 합성 복합 외관 편집, 둘 다 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D11_gt.png" width="150" alt="정답 복합 외관 편집, 둘 다 바꿈"> |  |

**본문 사례의 전체 비교군**

색상 전달 성공 사례

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

비가시 영역의 색상 침범 개선 사례

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

무늬 전달 실패 사례

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈 (줄무늬 방향 편집)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778p_D01.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_E0_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_ON_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_GT_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 방향 편집), 정답, 뒤쪽"> |

**Simple 합성 평가**

평가 치아 2, 치아만 바꿈(색 편집)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (색 편집)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_FJPU30RL_D10.png" width="150" alt="치아만 바꿈 (색 편집) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_labial.png" width="150" alt="치아만 바꿈 (색 편집), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (색 편집), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_labial.png" width="150" alt="치아만 바꿈 (색 편집), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (색 편집), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (색 편집), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (색 편집), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_labial.png" width="150" alt="치아만 바꿈 (색 편집), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (색 편집), 정답, 뒤쪽"> |

평가 치아 1, 치아만 바꿈(줄무늬 방향 편집) : 정답 잇몸의 줄무늬가 CSA 세 모델에서 모두 사라졌다.

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (줄무늬 방향 편집)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_0166M778_D10.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 정답, 뒤쪽"> |

평가 치아 3, 치아만 바꿈(색 편집)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (색 편집)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_01J4YSDX_D10.png" width="150" alt="치아만 바꿈 (색 편집) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_labial.png" width="150" alt="치아만 바꿈 (색 편집), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (색 편집), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_labial.png" width="150" alt="치아만 바꿈 (색 편집), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (색 편집), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (색 편집), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (색 편집), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (색 편집), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_labial.png" width="150" alt="치아만 바꿈 (색 편집), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (색 편집), 정답, 뒤쪽"> |

**Realistic 합성 평가**

평가 치아 1, 치아만 바꿈(줄무늬 방향 편집)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (줄무늬 방향 편집)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778p_D10.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_E0_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_ON_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_old_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_GT_labial.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 방향 편집), 정답, 뒤쪽"> |

평가 치아 2, 치아만 바꿈

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_FJPU30RL_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

평가 치아 2, 잇몸만 바꿈

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_FJPU30RL_D01.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_GT_labial.png" width="150" alt="잇몸만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈, 정답, 뒤쪽"> |

평가 치아 3, 잇몸만 바꿈

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D01.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_GT_labial.png" width="150" alt="잇몸만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈, 정답, 뒤쪽"> |

평가 치아 1, 치아만 바꿈

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

**R01 평가**

평가 치아 2

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_FJPU30RL_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

평가 치아 1

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_0166M778_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

평가 치아 3, 원래 reference

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **원래 reference**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_A.png" width="150" alt="원래 reference reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_labial.png" width="150" alt="원래 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_lingual.png" width="150" alt="원래 reference, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_labial.png" width="150" alt="원래 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_lingual.png" width="150" alt="원래 reference, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_mean_ab_labial.png" width="150" alt="원래 reference, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_mean_ab_lingual.png" width="150" alt="원래 reference, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_labial.png" width="150" alt="원래 reference, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_lingual.png" width="150" alt="원래 reference, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_projected_labial.png" width="150" alt="원래 reference, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_projected_lingual.png" width="150" alt="원래 reference, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_mix_labial.png" width="150" alt="원래 reference, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_mix_lingual.png" width="150" alt="원래 reference, CSA (Mixed), 뒤쪽"> |

**lower 평가** : 정면, 치아만 바꿈

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **정면, 치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_real_front_D10.png" width="150" alt="정면, 치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_E0_labial.png" width="150" alt="정면, 치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_E0_lingual.png" width="150" alt="정면, 치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_ON_labial.png" width="150" alt="정면, 치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_ON_lingual.png" width="150" alt="정면, 치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_mean_ab_labial.png" width="150" alt="정면, 치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_mean_ab_lingual.png" width="150" alt="정면, 치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_projected_labial.png" width="150" alt="정면, 치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_projected_lingual.png" width="150" alt="정면, 치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_rs_projected_labial.png" width="150" alt="정면, 치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_rs_projected_lingual.png" width="150" alt="정면, 치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_rs_mix_labial.png" width="150" alt="정면, 치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_rs_mix_lingual.png" width="150" alt="정면, 치아만 바꿈, CSA (Mixed), 뒤쪽"> |

</details>

<details>
<summary><b>E. 치아 메쉬 1개 학습 확인</b></summary>

- 치아 메쉬 1개(lower)의 Simple 합성 재질 4종으로 학습하고, 같은 치아 메쉬의 다른 재질 4종으로 평가하였다.
- 손실은 0.48에서 0.05 안팎으로 줄었고, 학습 재질의 목표 부위 색상 오차는 ③ 16.9에서 3.7로 줄어 학습이 정상적으로 이루어짐을 확인하였다.

| 학습하지 않은 재질 | TRELLIS.2 | ③ | CSA (Simple) |
| :-- | :-: | :-: | :-: |
| 목표 부위 색상 오차 (비가시) | 15.6 (15.8) | 14.9 (15.2) | 5.4 (5.5) |
| 보호 부위 변화 (비가시) | 4.18 (4.35) | 4.30 (4.48) | 0.45 (0.47) |

</details>

<details>
<summary><b>F. 범주 간 실험 : 소파 학습 모델 (교수님 변경 전 기본 설정)</b></summary>

- 소파 1개의 Simple 합성 재질 4종으로 학습한 CSA를 치아, 12/22 Part Appearance의 소파·셔츠 reference에 적용하였다.
- 소파 reference는 학습 소파와 같은 형상이어서 진단용이고, 셔츠는 학습하지 않은 물체이다.
- 재질 구분은 출력의 결이 다른 reference보다 자기 reference에 더 가까운 정도이며, 0이면 두 재질의 결을 구분하지 못한 것이다.

| | ③ | CSA (Simple, 소파 학습) |
| :-- | :-: | :-: |
| lower Simple 합성 : 목표 부위 색상 오차 / 보호 부위 변화 | 14.9 / 4.30 | 6.1 / 1.12 |
| lower : 잇몸 반대 방향 이동 (치아만 바꿈) | −0.47 | −0.07 |
| R01 : 보호 부위 변화 / 잇몸 밝기 (reference 60) | 2.80 / 47 | 1.01 / 64 |
| 소파 좌판 밝기 L\* (reference 26) | 15 | 53 |
| 셔츠 앞판 밝기 L\* (reference 60) | 57 | 73 |
| 소파 좌판 재질 구분 (가죽 / 패브릭) | 0.76 | 0.03 |
| 셔츠 앞판 재질 구분 (가로 / 세로 줄무늬) | 1.12 | 0.63 |

- 치아에서는 치아 학습보다 약하지만 같은 방향으로 개선되었다.
- 소파·셔츠에서는 색이 바래고 가죽·패브릭의 결과 셔츠 줄무늬가 사라졌다.

**소파 : 좌판만 바꾼 reference**

| reference | 비교군 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **좌판만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M10.png" width="150" alt="좌판만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_E0_front.png" width="150" alt="소파 좌판만 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_E0_back.png" width="150" alt="소파 좌판만 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_ON_front.png" width="150" alt="소파 좌판만 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_ON_back.png" width="150" alt="소파 좌판만 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_mean_ab_front.png" width="150" alt="소파 좌판만 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_mean_ab_back.png" width="150" alt="소파 좌판만 바꿈, 평균색 보정, back"> |
|  | CSA (Simple, 소파 학습) | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_projected_front.png" width="150" alt="소파 좌판만 바꿈, CSA (Simple, 소파 학습), front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_projected_back.png" width="150" alt="소파 좌판만 바꿈, CSA (Simple, 소파 학습), back"> |

**셔츠 : 앞판 줄무늬 방향만 바꾼 reference**

| 비교군 | 가로 줄무늬 reference | 세로 줄무늬 reference |
| :-- | :-: | :-: |
| reference | <img src="../../docs/assets/meetings/20261227/csa/ref_shirt_H.png" width="150" alt="가로 줄무늬 reference"> | <img src="../../docs/assets/meetings/20261227/csa/ref_shirt_V.png" width="150" alt="세로 줄무늬 reference"> |
| TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_E0_front.png" width="150" alt="셔츠 H, TRELLIS.2"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_E0_front.png" width="150" alt="셔츠 V, TRELLIS.2"> |
| ③ | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_ON_front.png" width="150" alt="셔츠 H, ③"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_ON_front.png" width="150" alt="셔츠 V, ③"> |
| 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_mean_ab_front.png" width="150" alt="셔츠 H, 평균색 보정"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_mean_ab_front.png" width="150" alt="셔츠 V, 평균색 보정"> |
| CSA (Simple, 소파 학습) | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_projected_front.png" width="150" alt="셔츠 H, CSA (Simple, 소파 학습)"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_projected_front.png" width="150" alt="셔츠 V, CSA (Simple, 소파 학습)"> |

**소파 : 원래 재질, 등받이만 바꿈, 둘 다 바꿈**

| reference | 비교군 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **원래 재질**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M00.png" width="150" alt="원래 재질 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_E0_front.png" width="150" alt="소파 원래 재질, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_E0_back.png" width="150" alt="소파 원래 재질, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_ON_front.png" width="150" alt="소파 원래 재질, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_ON_back.png" width="150" alt="소파 원래 재질, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_mean_ab_front.png" width="150" alt="소파 원래 재질, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_mean_ab_back.png" width="150" alt="소파 원래 재질, 평균색 보정, back"> |
|  | CSA (Simple, 소파 학습) | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_projected_front.png" width="150" alt="소파 원래 재질, CSA (Simple, 소파 학습), front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_projected_back.png" width="150" alt="소파 원래 재질, CSA (Simple, 소파 학습), back"> |

| reference | 비교군 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **등받이만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M01.png" width="150" alt="등받이만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_E0_front.png" width="150" alt="소파 등받이만 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_E0_back.png" width="150" alt="소파 등받이만 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_ON_front.png" width="150" alt="소파 등받이만 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_ON_back.png" width="150" alt="소파 등받이만 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_mean_ab_front.png" width="150" alt="소파 등받이만 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_mean_ab_back.png" width="150" alt="소파 등받이만 바꿈, 평균색 보정, back"> |
|  | CSA (Simple, 소파 학습) | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_projected_front.png" width="150" alt="소파 등받이만 바꿈, CSA (Simple, 소파 학습), front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_projected_back.png" width="150" alt="소파 등받이만 바꿈, CSA (Simple, 소파 학습), back"> |

| reference | 비교군 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **둘 다 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M11.png" width="150" alt="둘 다 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_E0_front.png" width="150" alt="소파 둘 다 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_E0_back.png" width="150" alt="소파 둘 다 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_ON_front.png" width="150" alt="소파 둘 다 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_ON_back.png" width="150" alt="소파 둘 다 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_mean_ab_front.png" width="150" alt="소파 둘 다 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_mean_ab_back.png" width="150" alt="소파 둘 다 바꿈, 평균색 보정, back"> |
|  | CSA (Simple, 소파 학습) | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_projected_front.png" width="150" alt="소파 둘 다 바꿈, CSA (Simple, 소파 학습), front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_projected_back.png" width="150" alt="소파 둘 다 바꿈, CSA (Simple, 소파 학습), back"> |

</details>

<details>
<summary><b>G. 지침서 판단 기준</b></summary>

| 지침서 기준 | 판정 | 근거 |
| :-- | :-- | :-: |
| 목표 재질 전달과 보호 부위 보존의 동시 개선 | 색은 충족하였다(평가 치아 메쉬 3/3, 비가시 영역 포함). 무늬는 충족하지 못하였다 | 4.1\~4.3 |
| 보호·목표 부위가 함께 둔해지면 실패 | 색은 해당하지 않는다(R01 잇몸 색상 변화 추종도 ③ 0.48 → CSA 0.94\~1.00). 무늬는 해당한다 | 4.3 |
| Coefficient Supervision Loss 제거 시 이점이 없으면 계수 학습의 기여 주장 보류 | 주장을 보류한다 | 4.4 |
| 두 번의 생성에 따른 비용 정당화 | 정당화하기 어렵다 | 4.4 |
| 평균색 보정과 동등하면 재질 전이 주장 보류 | 색은 평균색 보정보다 우수하다. 무늬 소실 때문에 재질 전이 주장은 보류한다 | 4.2, 4.3 |

</details>

<details>
<summary><b>H. 실행 기록</b></summary>

| 항목 | 기록 |
| :-- | :-- |
| 가중치 / 장치 | TRELLIS.2-4B / RTX 4070 SUPER, 최대 메모리 4.2GB |
| 키트 코드 변경 | 원본을 유지하였다. 치아 메쉬 1개 학습 확인과 7:3 분할은 키트 명령 인자로 지정하였다. Realistic 합성 데이터는 학습 데이터 생성 코드의 재질·렌더 함수만, 손실 8조합은 손실 함수만 바꾸었다 |
| 7:3 분할 | 치아 메쉬 10개(lower 제외), 무작위 seed 0. 학습 재질 편집 index 0\~3, 평가 4\~7 |
| Simple 합성 reference | 위 45° orthographic 렌더, 512px, 빛 두 개(GGX 근사), 그림자·간접광 없음, metallic 0 |
| 정답 | 재질 정의를 표면점 20만 개 위치에서 계산한 base color(sRGB)와 roughness, 비가시 영역 포함 |
| 학습 | 모든 실행을 같은 초기화에서 새로 학습. 손실 8조합만 CPU로 학습 |
| 생성 수 / 실패 | 치아 메쉬 1개 학습 확인 32회, Simple 합성 7:3 320회, Realistic 합성 320회(학습 224 + 평가 96), 소파 학습 64회 / 실패 0. R01 평가는 기존 생성 결과(치아 메쉬 11개 × 두 장 × 두 방법 × seed 0·1·42) 재사용. 새 Gemini 생성 0회 |
| 실행 시간 | 치아 메쉬 1개 학습 확인 11.5분. Simple 합성 7:3 전체 92분(생성 약 76분, 학습 실행당 약 1.2분, 평가 실행당 약 1.7분). Realistic 합성 126분(생성 81분, 학습·평가 34분, R01 평가 12분). Target·Coefficient Supervision Loss 제거 Realistic 학습 2개 17분. 손실 8조합 40분. 소파 학습 22.6분 |
| 렌더 | 모든 비교군을 같은 방식으로 그렸다. 표면점 값을 512³ 복셀로 옮기고(같은 부위 점 4개 거리 가중 평균), 12/22 노트와 같은 조명·카메라로 PBR 렌더하였다. 그래서 TRELLIS.2·③ 그림도 GLB 렌더보다 조금 부드럽다 |
| 12/29 추가 계산 | 새 생성·학습 없이 lower 평가, 무늬 세기, 가시 영역 값을 비교군 6개로 다시 계산하고 그림을 추가 렌더하였다. Realistic 합성 데이터의 정답 − reference 밝기 차를 전체 112개로 다시 계산하였다(+0.4 / −0.6). 이전 판의 +1.2 / −0.4는 생성 도중 일부 데이터로 잰 값이다 |
| 미수행 | 소파·셔츠 같은 범주 학습·평가, 여러 학습 seed, 사람 판정, 외부 방법 비교, 구조 요소 ablation |
| 환자 식별 정보 | 그림과 표에는 스캔 형상 렌더와 합성·realistic reference만 있다 |

</details>
