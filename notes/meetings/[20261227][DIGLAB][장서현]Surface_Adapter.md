# Counterfactual Surface Adapter : 생성 결과 위 부위 간 간섭 억제 표면 보정

- Counterfactual Surface Adapter(CSA) 구현, 치아 모델 7개로 학습, 미학습 치아 모델 3개로 평가. Simple 합성 데이터 학습에서 발생한 밝기 과다 문제의 개선을 위한 Realistic 합성 학습 데이터 구성
- Realistic 합성 평가에서 CSA (Realistic)의 ③ 대비 목표 부위 색상 오차 32.3% 감소, 보호 부위 변화량 79.0% 감소. 비가시 영역에서도 같은 수준의 개선
- 다만 TRELLIS.2와 ③의 차이 정보 및 계수 지도의 독립적인 기여는 미입증, 세부 재질과 무늬의 전달 성능은 한계

## 주요 발견

1. **현재 가장 균형 잡힌 비교군 : CSA (Mixed)** (6절)
   - Simple 합성 평가 목표 부위 색상 오차 최저(5.12), Realistic 합성 평가에서 CSA (Realistic)와 동등(8.45 vs 8.24)
   - R01 평가 잇몸색 침범 면적 0%, 부위 평균 밝기 차 reference 대비 3.1 이내
2. **밝기 과다의 원인 : Target Loss와 Simple 합성 데이터의 밝기 관계** (4절)
   - Simple 합성 데이터의 정답 기본색이 reference 이미지보다 L\* 8\~10 밝은 구조, Target Loss가 이 관계를 그대로 학습한 결과
   - 정답과 reference의 밝기를 맞춘 Realistic 합성 데이터로 해소
3. **구성 요소 기여 미입증과 무늬 소실의 공통 배경 : 잔차 중심의 출력** (7절)
   - 출력 색의 주된 출처가 ③ 대역 계수가 아닌 잔차, 계수 지도의 지도 대상 우회
   - CSA (Realistic)의 출력 무늬 세기가 정답 무늬 유무와 무관하게 ③의 약 30\~50%, 무늬 전달이 아닌 ③ 결의 부분 유지

**용어**

| 용어 | 뜻 |
| :-- | :-- |
| TRELLIS.2 | 기본 생성 모델 |
| ③ | 3D의 각 부위가 reference의 같은 이름 부위만 보도록 cross-attention을 제한한 생성(배경과 이미지 전체 정보는 공통) |
| CSA | 이번에 학습한 표면 보정 모델. TRELLIS.2와 ③의 생성 결과 위에서 표면점마다 기본색과 거칠기를 보정 |
| CSA (Simple) / (Realistic) / (Mixed) | Simple 합성 데이터 / Realistic 합성 데이터 / 두 데이터 모두로 학습한 CSA |
| Simple 합성 / Realistic 합성 | 정답을 아는 학습·평가 데이터. 수식 재질과 단순 조명 / 생성 텍스처 기반 재질과 HDRI 조명(3.1, 5절) |
| R01 / lower | 정답 없는 realistic reference 평가. 평가 치아 모델 3개의 Gemini 이미지 / 12/22 노트의 치아 모델(3.1) |
| Target Loss | 편집 전후 출력 변화를 정답 변화에 맞추는 Loss(2.4) |
| 계수 지도 | 정답으로 미리 푼 대역 계수를 따르게 하는 Loss(2.4) |
| 목표 부위 / 보호 부위 | reference에서 외관을 바꾼 부위 / 바꾸지 않은 부위 |
| 가시 영역 / 비가시 영역 | reference 카메라에서 직접 보이는 표면 / 보이지 않는 표면 |

## 1. 연구 배경 및 목적

**12/22까지의 발견**

- ③의 효과 : 잇몸색 침범 면적이 TRELLIS.2의 약 절반(15.7 → 8.8%, 36쌍 중 35쌍)
- 비가시 영역 : reference에 보이지 않는 치아에도 바꾼 색이 가시 영역 치아와 비슷한 수준으로 반영
- 남은 문제 : 치아 색만 바꿨을 때 잇몸 색의 반대 방향 이동. 가시·비가시 영역 모두에서 발생하며 ③과 reference 일부 가림으로도 미해결

**제안 방법의 필요성**

- 생성 모델 내부의 attention 제한만으로는 부위 간 간섭 제거 불가
- 생성 모델은 고정하고, 생성 결과 위에서 부위 간 간섭을 되돌리는 학습 기반 보정 필요

**목적**

- 목표 부위 외관 정확도 향상과 보호 부위 변화량 감소의 동시 달성
- 가시·비가시 영역을 나눈 검증

## 2. 제안 방법론

- 구조 : TRELLIS.2 고정, reference 한 장으로 TRELLIS.2와 ③을 같은 초기 잡음으로 한 번씩 생성, 표면점 20만 개의 기본색·거칠기 위에 CSA 보정
- 학습 파라미터 25,948개. 금속성은 ③ 그대로

### 2.1 표면 외관 성분 분해

- 보정 채널 : L\*, a\*, b\*(100으로 나눈 값), 거칠기
- 같은 부위 안의 가까운 표면점으로 세 대역 분해

| 대역 | 정의 |
| :-- | :-- |
| 넓은 색 (low) | 가까운 점 48개 평균 |
| 중간 결 (mid) | 가까운 점 8개 평균 − 48개 평균 |
| 세부 결 (high) | 원래 값 − 가까운 점 8개 평균 |

- ③ 결과와 "TRELLIS.2 − ③" 차이에 같은 분해 적용

### 2.2 부위별 특징 추출

- **표면점 특징 (33차원)** : ③의 세 대역 × 네 채널(12), ③의 부위 평균(4), "TRELLIS.2 − ③"의 같은 구성(16), 다른 부위와의 인접 여부(1)
- **reference 부위 조각** : reference의 부위 영역마다 면적 기준 조각 32개, 조각마다 통계 14개(Lab 평균 3, Lab 표준편차 3, 결 세기 4, 위치 2, 면적 비율 1, 상수 1)
- **부위 제한 attention** : 표면점마다 자기 부위의 조각 32개만 참조(치아 점은 치아 조각, 잇몸 점은 잇몸 조각)

### 2.3 Adapter 구조

| 구성 | 입력 → 출력 |
| :-- | :-- |
| query MLP | 표면점 특징 33 → 64 → 64 |
| key·value MLP | 조각 통계 14 → 64 → 128 (key 64, value 64) |
| attention | 단일 head, 자기 부위 조각 32개 |
| 출력 MLP | query 64 + attention 결과 64 + 기준값 4 → 64 → 28 |

- 기준값 : reference 부위 평균 Lab − ③ 부위 평균 Lab(3), 부위 존재 표시(1)
- 출력 28개 = 네 채널 × (세 대역 × 계수 두 개 + 잔차 한 개)
- 출력식 : 출력 = Σ<sub>대역</sub> [(1 + α)·③<sub>대역</sub> + β·(TRELLIS.2 − ③)<sub>대역</sub>] + 잔차. α, β는 tanh로 −1\~1 제한
- 출력 MLP 마지막 층의 0 초기화, 학습 시작 시점 출력 = ③

### 2.4 Loss

- 학습 단위 : 치아 모델 하나의 reference 네 장(원래, 치아만 바꿈, 잇몸만 바꿈, 둘 다 바꿈)과 표면 정답
- 거리 : Lab/100 절대 오차 평균 + 0.25 × 거칠기 절대 오차

| Loss | 가중치 | 내용 |
| :-- | :-: | :-- |
| Reconstruction Loss | 1 | 네 장 모두 출력과 정답의 거리 |
| Target Loss | 1 | 목표 부위에서 편집 전후 출력 변화와 정답 변화의 일치 |
| Protect Loss | 2 | 보호 부위에서 편집 전후 출력 변화 0 |
| Joint Loss | 0.25 | 둘 다 바꾼 결과와 한쪽씩 바꾼 효과의 합의 일치 |
| Detail Loss | 0.5 | 같은 부위 두 점 사이 색 차이와 정답 차이의 일치 |
| 계수 지도 (Teacher Loss) | 0.1 | 네 장의 정답 변화로 미리 푼 점별 이상 계수(α, β)와 예측 계수의 차이 |

- 편집 쌍 Loss : Target·Protect·Joint Loss의 묶음
- 최적화 : 1,200회 갱신, 한 번에 표면점 512개(치아·잇몸 절반씩, 가시·비가시 영역 고르게) × 네 장, AdamW, 학습률 0.001, 학습 seed 47

### 2.5 추론

- 입력 : reference 한 장. 정답과 편집 쌍 불필요
- 비용 : 생성 두 번(TRELLIS.2 약 9초 + ③ 약 10초) + 보정 1\~2초

## 3. 실험 설정

### 3.1 데이터 구성

| 데이터 | 용도 | reference | 정답 |
| :-- | :-- | :-- | :-: |
| Simple 합성 | 학습·평가 | 수식으로 만든 색·거칠기·줄무늬 재질, 위 45° 직교 카메라, 빛 두 개, 그림자 없음 | 있음 |
| Realistic 합성 | 학습·평가 | 생성 텍스처 기반 편집 재질, HDRI 조명·틈새 그늘·톤매핑(5절) | 있음 |
| R01 | 평가 | 평가 치아 모델 3개의 Gemini realistic 이미지(원래)와 잇몸 색조만 옮긴 이미지(a\* +16, b\* −12, 밝기 유지). 목표 부위 잇몸, 보호 부위 치아 | 없음 |
| lower | 평가 | 12/22 노트의 학습 미사용 치아 모델 lower의 realistic reference(정면·사선·위쪽 × 원래·치아만·잇몸만·둘 다 바꿈) | 없음 |

- 두 합성 데이터의 재질 묶음 4종 : 색, 거칠기, 줄무늬 방향, 셋 다. 묶음마다 reference 네 장

### 3.2 7:3 분할

- 치아 모델 10개(lower 제외)의 무작위 분할(seed 0) : 학습 7개, 평가 3개
- 재질 묶음 : 학습 index 0\~3, 평가 index 4\~7
- 환자 ID 11개 모두 상이, 학습·평가 간 환자 중복 0건
- 한계 : Simple 합성 재질의 색 구간을 학습·평가가 공유. Simple 합성 평가는 새 형상에 대한 검증이며 새 재질 색에 대한 검증은 아님

### 3.3 비교군

| 비교군 | 내용 |
| :-- | :-- |
| TRELLIS.2 | 기본 생성 |
| ③ | 부위 제한 cross-attention 생성 |
| 평균색 보정 | ③ 결과의 부위 평균 a\*b\*를 reference 부위 평균에 맞춘 결과, 세부 유지. 추종도는 정의상 1 |
| CSA (Simple) | Simple 합성 데이터 학습(치아 모델 7개 × 묶음 4개) |
| CSA (Realistic) | Realistic 합성 데이터 학습(치아 모델 7개 × 묶음 4개) |
| CSA (Mixed) | 두 데이터 동시 학습(치아 모델 7개 × 묶음 8개) |

- 모든 표와 그림의 비교군 명칭·순서 동일

### 3.4 평가지표

| 지표 | 정의 | 좋은 방향 | 평가 |
| :-- | :-- | :-: | :-- |
| 목표 부위 색상 오차 | 목표 부위 표면점의 출력–정답 ΔE00 평균 | 낮음 | 합성 |
| 거칠기 오차 | 목표 부위 출력–정답 거칠기 절대 오차(0\~1) | 낮음 | 합성 |
| 무늬 세기 | 같은 부위 가까운 이웃 점과의 L\* 차이 평균 | 정답과 근접 | 합성 |
| 밝기 L\* / 채도 C\* | 출력 부위 평균, reference 이미지 부위 평균과 비교 | reference와 근접 | R01, lower |
| 추종도 | reference에서 바꾼 색 방향으로 출력 같은 부위가 이동한 비율 | 1 | R01, lower |
| 보호 부위 변화량 | 다른 부위만 바꾼 두 reference 사이 보호 부위 표면점의 ΔE00 평균 | 0 | 전체 |
| 반대 방향 이동 | 바꾸지 않은 부위가 바꾼 색의 반대 방향으로 이동한 비율 | 0 | R01, lower |
| 잇몸색 침범 면적 | 출력 치아 중 치아색보다 잇몸색에 가까운 표면 비율(a\*b\* 색조 기준) | 낮음 | R01, lower |

- 수치 : 평가 치아 모델 3개 각각의 평균 후 3개 평균
- 생성 : seed 42 한 회. R01 평가만 기존 생성 결과(seed 0·1·42) 재사용, 세 회 평균

## 4. 초기 학습 및 문제점

- 학습 동작 확인 : 치아 모델 1개(lower)의 재질 4묶음으로 학습, 같은 치아 모델의 미학습 재질 4묶음으로 평가. 손실 0.48 → 0.05, 목표 부위 색상 오차 ③ 14.9 → 5.4, 보호 부위 변화량 4.30 → 0.45로 정상 동작 확인(Appendix A)
- CSA (Simple)의 Simple 합성 평가 결과 : ③ 대비 목표 부위 색상 오차 57.7% 감소, 보호 부위 변화량 93.1% 감소. 평가 치아 모델 3개 모두 같은 방향, 비가시 영역 포함(6절)

### 4.1 문제 1 : 밝기 과다

- realistic reference에서 치아·잇몸 모두 reference보다 크게 밝은 결과
  - R01 평가 : 치아 L\* 82, 잇몸 74(reference 70, 60)
  - lower 평가 : 치아 L\* 90, 잇몸 77(reference 78, 63)
- **원인 1, Target Loss** : Loss 8조합 비교에서 Target Loss 포함 4개 실행 모두 R01 밝기 과다(치아 79\~81, 잇몸 71\~72), 미포함 4개 실행은 reference 수준(치아 69\~71, 잇몸 61\~63). Protect·Joint Loss의 밝기 영향은 미미(Appendix C.1)
- **원인 2, Simple 합성 데이터의 밝기 관계** : 정답 기본색이 reference 이미지보다 치아 L\* +9.6, 잇몸 +8.1 밝은 구조

| 학습 데이터 (부위 평균 L\*) | reference 이미지 | ③ 출력 | 정답 기본색 | 정답 − reference |
| :-- | :-: | :-: | :-: | :-: |
| Simple 합성 : 치아 / 잇몸 | 66.2 / 50.1 | 67.2 / 42.1 | 75.7 / 58.2 | +9.6 / +8.1 |
| Realistic 합성 : 치아 / 잇몸 | 64.3 / 46.8 | 61.2 / 43.6 | 64.8 / 46.2 | +0.4 / −0.6 |

- 해석 : Target Loss는 출력 변화가 reference 변화를 따르도록 하는 항, 학습 데이터의 reference–정답 관계를 그대로 학습
  - Simple 합성 데이터의 회귀 관계(정답 − ③ = 0.95 × (reference − ③) + 9.5, 잇몸 1.09·7.4)를 R01에 적용한 예측 : 치아 약 80, 잇몸 약 69. Target Loss 포함 실행의 실제 밝기와 일치
  - 같은 계산의 Realistic 합성 데이터 예측 : 치아 약 70, 잇몸 약 56. CSA (Realistic)의 실제 밝기(68, 58)와 근접

### 4.2 문제 2 : 무늬 소실

- Simple 합성 평가 줄무늬 묶음의 무늬 세기 : 정답 치아 1.17 / 잇몸 1.34, CSA (Simple) 0.28 / 0.17로 정답의 1/4 이하
- 원인 : 출력 분해 결과 ③ 세부 결 계수 −0.72, ③ 세부 결의 72% 제거(Appendix C.3). Simple 합성 정답은 줄무늬 묶음 외에 거의 단색, ③의 결이 학습 데이터에서 항상 틀린 결로 취급된 결과

## 5. Realistic 학습 데이터 개선

- 변경 이유 : 4절의 두 원인 제거. 정답과 reference의 밝기 관계 정합, 정답에 생성 텍스처 수준의 세부 결 포함
- 유지 항목 : 모델 구조, Loss, 7:3 분할, 재질 묶음 구성

**구성 방법**

- **재질** : 해당 치아 모델의 생성 텍스처(R01 원래 이미지로 이미 생성한 TRELLIS.2·③ 결과 6개 중 하나) 위에 부위별 밝기·색조·채도·세부 대비·거칠기·줄무늬 편집
  - 색 묶음 : 목표 부위 a\*b\* 이동 10\~24, 밝기 ±12. 원래 재질도 밝기 −4\~+14, 채도 ×0.5\~1.05의 넓은 범위, Gemini 이미지 수준의 연한 색 포함
  - 거칠기·줄무늬·셋 다 묶음 : Simple 합성과 같은 방식
- **렌더** : Simple 합성과 같은 카메라(위 45°, 512px), 12/22 노트와 같은 forest HDRI 조명 + 틈새 그늘(화면 공간 차폐) + ACES 톤매핑. 묶음마다 해 방향 ±60° 회전
- **노출** : 원래 재질 렌더의 물체 평균 밝기와 정답 평균 밝기를 맞춘 상수 하나(0.70), 전 묶음 공통
- **정답** : 편집한 표면 기본색과 거칠기, 비가시 영역 포함
- **규모** : 생성 320회(학습 224 + 평가 96), 새 Gemini 생성 0회
- **결과** : 정답 − reference 밝기 차 치아 +0.4, 잇몸 −0.6(4.1 표)

| | 원래 | 치아만 바꿈 | 잇몸만 바꿈 | 둘 다 바꿈 |
| :-- | :-: | :-: | :-: | :-: |
| Simple 합성 reference (색 묶음) | <img src="../../docs/assets/meetings/20261227/csa/oldtrain_0_D00_ref.png" width="150" alt="Simple 합성, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/oldtrain_0_D10_ref.png" width="150" alt="Simple 합성, 치아만 바꿈"> |  |  |
| Realistic 합성 reference (색 묶음) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D00_ref.png" width="150" alt="Realistic 합성 색 묶음, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D10_ref.png" width="150" alt="Realistic 합성 색 묶음, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D01_ref.png" width="150" alt="Realistic 합성 색 묶음, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D11_ref.png" width="150" alt="Realistic 합성 색 묶음, 둘 다 바꿈"> |
| 정답 기본색 (색 묶음) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D00_gt.png" width="150" alt="정답 색 묶음, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D10_gt.png" width="150" alt="정답 색 묶음, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D01_gt.png" width="150" alt="정답 색 묶음, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_0_D11_gt.png" width="150" alt="정답 색 묶음, 둘 다 바꿈"> |
| Realistic 합성 reference (셋 다 묶음) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D00_ref.png" width="150" alt="Realistic 합성 셋 다 묶음, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D10_ref.png" width="150" alt="Realistic 합성 셋 다 묶음, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D01_ref.png" width="150" alt="Realistic 합성 셋 다 묶음, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D11_ref.png" width="150" alt="Realistic 합성 셋 다 묶음, 둘 다 바꿈"> |
| 정답 기본색 (셋 다 묶음) | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D00_gt.png" width="150" alt="정답 셋 다 묶음, 원래"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D10_gt.png" width="150" alt="정답 셋 다 묶음, 치아만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D01_gt.png" width="150" alt="정답 셋 다 묶음, 잇몸만 바꿈"> | <img src="../../docs/assets/meetings/20261227/csa/rstrain_3_D11_gt.png" width="150" alt="정답 셋 다 묶음, 둘 다 바꿈"> |
| 같은 치아 모델의 R01 reference (평가 전용) | <img src="../../docs/assets/meetings/20261227/csa/ref_r01_211UTGV1_A.png" width="150" alt="R01 reference"> | | | |

## 6. 최종 실험 결과

| 검증 질문 | 결론 | 절 |
| :-- | :-- | :-: |
| 목표 부위의 외관을 정확히 전달하는가 | 평균 색·밝기 : CSA (Realistic)·(Mixed)의 개선. 무늬 : CSA 3종 모두 미달 | 6.1 |
| 다른 부위의 간섭을 억제하는가 | CSA 3종 모두 ③ 대비 보호 부위 변화량 68\~93% 감소 | 6.2 |
| 비가시 영역에서도 효과적인가 | CSA의 비가시 영역 색상 오차·보호 부위 변화량이 전체와 동등 이하. ③의 비가시 영역 침범 증가 해소 | 6.3 |
| 제안 방법의 각 구성 요소가 유효한가 | 편집 쌍 Loss 유효. 계수 지도·두 생성 결과 미입증 | 7 |

### 6.1 목표 부위 외관 전달

| 평가 치아 모델 3개 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Simple 합성 : 목표 부위 색상 오차 | 12.16 | 12.61 | 10.84 | 5.33 | 7.84 | **5.12** |
| Realistic 합성 : 목표 부위 색상 오차 | 13.10 | 12.18 | 10.44 | 11.75 | **8.24** | 8.45 |
| Simple 합성 : 거칠기 오차 | 0.164 | 0.166 | 0.166 | **0.079** | 0.085 | 0.090 |
| Realistic 합성 : 거칠기 오차 | 0.325 | 0.325 | 0.325 | **0.190** | 0.228 | 0.213 |
| Simple 합성 색 묶음 : 치아 무늬 세기 (정답 0.14) | 1.22 | 1.48 | 1.48 | **0.19** | 0.74 | 0.34 |
| Simple 합성 줄무늬 묶음 : 치아 / 잇몸 무늬 세기 (정답 1.17 / 1.34) | 2.36 / 0.97 | 2.29 / 0.92 | 2.29 / 0.92 | 0.28 / 0.17 | 1.13 / 0.53 | 0.71 / 0.41 |
| Realistic 합성 줄무늬 묶음 : 치아 / 잇몸 무늬 세기 (정답 3.04 / 1.68) | 4.11 / 1.75 | 4.40 / 1.77 | 4.40 / 1.77 | 0.43 / 0.23 | 1.21 / 0.66 | 1.22 / 0.68 |
| R01 : 잇몸 추종도 | 0.49 | 0.48 | 1.00 | 1.00 | 0.94 | 1.00 |
| R01 : 치아 / 잇몸 밝기 L\* (reference 70 / 60) | 63 / 49 | 65 / 47 | 65 / 47 | 82 / 74 | **68 / 58** | **69 / 63** |
| R01 : 치아 / 잇몸 채도 C\* (reference 16 / 27) | 27 / 39 | 27 / 39 | 16 / 27 | 24 / 34 | 29 / 36 | 28 / 36 |
| lower : 치아 / 잇몸 추종도 | 0.55 / 0.85 | 0.63 / 0.90 | 1.00 / 1.00 | 0.70 / 0.84 | 0.75 / 0.95 | 0.87 / 0.89 |
| lower : 치아 / 잇몸 밝기 L\* (reference 78 / 63) | 52 / 39 | 54 / 37 | 54 / 37 | 90 / 77 | 73 / 56 | **78 / 64** |
| lower : 치아 / 잇몸 채도 C\* (reference 15 / 25) | 36 / 42 | 32 / 40 | 15 / 25 | 19 / 31 | 27 / 33 | 24 / 34 |

- **색상 오차** : Simple 합성 평가 최저는 CSA (Mixed)(③ 대비 59.4% 감소), Realistic 합성 평가 최저는 CSA (Realistic)(32.3% 감소). CSA (Simple)의 Realistic 합성 평가 개선은 3.5%에 그침
- **평균색 보정** : ③ 대비 색상 오차 감소 14%(두 합성 평가 공통). CSA의 개선은 평균색 정합만으로 설명 불가
- **밝기** : CSA (Realistic)·(Mixed)의 R01 밝기 차 reference 대비 3.1 이내(CSA (Simple) 12\~14). lower에서는 CSA (Mixed)만 reference 수준, CSA (Realistic)은 치아 −4.5, 잇몸 −7.0
- **채도** : CSA (Realistic)·(Mixed)의 채도 과다(R01 치아 28\~29 vs 16), ③의 진한 색 잔존
- **거칠기** : CSA 3종 모두 ③ 대비 감소(Simple 합성 46\~52%, Realistic 합성 30\~42%). Realistic 합성 평가에서도 CSA (Simple)이 최저
- **무늬** : 정답 무늬 유무와 무관하게 출력 무늬 세기가 ③의 일정 비율
  - CSA (Realistic)의 Simple 합성 평가 치아 무늬 세기 : 색 묶음(정답 0.14) 0.74, 줄무늬 묶음(정답 1.17) 1.13, 두 묶음 모두 ③의 약 50%
  - Realistic 합성 줄무늬 묶음 : CSA (Realistic)·(Mixed) 정답의 약 40%, CSA (Simple) 14%
  - 무늬 세기의 수치 근접(1.13 vs 1.17)은 줄무늬 전달이 아닌 ③ 결의 부분 유지

**성공 사례** : Realistic 합성 평가, 평가 치아 3, 치아만 바꿈(색 묶음). 목표 부위 색상 오차 ③ 12.21 → CSA (Realistic) 8.08 (이 치아 모델의 네 묶음 평균)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

- 정답의 노란 치아와 자홍색 잇몸. CSA (Realistic)·(Mixed)의 치아·잇몸 색이 정답과 근접, CSA (Simple)의 잇몸은 연분홍으로 퇴색, 평균색 보정의 잇몸은 보랏빛

**실패 사례** : Realistic 합성 평가, 평가 치아 1, 잇몸만 바꿈(줄무늬 묶음)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈 (줄무늬 묶음)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778p_D01.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_E0_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_ON_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_GT_labial.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈 (줄무늬 묶음), 정답, 뒤쪽"> |

- 정답 잇몸의 뚜렷한 사선 줄무늬. TRELLIS.2·③·평균색 보정의 잇몸에는 reference 방향의 줄무늬가 일부 남지만, CSA 3종 모두 줄무늬가 거의 사라진 평탄한 잇몸

### 6.2 부위 간 간섭 억제

| 평가 치아 모델 3개 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Simple 합성 : 보호 부위 변화량 | 4.00 | 3.93 | 3.33 | **0.27** | 1.24 | 0.62 |
| Realistic 합성 : 보호 부위 변화량 | 3.53 | 3.33 | 2.74 | **0.39** | 0.70 | 0.61 |
| R01 : 보호 부위(치아) 변화량 | 2.91 | 2.80 | 2.31 | **0.22** | 0.54 | 0.36 |
| R01 : 치아 반대 방향 이동 | −0.08 | −0.08 | 0.00 | 0.01 | 0.00 | 0.01 |
| R01 : 잇몸색 침범 면적 | 10.2% | 8.1% | 14.7% | **0%** | 2.0% | **0%** |
| lower : 잇몸 반대 방향 이동 (치아만 바꿈) | −0.41 | −0.47 | 0.00 | 0.00 | −0.11 | −0.03 |
| lower : 치아 반대 방향 이동 (잇몸만 바꿈) | −0.13 | −0.24 | 0.00 | 0.01 | −0.04 | 0.00 |
| lower : 잇몸색 침범 면적 | 22.3% | 10.4% | 17.8% | **0%** | 0.5% | **0%** |

- **보호 부위 변화량** : CSA 3종 모두 ③ 대비 68\~93% 감소(세 평가 공통). 평가 치아 모델 3개 모두 같은 방향
- **CSA 간 차이** : 세 평가 모두 CSA (Simple) 최저. 다만 CSA (Simple)은 치아·잇몸 전체가 밝아진 상태로, 잇몸색 침범 면적 0%에 전체 밝기 상승의 영향 혼재
- **CSA (Realistic)의 보호 약화** : 세 평가 모두 CSA (Simple)보다 큰 보호 부위 변화량(평가 치아 모델 3개 모두), R01 잇몸색 침범 면적 2.0%. CSA (Mixed)에서 일부 회복
- **잇몸 반대 방향 이동** : 12/22의 남은 문제, lower에서 ③ −0.47 → CSA (Mixed) −0.03
- **평균색 보정** : 잇몸색 침범 면적이 ③보다 증가(R01 8.1 → 14.7%, lower 10.4 → 17.8%)

### 6.3 비가시 영역

| 평가 치아 모델 3개, 비가시 영역 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Simple 합성 : 목표 부위 색상 오차 | 12.10 | 12.67 | 10.86 | 5.47 | 7.86 | **5.22** |
| Simple 합성 : 보호 부위 변화량 | 4.03 | 3.97 | 3.38 | **0.26** | 1.25 | 0.62 |
| Realistic 합성 : 목표 부위 색상 오차 | 13.89 | 12.74 | 10.28 | 10.81 | 8.81 | **8.59** |
| Realistic 합성 : 보호 부위 변화량 | 3.79 | 3.62 | 3.00 | **0.39** | 0.74 | 0.66 |
| R01 : 잇몸 추종도 | 0.49 | 0.48 | 1.00 | 1.00 | 0.94 | 1.00 |
| R01 : 보호 부위(치아) 변화량 | 2.92 | 2.84 | 2.36 | **0.28** | 0.55 | 0.39 |
| R01 : 잇몸색 침범 면적 | 19.7% | 14.5% | 28.3% | **0%** | 3.6% | **0%** |
| lower : 치아 추종도 (치아만 바꿈) | 0.45 | 0.55 | 0.91 | 0.71 | 0.74 | 0.86 |
| lower : 잇몸 반대 방향 이동 (치아만 바꿈) | −0.38 | −0.45 | 0.02 | 0.00 | −0.10 | −0.03 |
| lower : 잇몸색 침범 면적 | 37.2% | 20.9% | 38.8% | **0%** | 1.3% | **0%** |

- **CSA (Realistic)의 비가시 영역** : Realistic 합성 평가에서 ③ 대비 목표 부위 색상 오차 30.8% 감소, 보호 부위 변화량 79.6% 감소
- **전체와의 차이** : CSA (Realistic)·(Mixed)의 비가시 영역 색상 오차·보호 부위 변화량이 전체와 0.6 이내. CSA (Simple)의 Realistic 합성 색상 오차는 비가시 영역에서 오히려 0.94 감소
- **잇몸색 침범** : TRELLIS.2·③·평균색 보정의 비가시 영역 침범 면적이 전체의 1.7\~2.2배(R01 ③ 8.1 → 14.5%, lower ③ 10.4 → 20.9%). CSA 3종의 비가시 영역 침범 면적 0\~3.6%

**비가시 영역 사례** : R01 평가, 평가 치아 3, 잇몸만 바꾼 reference. 이 치아 모델의 비가시 영역 잇몸색 침범 면적 TRELLIS.2 30.5%, ③ 23.0%, 평균색 보정 42.5%, CSA (Simple) 0%, CSA (Realistic) 8.7%, CSA (Mixed) 0%(seed 세 회 평균)

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

- TRELLIS.2·③의 잇몸은 reference보다 붉고 진한 색. 평균색 보정의 잇몸과 어금니 주변은 보랏빛, CSA (Simple)은 치아·잇몸 모두 흰빛으로 퇴색, CSA (Realistic)의 분홍 잇몸이 reference와 가장 근접, CSA (Mixed)는 그보다 연한 색

## 7. Ablation Study

| 실행 | Target | Protect | Joint | 계수 지도 | TRELLIS.2 − ③ 입력 | Simple 학습 : Simple 합성 목표 / 보호 | Simple 학습 : R01 보호 / 밝기 | Realistic 학습 : Realistic 합성 목표 / 보호 | Realistic 학습 : R01 보호 / 밝기 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| CSA | ✓ | ✓ | ✓ | ✓ | ✓ | 5.33 / 0.27 | 0.22 / 82·74 | 8.24 / 0.70 | 0.54 / 68·58 |
| 계수 지도 제거 | ✓ | ✓ | ✓ | | ✓ | 5.15 / 0.20 | 0.19 / 81·73 | 8.82 / 0.47 | 0.29 / 67·58 |
| ③만 입력 | ✓ | ✓ | ✓ | ✓ | | 5.45 / 0.19 | 0.19 / 83·73 | 8.58 / 0.58 | 0.37 / 67·57 |
| Target Loss 제거 | | ✓ | ✓ | | ✓ | 4.33 / 0.14 * | 0.14 / 71·62 * | 8.88 / 0.36 | 0.30 / 60·51 |
| Protect Loss만 | | ✓ | | | ✓ | 4.24 / 0.19 * | 0.16 / 69·61 * | 8.57 / 0.44 | 0.39 / 61·51 |
| 편집 쌍 Loss 제거 | | | | | ✓ | 4.56 / 1.01 | 0.69 / 69·61 | 7.51 / 1.75 | 1.16 / 65·54 |

- 모든 실행에 Reconstruction·Detail Loss 공통. 밝기 : R01 치아·잇몸 L\*(reference 70·60)
- \* Loss 8조합 비교의 CPU 학습 결과, 다른 실행(GPU 학습)과 소수 첫째 자리 차이 가능(Appendix C.1)

### 7.1 계수 지도

- Simple 학습 : 제거 시 목표 부위 색상 오차 −0.18, 보호 부위 변화량 −0.06으로 오히려 개선(평가 치아 모델 3개 모두). CSA가 앞선 지표는 거칠기 오차뿐(0.079 vs 0.083)
- Realistic 학습 : 제거 시 목표 부위 색상 오차 +0.58 악화, 보호 부위 변화량 −0.23 개선. 한쪽씩만 변화
- 학습 중 계수 지도 손실의 미감소(0.30 → 0.36). 같은 기간 Reconstruction Loss 0.23 → 0.05
- 출력 분해 : CSA (Simple)의 R01 치아 L\* 변화 +21 중 ③ 넓은 색 계수 기여 −33, 잔차 기여 +55. 계수 경로가 아닌 잔차 중심의 출력, 계수를 따르지 않아도 다른 Loss가 줄어드는 구조(Appendix C.3·C.4)
- 판정 : 독립 기여 미입증

### 7.2 두 생성 결과의 필요성

- ③만 입력(TRELLIS.2 − ③ 입력 0)의 결과가 두 학습 데이터 모두 CSA와 동등 수준
- 출력 분해 : TRELLIS.2 − ③ 계수(β)의 R01 치아 L\* 기여 절댓값 0.6 이하, 사실상 미사용
- 판정 : 생성 두 번의 비용 미정당화

### 7.3 Loss별 기여

- **편집 쌍 Loss** : 보호 부위 변화량 감소의 주 요인. 제거 시 Simple 학습 0.27 → 1.01, Realistic 학습 0.70 → 1.75
- **Protect Loss** : 단독으로도 보호 부위 변화량 대부분 감소(CPU 비교 기준 편집 쌍 Loss 제거 1.07 → Protect Loss만 0.19)
- **Joint Loss** : 단독 효과는 작음(1.07 → 0.77), Protect Loss와 결합 시 최저(0.14)
- **Target Loss** : 출력 밝기가 reference를 따르게 하는 항
  - Simple 학습 : 포함 시 밝기 과다, 제거 시 Simple 합성 정확도와 보호도 개선(4.75 / 0.21 → 4.33 / 0.14, CPU 비교 기준)
  - Realistic 학습 : 제거 시 reference보다 어두운 출력(R01 치아 60\~61, 잇몸 51)과 R01 잇몸 추종도 감소(0.94 → 0.82\~0.87)
  - 결론 : 밝기의 정오는 Target Loss 자체가 아닌 학습 데이터의 reference–정답 관계로 결정
- **구조 요소** : 부위 제한 attention, 대역 분해, 경계 인접 표시의 ablation 미수행

## 8. 결론 및 향후 계획

**확인된 성과**

- 미학습 치아 모델 3개에서 목표 부위 외관 정확도 향상과 보호 부위 변화량 감소의 동시 달성(Realistic 합성 평가, 비가시 영역 포함)
- 밝기 과다의 원인 규명과 학습 데이터 교체를 통한 해소
- 잇몸색 침범과 잇몸 반대 방향 이동의 억제(R01·lower, CSA (Mixed) 침범 면적 0%)

**미해결 문제**

- 계수 지도와 TRELLIS.2 − ③ 입력의 독립 기여 미입증
- 세부 무늬 소실 : 정답 무늬와 무관한 ③ 결의 부분 유지 수준
- 채도 과다 : R01·lower 모두 reference보다 높은 채도
- CSA (Realistic)의 보호 부위 변화량 : CSA (Simple) 대비 약화
- 새 재질 색에 대한 일반화 미검증(3.2)

**향후 계획**

- 잔차 경로 제한 또는 세부 결 보존 Loss 강화를 통한 무늬 보존 검토
- 구조 요소 ablation
- 교수님 지정 순서의 소파·셔츠 같은 범주 학습·평가, 이후 범주 간 평가

## Appendix

<details>
<summary><b>A. 치아 모델 1개 학습 확인</b></summary>

- 치아 모델 1개(lower)의 Simple 합성 재질 4묶음으로 학습, 같은 치아 모델의 다른 재질 4묶음으로 평가
- 손실 0.48 → 0.05 안팎, 학습 재질의 목표 부위 색상 오차 ③ 16.9 → 3.7

| 미학습 재질 | TRELLIS.2 | ③ | CSA (Simple) |
| :-- | :-: | :-: | :-: |
| 목표 부위 색상 오차 (비가시 영역) | 15.6 (15.8) | 14.9 (15.2) | 5.4 (5.5) |
| 보호 부위 변화량 (비가시 영역) | 4.18 (4.35) | 4.30 (4.48) | 0.45 (0.47) |

</details>

<details>
<summary><b>B. 전체 사례</b></summary>

**Simple 합성 평가 : 평가 치아 2, 치아만 바꿈(색 묶음)**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (색 묶음)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_FJPU30RL_D10.png" width="150" alt="치아만 바꿈 (색 묶음) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_labial.png" width="150" alt="치아만 바꿈 (색 묶음), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_labial.png" width="150" alt="치아만 바꿈 (색 묶음), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (색 묶음), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_labial.png" width="150" alt="치아만 바꿈 (색 묶음), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), 정답, 뒤쪽"> |

**Simple 합성 평가 : 평가 치아 1, 치아만 바꿈(줄무늬 묶음)**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (줄무늬 묶음)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_0166M778_D10.png" width="150" alt="치아만 바꿈 (줄무늬 묶음) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 정답, 뒤쪽"> |

- 정답 잇몸의 뚜렷한 줄무늬, CSA 3종 모두 줄무늬 소실

**Simple 합성 평가 : 평가 치아 3, 치아만 바꿈(색 묶음)**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (색 묶음)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_01J4YSDX_D10.png" width="150" alt="치아만 바꿈 (색 묶음) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_labial.png" width="150" alt="치아만 바꿈 (색 묶음), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_labial.png" width="150" alt="치아만 바꿈 (색 묶음), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (색 묶음), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_labial.png" width="150" alt="치아만 바꿈 (색 묶음), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (색 묶음), 정답, 뒤쪽"> |

**Realistic 합성 평가 : 평가 치아 1, 치아만 바꿈(줄무늬 묶음)**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈 (줄무늬 묶음)**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778p_D10.png" width="150" alt="치아만 바꿈 (줄무늬 묶음) reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_E0_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_E0_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_ON_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_ON_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_old_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_GT_labial.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778p_D10_GT_lingual.png" width="150" alt="치아만 바꿈 (줄무늬 묶음), 정답, 뒤쪽"> |

**Realistic 합성 평가 : 평가 치아 2, 치아만 바꿈**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_FJPU30RL_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

**Realistic 합성 평가 : 평가 치아 2, 잇몸만 바꿈**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_FJPU30RL_D01.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_GT_labial.png" width="150" alt="잇몸만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_FJPU30RL_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈, 정답, 뒤쪽"> |

**Realistic 합성 평가 : 평가 치아 3, 잇몸만 바꿈**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_01J4YSDX_D01.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_old_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_old_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_GT_labial.png" width="150" alt="잇몸만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_01J4YSDX_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈, 정답, 뒤쪽"> |

**Realistic 합성 평가 : 평가 치아 1, 치아만 바꿈**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_rs_0166M778_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_mean_ab_labial.png" width="150" alt="치아만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_mean_ab_lingual.png" width="150" alt="치아만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_old_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_old_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_projected_labial.png" width="150" alt="치아만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_projected_lingual.png" width="150" alt="치아만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_mix_labial.png" width="150" alt="치아만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_rs_mix_lingual.png" width="150" alt="치아만 바꿈, CSA (Mixed), 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/rs_0166M778_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

**R01 평가 : 평가 치아 2**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_FJPU30RL_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

**R01 평가 : 평가 치아 1**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_0166M778_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_mean_ab_labial.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_mean_ab_lingual.png" width="150" alt="잇몸만 바꿈, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_projected_labial.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_projected_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_mix_labial.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_rs_mix_lingual.png" width="150" alt="잇몸만 바꿈, CSA (Mixed), 뒤쪽"> |

**R01 평가 : 평가 치아 3, 원래 reference**

| reference | 비교군 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **원래 reference**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_A.png" width="150" alt="원래 reference reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_labial.png" width="150" alt="원래 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_lingual.png" width="150" alt="원래 reference, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_labial.png" width="150" alt="원래 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_lingual.png" width="150" alt="원래 reference, ③, 뒤쪽"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_mean_ab_labial.png" width="150" alt="원래 reference, 평균색 보정, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_mean_ab_lingual.png" width="150" alt="원래 reference, 평균색 보정, 뒤쪽"> |
|  | CSA (Simple) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_labial.png" width="150" alt="원래 reference, CSA (Simple), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_lingual.png" width="150" alt="원래 reference, CSA (Simple), 뒤쪽"> |
|  | CSA (Realistic) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_projected_labial.png" width="150" alt="원래 reference, CSA (Realistic), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_projected_lingual.png" width="150" alt="원래 reference, CSA (Realistic), 뒤쪽"> |
|  | CSA (Mixed) | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_mix_labial.png" width="150" alt="원래 reference, CSA (Mixed), 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_rs_mix_lingual.png" width="150" alt="원래 reference, CSA (Mixed), 뒤쪽"> |

**lower 평가 : 정면, 치아만 바꿈**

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
<summary><b>C. 세부 원인 분석</b></summary>

**C.1 Loss 8조합 (Simple 합성 데이터, 계수 지도 제외, CPU 학습)**

| 사용 Loss (Reconstruction·Detail 공통) | Simple 합성 목표 (비가시) | Simple 합성 보호 (비가시) | R01 잇몸 추종도 | R01 보호 부위 변화량 | R01 치아 / 잇몸 밝기 (reference 70 / 60) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ③ | 12.61 (12.67) | 3.93 (3.97) | 0.48 | 2.80 | 65 / 47 |
| 없음 (편집 쌍 Loss 제거) | 4.98 (5.12) | 1.07 (1.07) | 0.94 | 0.72 | 69 / 61 |
| Target | 4.79 (4.97) | 0.55 (0.55) | 0.98 | 0.37 | **79 / 71** |
| Protect | **4.24 (4.28)** | 0.19 (0.18) | 0.92 | 0.16 | 69 / 61 |
| Joint | 4.45 (4.58) | 0.77 (0.77) | 0.92 | 0.48 | 69 / 63 |
| Target + Protect | 4.66 (4.78) | 0.22 (0.21) | 0.98 | 0.23 | **80 / 72** |
| Target + Joint | 4.53 (4.70) | 0.48 (0.47) | 0.98 | 0.32 | **80 / 71** |
| Protect + Joint | 4.33 (4.37) | **0.14 (0.14)** | 0.94 | **0.14** | 71 / 62 |
| Target + Protect + Joint | 4.75 (4.86) | 0.21 (0.21) | 0.99 | 0.19 | **81 / 72** |

- Target Loss 포함 실행의 밝기 +9\~11, Protect·Joint Loss의 밝기 영향 미미
- R01 잇몸색 침범 면적 : 편집 쌍 Loss 제거 0.2%, Joint만 0.03%, 나머지 0%

**C.2 데이터의 밝기 관계 계산**

- 대상 : 학습 치아 모델 7개 × 묶음 4개 × reference 네 장의 부위 평균 L\*(4.1 표)
- 편집 전후 변화의 비(정답 변화 / reference 변화, 색·셋 다 묶음) : Simple 합성 1.14, Realistic 합성 1.16
- 회귀(정답 − ③ ~ reference − ③) : Simple 합성 치아 기울기 0.95·절편 9.5, 잇몸 1.09·7.4 / Realistic 합성 치아 0.78·1.1, 잇몸 0.68·0.4. 절편 차이가 두 데이터의 핵심 차이

**C.3 출력 분해 (R01 원래 reference, seed 42, 평가 치아 모델 3개 평균, 치아 L\*)**

| 실행 | ③ 넓은 색 계수 α | 넓은 색 기여 | 잔차 기여 | TRELLIS.2 − ③ 기여 | ③ 세부 결 계수 α | 출력 − ③ |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| CSA (Simple) | −0.55 | −33.5 | +55.0 | −0.2 | −0.72 | +21.5 |
| 계수 지도 제거 (Simple 학습) | −0.74 | −45.5 | +65.4 | −0.1 | −0.96 | +20.0 |
| 편집 쌍 Loss 제거 (Simple 학습) | −0.37 | −22.7 | +31.1 | −0.6 | −0.90 | +8.0 |
| CSA (Realistic) | −0.45 | −27.3 | +34.2 | −0.2 | −0.62 | +6.8 |
| CSA (Mixed) | −0.57 | −34.8 | +42.4 | −0.2 | −0.72 | +7.5 |

- 전 실행 공통 : ③ 넓은 색의 37\~74% 축소와 잔차(reference 조각에서 나온 값)로의 대체, ③ 세부 결의 62\~96% 제거
- 설계 의도(③ 대역별 증감)와 달리 잔차가 출력 색의 주된 출처

**C.4 계수 지도 점검**

- 식 : 지침서와 일치. 편집 쌍 4개, 대역, 채널마다 2×2 ridge(목표 1 / 보호 2, λ = 0.05·trace + 0.002²), clip ±1, 신뢰도 가중. 입력 채널 위치도 출력식과 일치
- 정답으로 푼 계수의 요구 : 색 묶음에서 β +0.35, 모델 예측은 0 근처
- 중간 결·세부 결 대역의 신뢰도 0.07\~0.38, 사실상 넓은 색 대역만 지도

**C.5 색 변환 점검**

- sRGB 0.5 회색 → L\* 53.39, 흰색 → 100, 표준값과 일치. sRGB → Lab → sRGB 왕복 오차 1e−14
- 모델 입력·출력·reference 조각 모두 Lab/100의 같은 단위, 밝기 과다와 무관

**C.6 학습·평가 분리 점검**

- 같은 환자의 위·아래턱은 같은 ID, 11개 ID 모두 상이로 환자 중복 0건
- R01 이미지와 평가 치아 모델은 학습 미사용. 다만 Realistic 합성 평가 묶음은 평가 치아 모델의 R01 원래 이미지로 만든 생성 텍스처 기반, R01 평가와 완전 독립은 아님

</details>

<details>
<summary><b>D. 세부 수치 : 치아 모델별</b></summary>

| 평가 치아 | 평가 | TRELLIS.2 | ③ | 평균색 보정 | CSA (Simple) | CSA (Realistic) | CSA (Mixed) |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | Simple 합성 목표 / 보호 | 11.20 / 3.86 | 10.68 / 3.92 | 9.75 / 3.58 | 5.85 / 0.24 | 8.01 / 1.12 | 5.01 / 0.55 |
| 2 | Simple 합성 목표 / 보호 | 13.63 / 3.61 | 14.43 / 3.34 | 11.65 / 3.08 | 5.03 / 0.27 | 7.84 / 1.16 | 5.46 / 0.58 |
| 3 | Simple 합성 목표 / 보호 | 11.66 / 4.53 | 12.73 / 4.52 | 11.13 / 3.33 | 5.10 / 0.29 | 7.67 / 1.43 | 4.91 / 0.72 |
| 1 | Realistic 합성 목표 / 보호 | 12.71 / 3.39 | 11.23 / 2.98 | 9.58 / 2.57 | 11.11 / 0.33 | 8.09 / 0.63 | 7.69 / 0.58 |
| 2 | Realistic 합성 목표 / 보호 | 13.06 / 4.25 | 13.11 / 3.94 | 11.33 / 3.12 | 13.13 / 0.42 | 8.56 / 0.95 | 8.64 / 0.73 |
| 3 | Realistic 합성 목표 / 보호 | 13.54 / 2.94 | 12.21 / 3.08 | 10.42 / 2.54 | 11.00 / 0.41 | 8.08 / 0.52 | 9.04 / 0.51 |
| 1 | R01 보호 부위 변화량 / 침범 면적 | 2.43 / 6.4% | 2.31 / 4.1% | 1.91 / 9.9% | 0.16 / 0% | 0.44 / 0.45% | 0.30 / 0% |
| 2 | R01 보호 부위 변화량 / 침범 면적 | 2.74 / 9.1% | 2.55 / 8.1% | 1.78 / 12.4% | 0.22 / 0% | 0.52 / 1.3% | 0.31 / 0% |
| 3 | R01 보호 부위 변화량 / 침범 면적 | 3.57 / 15.1% | 3.56 / 12.2% | 3.24 / 21.8% | 0.27 / 0% | 0.66 / 4.2% | 0.47 / 0% |
| 1 | R01 치아 / 잇몸 밝기 (reference 69 / 58) | 63 / 50 | 64 / 48 | 64 / 48 | 81 / 71 | 67 / 57 | 68 / 62 |
| 2 | R01 치아 / 잇몸 밝기 (reference 71 / 63) | 59 / 46 | 61 / 45 | 61 / 45 | 82 / 75 | 69 / 60 | 69 / 65 |
| 3 | R01 치아 / 잇몸 밝기 (reference 71 / 60) | 66 / 51 | 68 / 49 | 68 / 49 | 83 / 74 | 69 / 59 | 69 / 63 |

- 평가 치아 1 : 0166M778, 2 : FJPU30RL, 3 : 01J4YSDX
- CSA (Realistic)의 Realistic 합성 목표 부위 색상 오차, R01 밝기 : 평가 치아 모델 3개 모두 CSA (Simple)보다 우수. 보호 부위 변화량 : 3개 모두 CSA (Simple)보다 큼

</details>

<details>
<summary><b>E. 범주 간 실험 : 소파 학습 모델 (교수님 변경 전 기본 설정)</b></summary>

- 소파 1개의 Simple 합성 재질 4묶음으로 학습한 CSA (Simple, 소파 학습)를 치아 합성 재질, 치아 realistic reference, 12/22 Part Appearance의 소파·셔츠 reference에 적용
- 소파 reference는 학습 소파와 같은 형상, 진단용. 셔츠는 학습 미사용 물체
- 재질 구분 : 출력 결이 다른 reference보다 자기 reference에 더 가까운 정도. 0이면 두 재질의 결 구분 불가

| | ③ | CSA (Simple, 소파 학습) |
| :-- | :-: | :-: |
| lower Simple 합성 : 목표 부위 색상 오차 / 보호 부위 변화량 | 14.9 / 4.30 | 6.1 / 1.12 |
| lower : 잇몸 반대 방향 이동 (치아만 바꿈) | −0.47 | −0.07 |
| R01 : 보호 부위 변화량 / 잇몸 밝기 (reference 60) | 2.80 / 47 | 1.01 / 64 |
| 소파 좌판 밝기 L\* (reference 26) | 15 | 53 |
| 셔츠 앞판 밝기 L\* (reference 60) | 57 | 73 |
| 소파 좌판 재질 구분 (가죽 / 패브릭) | 0.76 | 0.03 |
| 셔츠 앞판 재질 구분 (가로 / 세로 줄무늬) | 1.12 | 0.63 |

- 치아 : 치아 학습보다 약하지만 같은 방향의 개선
- 소파·셔츠 : 색 퇴색과 가죽·패브릭 결, 셔츠 줄무늬의 소실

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

- TRELLIS.2·③의 가죽·패브릭 결과 줄무늬 방향은 reference와 일치, CSA (Simple, 소파 학습)는 색이 연해지고 결과 줄무늬가 거의 사라진 결과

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
<summary><b>F. 지침서 판단 기준</b></summary>

| 지침서 기준 | 판정 | 근거 |
| :-- | :-- | :-: |
| 목표 재질 전달과 보호 부위 보존의 동시 개선 | 색 : 충족(평가 치아 모델 3/3, 비가시 영역 포함). 무늬 : 미충족 | 6.1, 6.2, 6.3 |
| 보호·목표 부위가 함께 둔해지면 실패 | 색 : 해당 없음(R01 잇몸 추종도 ③ 0.48 → CSA 0.94\~1.00). 무늬 : 해당 | 6.1 |
| 계수 지도 제거 시 이점이 없으면 계수 학습의 기여 주장 보류 | 보류 | 7.1 |
| 생성 두 번의 비용 정당화 | 미정당화 | 7.2 |
| 평균색 보정과 동등하면 재질 전이 주장 보류 | 색 : CSA가 평균색 보정보다 우수. 무늬 소실로 재질 전이 주장은 보류 | 6.1 |

</details>

<details>
<summary><b>G. 실행 기록</b></summary>

| 항목 | 기록 |
| :-- | :-- |
| 가중치 / 장치 | TRELLIS.2-4B / RTX 4070 SUPER, 최대 메모리 4.2GB |
| 키트 코드 변경 | 원본 유지. 치아 모델 1개 학습 확인과 7:3 분할은 키트 명령 인자로 지정. Realistic 합성 데이터는 키트 학습 데이터 생성 코드의 재질·렌더 함수만 교체, Loss 8조합은 Loss 함수만 교체 |
| 7:3 분할 | 치아 모델 10개(lower 제외), 무작위 seed 0. 학습 재질 묶음 index 0\~3, 평가 4\~7 |
| Simple 합성 reference | 위 45° 직교 렌더, 512px, 빛 두 개(GGX 근사), 그림자·간접광 없음, 금속성 0 |
| Realistic 합성 reference | 생성 텍스처(R01 원래 이미지로 만든 TRELLIS.2·③, seed 0·1·42 중 하나) + 부위별 편집, Simple 합성과 같은 카메라, forest HDRI(TRELLIS.2 렌더러의 조명 계산) + 화면 공간 차폐(세기 1.5) + ACES 톤매핑, 노출 0.70(학습 치아 모델 7개 × 4묶음 원래 재질에서 렌더 평균 L\* = 정답 평균 L\*), 해 방향 ±60° |
| 정답 | 재질 정의를 표면점 20만 개 위치에서 계산한 기본색(sRGB)과 거칠기, 비가시 영역 포함 |
| 학습 | 1,200회 갱신, 표면점 512개 × 네 장, AdamW 학습률 0.001, 학습 seed 47, 모든 실행 같은 초기화에서 새로 학습. Loss 8조합만 CPU 학습 |
| 생성 수 / 실패 | 치아 모델 1개 학습 확인 32회, Simple 합성 7:3 320회, Realistic 합성 320회, 소파 학습 64회 / 실패 0. 생성 seed 42. R01 평가는 기존 생성 결과(치아 모델 11개 × 두 장 × 두 방법 × seed 0·1·42) 재사용 |
| 실행 시간 | 치아 모델 1개 학습 확인 11.5분. Simple 합성 7:3 전체 92분(생성 약 76분, 학습 실행당 약 1.2분, 평가 실행당 약 1.7분). Realistic 합성 126분(생성 81분, 학습·평가 34분, R01 평가 12분). Target Loss 제거 Realistic 학습 2개 17분. Loss 8조합 40분. 소파 학습 22.6분 |
| 렌더 | 모든 비교군 같은 방식 : 표면점 값을 512³ 복셀로 옮김(같은 부위 점 4개 거리 가중 평균), 12/22 노트와 같은 조명·카메라의 PBR 렌더. TRELLIS.2·③ 그림도 GLB 렌더보다 조금 부드러운 결과 |
| 재구성 시 추가 계산 (12/29) | 새 생성·학습 0회. lower 평가와 무늬 세기를 비교군 6개로 재계산, 평균색 보정·CSA (Realistic)·CSA (Mixed) 그림 추가 렌더. Realistic 합성 데이터의 정답 − reference 밝기 차를 전체 112개로 재계산(+0.4 / −0.6, 이전 판의 +1.2 / −0.4는 생성 도중 일부 데이터 값) |
| 미수행 | 소파·셔츠 같은 범주 학습·평가, 합성 평가의 여러 seed, 사람 판정, 외부 방법 비교, 구조 요소 ablation |
| 환자 식별 정보 | 그림과 표에는 스캔 형상 렌더와 합성·realistic reference만 포함 |

</details>
