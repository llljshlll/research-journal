# CLS 차단 block 분석

## 요약

| | 답 / 결과 |
| :-- | :-- |
| Q1 | CFG **안 씀**. TRELLIS.2 기본 설정(`guidance_strength = 1.0`) 그대로 |
| Q2 | 근거가 된 기존 방법은 **없음**. 집합을 비교해서 고른 것. |
| R1 | 홀수 block 차단은 **오히려 나쁨**. 짝수 15개는 침범 7.1%로 가장 안정적. block을 하나씩만 막아 보면 **16번**이 침범을 가장 크게 줄이고(14.3 → 6.7%), **28번**이 치아 색을 가장 많이 개선함(색 오차 19.0 → 12.0). 두 효과 모두 12 step 중 **앞 6 step에서만 막아도 거의 그대로 나옴**. 왜 이 block들인지는 아직 설명 못 함 |
| R2 | 폐곡면으로 닫아도 **7 seed 평균은 거의 안 달라짐**. 열린 쪽에서만 잇몸 색이 크게 틀어지는 seed가 있음 (mesh 1개) |
| R3 | ④+ 짝수는 ③+ 짝수보다 **약간 나쁨**. self-attention 제한은 도움이 안 됨 |

**용어**

| 표기 | 뜻 |
| :-- | :-- |
| ① / ② / ③ / ④ | 부위별 attention 제한 : 없음 / self만 / cross만 / 둘 다 |
| + (예 : ③+) | 30개 block 전부에 CLS 차단 |
| + 짝수 (예 : ③+ 짝수) | 짝수 번째 block 15개(0, 2, …, 28)에만 CLS 차단 |
| 침범 면적 | 치아 표면 중 색이 잇몸 쪽에 더 가까운 비율 |
| 색 오차 (ΔE00) | 치아/잇몸 평균 색과 레퍼런스 같은 부위 색의 차이 |
| 치아 얼룩 | 치아 안에서 0.3mm 떨어진 두 점의 밝기 차이 |

지표는 모두 낮을수록 좋음 (12/11 노트 5-6과 같음).

---

## 질문에 대한 답

### Q1. CFG를 쓰고 있나? → 쓰지 않음

- 공개 모델(`microsoft/TRELLIS.2-4B`)의 설정이 `guidance_strength: 1.0`이고 우리는 수정하지 않음. 이 값이면 코드가 조건 입력으로 forward를 한 번만 함 (`classifier_free_guidance_mixin.py:10`)

### Q2. CLS 차단을 짝수/홀수 block 단위로 한 근거

**근거가 된 기존 방법은 없음.** 가설을 세워서 정한 것이 아니라 여러 조합을 비교해서 고른 것.

- CaliTex에서 가져온 것은 "파트별로 self/cross-attention 제한"까지. CLS 차단과 block 선택은 우리가 추가
- CLS를 막아 본 이유 : ③에서 치아 토큰 cross-attention의 약 63%가 CLS 쪽 5개 토큰으로 감. 이 토큰들은 이미지 전체를 요약해서, 치아가 잇몸색을 보게 되는 통로가 될 수 있음
- 문제 : 30개 block 전부 막으면(③+) 침범은 줄지만 치아 얼룩이 커짐(1.53 → 2.10). 그래서 일부 block만 막는 조합을 비교함
- **한계** : 여러 조합을 본 뒤에 짝수를 고른 것이고, 왜 짝수인지는 설명하지 못했음
- 3D 생성 DiT의 cross-attention 이미지 조건(CLS/register)을 block별로 막는 연구나 짝수/홀수 구분을 설명하는 연구는 못 찾음

---

## 실험 보고

### R1. CLS 차단 block 분석

**설정** : AKHIE0CJ mesh + 자기 레퍼런스, 1024³, 12 step. cross 부위 제한(③)은 30개 block 전부에 걸고, CLS 차단만 지정한 block에 적용. seed 7개 = 42, 0, 1, 2, 3, 4, 5.

| 실험 | 차단 block |
| :-- | :-- |
| block 하나씩 | 0~29번 (30가지) |
| 0 + 홀수 2종 | 0, 3, 5, …, 29 / 0, 1, 3, 5, …, 29 |
| 앞 / 뒤 15개 | 0–14 / 15–29 |
| 무작위 15개 4종 | 0 포함 2종(A, B), 0 제외 2종(C, D). 구체적인 block은 `block_single.py` 참고 |
| 후속 : 짝수−28 / 홀수+28 | 0, 2, …, 26 / 1, 3, …, 29 + 28 |
| 후속 : step 구간 | 16번 또는 28번만, 앞 6 step(0–5) 또는 뒤 6 step(6–11)에서만 |

**R1 결론 요약** 

| CLS 차단 block | 침범 면적 | 치아 얼룩 | 치아 색 오차 |
| :-- | :-: | :-: | :-: |
| 없음 (③) | 14.3% | 1.53 | 19.0 |
| **짝수 15개** | **7.1%** | **0.99** | **11.6** |
| 홀수 15개 / 0+홀수 2종 | 28.4 ~ 30.3% | 2.24 ~ 2.39 | 22.4 ~ 25.0 |
| 짝수에서 28번만 뺌 | 7.9% | 0.98 | **22.3** |
| 홀수에 28번만 더함 | 24.5% | 2.19 | **14.1** |
| 16번 하나만 | **6.7%** | 1.21 | 19.0 |

#### R1-1. block 하나만 막으면 (30개 × 7 seed)

![단일 block](../../docs/assets/meetings/20261213/r1_single_block.png)

| 순위 | block | 침범 면적 (seed 범위) | 치아 색 오차 | 치아 얼룩 |
| :-: | :-: | :-: | :-: | :-: |
| 1 | **16** | **6.7%** (4.0~9.1) | 19.0 | 1.21 |
| 2 | 7 | 10.6% (6.1~15.6) | 16.7 | 1.41 |
| 3 | 28 | 11.2% (6.6~18.2) | **12.0** | 1.56 |
| | 30개 평균 | 13.9% | 19.0 | 1.48 |
| | ③ (차단 없음) | 14.3% | 19.0 | 1.53 |

- **대부분의 block은 ③과 차이가 없음.** block 16만 7 seed 모두 ③(14.3%)보다 낮고, 침범만 보면 짝수 15개(7.1%)와 같은 수준
- **block 28은 치아 색 담당** : 치아 색 오차 12.0으로 30개 중 최저
- **효과가 더해지지 않음** : 홀수 block을 하나씩 막으면 평균 14.9%로 ③과 비슷한데, 15개를 같이 막으면 28.4%로 나빠짐
- block 0은 특별하지 않음 (침범 14.1%)
- 다른 mesh에서도 확인해볼 필요 있음

#### R1-2. 15개 block 조합 비교

![조합 비교](../../docs/assets/meetings/20261213/r1_combos.png)

| 차단 block | 침범 면적 | 치아 색 오차 | 치아 얼룩 |
| :-- | :-: | :-: | :-: |
| ① 적용 안 함 | 26.8% | 17.7 | 1.56 |
| ③ (차단 없음) | 14.3% | 19.0 | 1.53 |
| 앞 15개 | 13.4% | 20.0 | 1.62 |
| 뒤 15개 | 16.1% | 13.6 | 1.45 |
| 무작위 4종 | 7.0 ~ 15.5% | 10.7 ~ 19.7 | 1.43 ~ 1.67 |
| **짝수 15개** | **7.1%** | **11.6** | **0.99** |
| 홀수 15개 | 28.4% | 22.4 | 2.26 |
| 0 + 홀수 2종 | 28.5 ~ 30.3% | 24.7 ~ 25.0 | 2.24 ~ 2.39 |

1. **홀수 계열은 모두 실패** : ③보다 나쁨. **block 0을 넣어도 달라지지 않음** → "block 0 때문에 짝수가 좋았다"는 설명은 맞지 않음
2. **침범만 보면 짝수만 특별하지는 않음** : 무작위 B(7.0%)가 짝수(7.1%)와 같음. 다만 B는 색 오차(15.2)와 얼룩(1.43)이 짝수보다 나쁨
3. **얼룩은 짝수가 가장 낮음** : 비교한 8개 조합 모두 같은 seed에서 짝수보다 얼룩이 컸음 (56쌍 중 56쌍)
4. **색 오차는 짝수가 특별하지 않음** : 무작위 C(10.7)가 비슷함

#### R1-3. 치아 색은 block 28이 좌우하는가

R1-2에서 28번을 막은 조합이 치아 색이 좋아 보여서(결과를 본 뒤 세운 가설), 28번만 바꾼 조합으로 확인함.

| 차단 block | 침범 면적 | 치아 색 오차 | 치아 얼룩 |
| :-- | :-: | :-: | :-: |
| 짝수 15개 | 7.1% | 11.6 | 0.99 |
| **짝수 − 28** | 7.9% | **22.3** | 0.98 |
| 홀수 15개 | 28.4% | 22.4 | 2.26 |
| **홀수 + 28** | 24.5% | **14.1** | 2.19 |

- 28번을 빼면 색이 나빠지고(11.6 → 22.3), 더하면 좋아짐(22.4 → 14.1). 양방향 모두 확인
- 침범과 얼룩은 거의 안 변함 → **치아 색은 28번, 침범·얼룩은 짝수 패턴**이 따로 정하는 것으로 보임

#### R1-4. block 16, 28은 왜 효과가 있는가 (분석)

12 step 샘플링 중 모든 cross-attention 호출에서 "CLS 차단이 있을 때와 없을 때"를 같은 입력으로 비교해 측정 (③ 설정, seed 3개, 12 step × 30 block).

**측정 결과**

| | block 16 | block 28 | 전체 30개 |
| :-- | :-: | :-: | :-: |
| 앞 5개 토큰이 받는 attention 비율 (치아 토큰) | 0.64 (15위) | 0.29 (29위) | 평균 0.63 (0.25 ~ 0.98) |
| CLS 차단으로 바뀌는 크기 (block 입력 대비) | 0.21 (8위) | 0.17 (15위) | 0.09 ~ 0.48 (block 0 제외) |

- **앞 5개 토큰에 attention이 크게 몰림** : 평균 63%. 그중 **3번째 토큰 하나가 대부분(평균 58%)**을 받음. 16번도 같은 패턴(58%)이고, 28번은 여러 토큰에 퍼져 있음(합 29%)
- **차단하면 모든 토큰의 출력이 거의 같은 방향으로 바뀜** : 토큰들 사이 변화 방향의 일치도 0.91 이상, 치아 토큰과 잇몸 토큰의 변화 방향 유사도(cosine) 0.83~1.00. 즉 CLS 차단은 "이미지 전체 요약이 치아와 잇몸 구분 없이 모든 토큰에 더하는 공통 성분"을 빼는 것. 부위 마스크를 우회하는 통로라는 가설과 맞음
- **하지만 이 수치로는 16, 28이 구별되지 않음.** attention 비율, 변화 크기, value 크기 어느 것도 block별 침범/치아 색 효과와 상관이 약함 (Spearman |ρ| ≤ 0.31, p ≥ 0.10, 30개 block). 짝수/홀수 사이에도 차이가 없음 (block 0 제외, 중앙값 0.14 ↔ 0.17, p = 0.33)

**어느 step의 차단이 효과를 내는가** (16번 또는 28번만, 7 seed 평균)

| CLS 차단 | 침범 면적 | 치아 색 오차 | 치아 얼룩 |
| :-- | :-: | :-: | :-: |
| 없음 (③) | 14.3% | 19.0 | 1.53 |
| 16번, 12 step 전부 | 6.7% | 19.0 | 1.21 |
| 16번, **앞 6 step** (0–5) | **7.7%** | 18.7 | 1.34 |
| 16번, 뒤 6 step (6–11) | 12.4% | 19.2 | 1.39 |
| 28번, 12 step 전부 | 11.2% | 12.0 | 1.56 |
| 28번, **앞 6 step** (0–5) | 11.2% | **12.9** | 1.60 |
| 28번, 뒤 6 step (6–11) | 14.4% | 18.3 | 1.50 |

- 두 block 모두 **앞쪽 6 step(노이즈가 많은 초반)에서의 차단**이 효과의 대부분을 만들고, 뒤쪽 6 step만 막으면 ③과 비슷해짐
- 해석 (추정) : 초반 step에서 전체 색과 부위 배치가 정해지는데, 이때 공통 성분을 빼 주는 것이 효과를 냄
- **왜 16, 28번인지는 여전히 모름.** 이웃 block(15, 17, 27, 29번)을 하나씩 막으면 효과가 없었음 (침범 14.1~17.2%, 치아 색 18.6~21.4). 학습된 가중치가 block마다 다르게 쓰인다는 것 말고는 설명하지 못함
- 한계 : AKHIE0CJ 1개 mesh. attention 측정은 seed 3개

#### R1-5. 생성 결과 (seed 42 고정)

R1에서 비교한 조건을 모두 같은 mesh·레퍼런스·seed(42)·시점으로 비교. 수치도 **seed 42 하나의 값**이라 위 표의 7 seed 평균과 다름 (치아 색 오차는 모든 조건에서 평균보다 큼).

<details>
<summary>영상과 경계 확대 펼치기</summary>

**기준**

| | ① 적용 안 함 | ③ (차단 없음) | **짝수 15개** |
| :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/9329b7eb-d7df-40f0-ab1d-101b4cf5067d" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e08825a9-e760-4b51-b54d-5e38432ba9bf" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e2bcfaba-fdac-40e3-b1ab-de2826f7c473" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R3_1_ori_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/cross_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R3_3plus_even_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 48.9% / 25.7 / 1.66 | 27.1% / 24.9 / 1.25 | 8.0% / 18.6 / 0.88 |

**block 하나만** (30개 중 침범이 가장 낮은 16번, 치아 색 오차가 가장 낮은 28번)

| | 16번만 | 28번만 |
| :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/2ddc7e12-52cb-4fdd-b430-5f6321a5ed8e" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/77275bf5-e83d-4b1a-b031-eba5d720abe9" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_single_16_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_single_28_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 7.1% / 24.6 / 0.88 | 18.2% / 18.3 / 1.35 |

**홀수 계열**

| | 홀수 15개 | 0 + 홀수<br>(0,3,5,…,29) | 0 + 홀수<br>(0,1,3,…,29) |
| :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/6d066a35-f191-4c86-b5cf-32d4c8b9a612" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6c36ba6c-58f2-4853-b786-4a0613b1ec2c" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9f2dd4a2-a3d7-445e-abb2-90e228136895" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_odd15_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_zero_odd3_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_zero_odd1_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 34.6% / 28.2 / 1.91 | 35.7% / 30.6 / 1.89 | 33.6% / 30.6 / 2.03 |

**앞 / 뒤 15개**

| | 앞 15개 (0–14) | 뒤 15개 (15–29) |
| :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/6cd74693-13fc-4bbd-88a0-170e895cb23c" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/92bde070-8859-44d0-bcb8-b92b9eeea9df" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_first15_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_last15_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 13.1% / 24.8 / 1.52 | 28.4% / 21.2 / 1.50 |

**무작위 15개**

| | A (0 포함) | B (0 포함) | C (0 제외) | D (0 제외) |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/efe2adf5-a5d8-467c-a573-a15fb6754312" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/2e1fd4e9-6552-4538-8def-46470ec21a0e" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/894850f0-d608-4ea2-a371-5c16009d3432" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a85a612b-9731-46a8-bae7-acbc9b005ce4" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_rand0_a_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_rand0_b_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_rand_a_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_rand_b_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 22.1% / 20.2 / 1.70 | 7.5% / 21.4 / 1.27 | 17.7% / 15.4 / 1.64 | 14.7% / 27.7 / 1.40 |

**28번만 빼거나 더함**

| | 짝수 − 28 | 홀수 + 28 |
| :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/0ef4f04a-73b8-4fc7-a8ef-4d3492bf9f09" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/61b9980d-0341-45ab-924f-7f3006458ac1" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_even_no28_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_odd_p28_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 8.6% / 27.9 / 0.81 | 30.7% / 21.0 / 2.07 |

**step 구간**

| | 16번, 앞 6 step | 16번, 뒤 6 step | 28번, 앞 6 step | 28번, 뒤 6 step |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/b55d721a-58e5-412e-bf17-b671aa233b47" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/55c49f97-acc6-44a5-b0f4-6ea7f4efdd38" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c61e0964-618d-4243-b8f0-db552f474a55" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/8a8ff39d-51a5-496a-b22b-dc2f85004584" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R1_step_16_0_5_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_step_16_6_11_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_step_28_0_5_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_step_28_6_11_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 9.0% / 24.4 / 1.00 | 24.0% / 25.1 / 1.15 | 18.0% / 19.3 / 1.35 | 27.7% / 24.4 / 1.25 |

</details>

#### R1 결론

- **짝수 block 차단은 유효** (침범 7.1%, 얼룩 가장 낮음). 홀수 block 차단은 해롭고 block 0을 넣어도 안 고쳐짐
- **짝수만의 효과는 "얼룩이 가장 낮고 seed 간 안정적"이라는 점.** 침범과 치아색 모두 무작위로 고른 것이 더 나았음
- **하나씩 막았을 때 침범은 16번, 치아 색은 28번이 가장 크게 개선됨.** 앞 6 step에서만 막아도 효과가 거의 같음. 왜 짝수인지, 왜 이 block들인지는 설명하지 못함
- 한계 : mesh 1개, 16·28번 선정과 R1-3은 결과를 본 뒤 고른 것 → 다른 mesh 재현 필요

---

### R2. Watertight 여부에 따른 영향 (01661EUZ_lower)

#### R2-1. 폐곡면 확인과 변환

| | 원본 (열림) | 변환본 (닫힘) |
| :-: | :-: | :-: |
| mesh | <video src="https://github.com/user-attachments/assets/4433a18c-39d4-433d-874a-8c084736f221" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/39a0eae4-3c3b-4a2a-948e-97bda6ad6d71" width="300" controls loop muted preload="metadata"></video> |

#### R2-2. 비교 실험

- **조건** : ① 과 ③+ 짝수 × {열림, 닫힘} × seed 7개 = 28회. 같은 레퍼런스(`01661EUZ.png`), 1024³, 12 step
- **voxel 토큰** : 열림 8,280개 → 닫힘 11,095개 (바닥 막음면이 잇몸 토큰 2,815개를 추가)
- **평가** : 두 mesh 모두 열린 원본 표면 위 같은 점 100만 개에서 측정. 닫힌 mesh는 **막음면 위의 점 38만 개를 더하고 모두 잇몸으로 계산** 

![R2 결과](../../docs/assets/meetings/20261213/r2_watertight.png)

7 seed 평균 (괄호 = seed 범위). 낮을수록 좋음.

| | ① 열림 | ① 닫힘 | ③+ 짝수 열림 | ③+ 짝수 닫힘 |
| :-- | :-: | :-: | :-: | :-: |
| 침범 면적 | 10.5% (6.6~17.2) | **5.9%** (2.6~12.2) | 8.9% (7.3~11.2) | 7.5% (4.9~10.2) |
| 치아 색 오차 | 12.9 (7.8~19.0) | 15.7 (12.2~20.1) | **7.7** (3.1~12.7) | 9.9 (6.7~12.2) |
| 잇몸 색 오차 | 17.9 (9.8~**33.5**) | 18.3 (11.5~23.0) | 17.6 (13.2~**25.0**) | 17.4 (12.3~20.1) |
| 치아 얼룩 | 1.75 | 1.49 | 1.96 | 1.86 |

**관찰**

1. **평균으로는 폐곡면 변환의 일관된 개선이 없음.** 잇몸 색 오차는 같은 수준(17.9 ↔ 18.3, 17.6 ↔ 17.4)이고, **치아 색 오차는 닫은 쪽이 오히려 나쁨**(12.9 → 15.7, 7.7 → 9.9). 침범은 닫은 쪽이 낮은 경향(10.5 → 5.9, 8.9 → 7.5)이지만 seed 범위가 많이 겹침
2. **차이는 "나쁜 쪽 극단값"에서 보임** : 열린 쪽에서만 잇몸 색이 크게 틀어지는 seed가 나옴(① 열림 seed 42 : 33.5). 닫은 쪽 최대는 23.0. 다만 seed 7개라 우연일 수 있음
3. **색이 틀어지는 곳이 바닥만은 아님** : 바닥에서 5 mm 이내 잇몸과 나머지 잇몸의 색 오차가 거의 같음(17.5 ↔ 18.0). 구멍 근처만 깨지는 것이 아니라 전체 색조가 틀어짐

<details>
<summary>생성 결과 영상 (seed 42)과 6시점 비교</summary>

| | 열림 | 닫힘 |
| :-: | :-: | :-: |
| ① | <video src="https://github.com/user-attachments/assets/15b69b68-23d8-4fdb-b5f5-79425422f2e3" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/2fdee1c1-3335-42a4-b92b-3417213f45a7" width="300" controls loop muted preload="metadata"></video> |
| ③+ 짝수 | <video src="https://github.com/user-attachments/assets/52e2d21d-06ad-480d-9a6e-58362cc48c36" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9eb073b3-177c-4f31-a46e-19e9b08bf9a7" width="300" controls loop muted preload="metadata"></video> |

영상은 pbr. 아래는 albedo 6시점 (행 : 열림 ① / 열림 짝수 / 닫힘 ① / 닫힘 짝수).

![R2 시점 비교](../../docs/assets/meetings/20261213/R2_views_s42.png)

</details>

**한계**
- mesh 1개, seed 7개. 침범은 평균으로는 줄었지만(10.5 → 5.9%) 7개 seed 중 2개에서는 오히려 늘어서, 폐곡면의 효과라고 확정하기 어려움
- 막음면을 더하면 토큰이 34% 늘어서, "구멍이 없어서" 달라진 것인지 "토큰이 늘어서" 달라진 것인지 구분하지 못함

---

### R3. ④+ 짝수 (③+ 짝수 + self-attention 부위 제한)

**조건** : cross 부위 제한 + self 부위 제한(둘 다 30개 block 전부), CLS 차단은 짝수 15개 block. AKHIE0CJ + 자기 레퍼런스, seed 7개

| 조건 | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 | 경계 전환 폭 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ① 적용 안 함 | 26.8% | 17.7 | 8.6 | 1.56 | 2.60mm |
| ③ Cross만 | 14.3% | 19.0 | 11.9 | 1.53 | 1.73mm |
| **③+ 짝수** | **7.1%** | **11.6** | **7.7** | **0.99** | **1.17mm** |
| ④ 둘 다 | 27.3% | 23.5 | 11.5 | 1.58 | 2.13mm |
| ④+ (CLS 전부 차단) | 20.4% | 9.6 | 5.8 | 1.93 | 1.97mm |
| **④+ 짝수** | 9.9% | 13.0 | 8.0 | 1.15 | 미측정 |

![④+ 짝수 비교](../../docs/assets/meetings/20261213/R3_compare_s42.png)

(seed 42, 왼쪽부터 ① / ④ / ④+ / ③+ 짝수 / ④+ 짝수. 위 : 전체, 아래 : 경계 확대)

- **self attention 제한을 더해도 개선되지 않음** : ③+ 짝수 → ④+ 짝수에서 침범 7.1 → 9.9%, 얼룩 0.99 → 1.15, 치아 색 오차 11.6 → 13.0. 7 seed 중 침범 7번, 얼룩 7번, 치아 색 오차 6번이 ③+ 짝수보다 나쁨
- 그래도 ④(27.3%), ④+(20.4%)보다는 훨씬 낮음 → 짝수 block CLS 차단의 효과는 유지됨

<details>
<summary>생성 결과 영상 (seed 42)</summary>

|  | ① | ③+ 짝수 | ④ | ④+ | **④+ 짝수** |
| :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/9329b7eb-d7df-40f0-ab1d-101b4cf5067d" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e2bcfaba-fdac-40e3-b1ab-de2826f7c473" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/22aa2463-fc81-483a-9612-63beb02af06b" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b60164b5-32da-4ff7-9c28-6ecaaa739f7a" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/eaa28c3b-9f0f-4cac-b832-118a08327516" width="190" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261213/R3_1_ori_zoom.png" width="190"> | <img src="../../docs/assets/meetings/20261213/R3_3plus_even_zoom.png" width="190"> | <img src="../../docs/assets/meetings/20261213/R3_4_both_zoom.png" width="190"> | <img src="../../docs/assets/meetings/20261213/R3_4plus_both_zoom.png" width="190"> | <img src="../../docs/assets/meetings/20261213/R3_4plus_even_zoom.png" width="190"> |

</details>
