# Token Gating 실험: 전역 토큰 차단 block 비교 및 Register 2 조절
공통 설정 : 해상도 1024³, 12 step, seed 7개(42, 0~5), cross-attention 부위 제한 ③(30개 block 전부), 모델 가중치 고정. 모든 지표는 낮을수록 좋음.

## 요약

| 실험 | 내용 | 핵심 결과 |
| :-- | :-- | :-- |
| 1 | 차단 block 비교 (없음 / 16 / 28 / 16+28 / 짝수 15개), 새 mesh 5개 | 16+28번이 5개 mesh에서 모두 침범 감소 (11.5 → 6.7%). 실패 0회 |
| 2 | Register 2 조절 A~E, AKHIE0CJ | 첫 실패 구간 A : g 0.1 → 0.01, B : 0.5 → 0.25. C~E는 g = 0에서도 정상(0/7)이고 원래(g = 1) 결과와 지표 차이가 거의 없음(침범 0.15%p, 치아 색 0.02, 얼룩 0.008 이하) |
| 3 | 토큰 5종 × block 3종, AKHIE0CJ | 실패 0회(짝수 15개에서 깨지던 "세 번째만"도 16 / 28 / 16+28번에서는 정상). 16번 → 침범, 28번 → 색(세 번째를 뺀 register에서 발생). 16+28번 F가 침범 최저(6.2%) |
| 4 | Register2만 차단(D)을 짝수 block 부분집합에 적용(어느 블록에서 붕괴하는지 보기 위함), AKHIE0CJ | 붕괴는 **짝수 0~12번**에서 발생(7/7 실패). 14~28번만 차단시 정상(0/7)이고 16·28번을 빼도 붕괴 |

---

## 1. 지표와 실패 판정

지표 : 12/11 노트 5-6과 같음(침범 면적, 치아·잇몸 색 오차(ΔE00), 치아 얼룩, 경계 전환 폭. 잇몸 얼룩(치아 얼룩과 같은 방식)을 추가함.)

**실패 판정** : 0.3mm 떨어진 두 점의 밝기 차이(얼룩)가 치아 > 5 또는 잇몸 > 5, 또는 latent에 NaN/inf이면 "표면 전체가 노이즈로 덮임"으로 집계. 기존 정상 결과의 최댓값은 치아 2.82 / 잇몸 2.0, 12/14 노트의 깨진 결과의 최솟값은 치아 10.75 / 잇몸 8.38. 이번 실험 1~4 전체(413회 = 정상 357 + 실패 56. 실험 3의 A, 실험 4의 ③과 짝수 15개 D는 실험 2 결과를 재사용하여 합계에 포함하지 않음)에서는 정상 최댓값이 치아 3.83 / 잇몸 2.24, 실패 최솟값이 8.02 / 6.96으로 기준 5와 겹치지 않음. 침범·색 오차·얼룩은 실패한 실행을 제외한 평균.

---

## 2. 실험 1: 차단 block 비교 (새 mesh 5개)

### 2-1. 설정

| | 0IU0UV8E | 4J24X0ES | B5GFZIRW | 3EU06ZN9 | FJPU30RL |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 사진 | <img src="../../docs/assets/meetings/20261215/tg1_0IU0UV8E_mesh.png" width="200"> | <img src="../../docs/assets/meetings/20261215/tg1_4J24X0ES_mesh.png" width="200"> | <img src="../../docs/assets/meetings/20261215/tg1_B5GFZIRW_mesh.png" width="200"> | <img src="../../docs/assets/meetings/20261215/tg1_3EU06ZN9_mesh.png" width="200"> | <img src="../../docs/assets/meetings/20261215/tg1_FJPU30RL_mesh.png" width="200"> |
| 턱 | upper | upper | lower | upper | lower |
| 3D 토큰 | 9,036 | 5,114 | 4,187 | 8,283 | 6,457 |
| 치아 토큰 | 873 | 1,762 | 1,716 | 2,962 | 830 |
| 잇몸 토큰 | 7,994 | 3,053 | 2,188 | 4,973 | 5,421 |
| 경계 토큰 | 169 | 299 | 283 | 348 | 206 |
| 치아 vertex 비율 | 35.5% | 46.4% | 50.9% | 50.0% | 56.1% |

(참고 AKHIE0CJ : 4,742 토큰, 1,726 / 2,711 / 305)


### 2-2. 결과 (7 seed 평균, 실패 0/7 : 25개 mesh × 조건 전부)

| 지표 | 조건 | 0IU0UV8E | 4J24X0ES | B5GFZIRW | 3EU06ZN9 | FJPU30RL | 평균 |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 침범 면적 (%) | 차단 없음 (③) | 9.9 | 10.5 | 17.6 | 10.2 | 9.4 | 11.5 |
| | 16번 | 6.8 | 7.3 | 10.2 | 7.1 | 7.0 | 7.7 |
| | 28번 | 8.8 | 9.2 | 12.4 | 8.1 | 8.5 | 9.4 |
| | **16+28번** | **6.5** | **6.8** | 7.5 | **6.3** | **6.5** | **6.7** |
| | 짝수 15개 | 9.0 | 8.8 | **6.3** | 7.8 | 10.3 | 8.4 |
| 치아 색 오차 | 차단 없음 (③) | 18.6 | 13.8 | 19.4 | 13.3 | 13.0 | 15.6 |
| | 16번 | 18.3 | 14.2 | 19.7 | 14.3 | 13.0 | 15.9 |
| | 28번 | 13.2 | 9.5 | 12.9 | **9.9** | 7.5 | 10.6 |
| | 16+28번 | 13.7 | 10.1 | 13.4 | 11.2 | 8.0 | 11.3 |
| | **짝수 15개** | **9.2** | **9.2** | **12.6** | 10.8 | **7.3** | **9.8** |
| 잇몸 색 오차 | 차단 없음 (③) | 19.3 | 19.1 | 15.6 | 18.1 | 15.7 | 17.6 |
| | 16번 | 20.5 | 20.1 | 16.9 | 18.3 | 17.6 | 18.7 |
| | **28번** | **14.9** | **14.3** | **11.1** | **14.3** | **11.4** | **13.2** |
| | 16+28번 | 16.6 | 15.5 | 12.1 | 14.6 | 13.6 | 14.5 |
| | 짝수 15개 | 17.3 | 17.7 | 11.9 | 17.6 | 14.8 | 15.9 |
| 치아 얼룩 | 차단 없음 (③) | 2.44 | 2.69 | 2.48 | 2.55 | 3.00 | 2.63 |
| | 16번 | 2.06 | 2.19 | 2.13 | 2.11 | 2.81 | 2.26 |
| | 28번 | 2.54 | 2.73 | 2.39 | 2.36 | 3.06 | 2.62 |
| | 16+28번 | 2.20 | 2.27 | 2.07 | 1.98 | 2.94 | 2.29 |
| | **짝수 15개** | **2.03** | **1.82** | **1.40** | **1.34** | **2.47** | **1.81** |

잇몸 얼룩 평균 1.07 / 0.90 / 1.18 / 0.99 / 0.79, 경계 전환 폭 1.3 / 1.1 / 1.4 / 1.1 / 1.2mm (조건 순서는 위와 같음).

**seed 단위 비교** (mesh 5개 × seed 7개 = 35쌍, 같은 mesh·seed의 ③ 대비, 낮은 쌍의 수)

| 조건 | 침범 | 치아 색 | 잇몸 색 | 치아 얼룩 |
| :-- | :-: | :-: | :-: | :-: |
| 16번 | **35** | 11 | 4 | 34 |
| 28번 | 33 | **33** | **35** | 16 |
| 16+28번 | **35** | 33 | 34 | 33 |
| 짝수 15개 | 28 | **35** | 32 | 34 |

16+28번 vs 짝수 15개(35쌍) : 침범은 16+28이 30쌍, 잇몸 색은 16+28이 28쌍에서 낮고, 얼룩은 짝수가 32쌍, 치아 색은 짝수가 24쌍에서 낮음.

**AKHIE0CJ와 비교** (AKHIE0CJ는 12/14 노트 7 seed 평균)

| 조건 | 침범 AKHIE0CJ / 새 mesh 5개 | 치아 색 AKHIE0CJ / 새 mesh 5개 |
| :-- | :-: | :-: |
| 차단 없음 (③) | 14.3 / 11.5% | 19.0 / 15.6 |
| 16번 | 6.7 / 7.7% | 19.0 / 15.9 |
| 28번 | 11.2 / 9.4% | 12.0 / 10.6 |
| 16+28번 | 6.2 / 6.7% | 12.6 / 11.3 |
| 짝수 15개 | 7.1 / 8.4% | 11.6 / 9.8 |

### 2-3. 생성 결과 (seed 42)

수치는 7 seed 평균, 영상은 seed 42 하나. 5개 조건(③, 16번, 28번, 16+28번, 짝수 15개) 전부를 PBR로 렌더.

**B5GFZIRW** (lower : 침범 ③ 17.6% → 16+28번 7.5%, 짝수 15개 6.3%)

| 레퍼런스 | ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261215/tg1_B5GFZIRW_ref.png" width="190"> | <video src="https://github.com/user-attachments/assets/dc3325c0-b0c8-4588-b9e5-c1218ce37b71" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/20b9807c-9791-4d03-8291-3ec7c957c355" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/97aa4af7-8197-4a0d-ba6c-f34a37be83db" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/5f7c7968-8dcd-47e4-ad3b-af79e1ffe5fd" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/96624d4e-5298-4a64-abfc-7035028de16c" width="190" controls loop muted preload="metadata"></video> |

**FJPU30RL** (lower : 짝수 15개만 ③보다 침범 증가 (9.4 → 10.3%))

| 레퍼런스 | ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261215/tg1_FJPU30RL_ref.png" width="190"> | <video src="https://github.com/user-attachments/assets/726fecc6-7142-49ad-9189-4a49bf1ff0d9" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6e4f39b5-9e9e-43d7-be71-bf370e0e9810" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/29ce59fd-6ec3-468f-9cf4-f3750fa89f13" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/d475d40d-02ec-49e0-b5a4-803016df0eb2" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/183c3eaa-0232-4ac0-8656-7ee5d7e805c3" width="190" controls loop muted preload="metadata"></video> |

**0IU0UV8E** (upper : 침범 ③ 9.9% → 16+28번 6.5%, 짝수 9.0%)

| 레퍼런스 | ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261215/tg1_0IU0UV8E_ref.png" width="190"> | <video src="https://github.com/user-attachments/assets/c0775597-67ff-4a3e-9183-3a6b612b0118" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b752fc14-7974-4232-8d2c-3fe546a99b25" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/26848efd-8374-4948-9f70-cd9b4a3e9734" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f0d4a290-67df-408f-b3d9-75e001118d35" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/5e7334bd-eb4c-4243-a0d0-f3f03a0eeedb" width="190" controls loop muted preload="metadata"></video> |

**4J24X0ES** (upper : 침범 ③ 10.5% → 16+28번 6.8%, 짝수 8.8%)

| 레퍼런스 | ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261215/tg1_4J24X0ES_ref.png" width="190"> | <video src="https://github.com/user-attachments/assets/d594fbc8-60b2-4a9e-a964-939df4c2085d" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b524467e-c922-4e27-b46d-8ff26d581c45" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/815be8e8-59bf-428d-bb42-ca83a85abacd" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/02db5d22-6bff-4f68-8406-ae5e6c38f226" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/2d033f57-a91d-4a21-9df8-fdf5adfdbfb9" width="190" controls loop muted preload="metadata"></video> |

**3EU06ZN9** (upper : 침범 ③ 10.2% → 16+28번 6.3%, 짝수 7.8%)

| 레퍼런스 | ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261215/tg1_3EU06ZN9_ref.png" width="190"> | <video src="https://github.com/user-attachments/assets/84ad9da1-45a4-4660-b672-79a671964e13" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/722077e5-5f90-4fc9-85c6-af28d3753419" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/cfbef96a-3993-4ea7-ae60-5d6f5ec1f259" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/54588311-f7bc-4073-966a-b3bf3d060684" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9cda7131-c759-46d9-8bbe-dc2955685d82" width="190" controls loop muted preload="metadata"></video> |

### 2-4. 해석

1. **16번 → 침범, 28번 → 색** : 16번은 침범 -2.4 ~ -7.4%p(35/35 seed)이고 치아 색은 -0.3 ~ +1.0으로 거의 불변, 잇몸 색은 +0.2 ~ +1.9로 오히려 악화. 28번은 치아 색 -3.4 ~ -6.4, 잇몸 색 -3.8 ~ -4.8(5/5 mesh)이고 침범 -0.9 ~ -5.2%p로 작음
2. **16+28번은 두 효과가 합쳐짐** : 침범은 16번 단독 수준(6.7 ↔ 7.7%), 색은 28번 단독 수준(치아 11.3 ↔ 10.6). ③ 대비 개선은 침범 35/35, 치아 색 33/35, 잇몸 색 34/35 seed
3. **짝수 15개는 mesh 의존적** : 얼룩은 5/5 mesh에서 최저, 치아 색은 평균 최저(9.8)이고 35/35 seed에서 ③보다 낮음. 침범은 B5GFZIRW에서 최대 감소(17.6 → 6.3%)하나 FJPU30RL에서는 7 seed 중 5개에서 ③보다 악화(예 : seed 4 5.8 → 11.5%). 그림상 B5GFZIRW, FJPU30RL에서 잇몸 채도와 치아-잇몸 대비가 약해져 전체가 옅어짐. 표면 색 대비(치아 끝 색과 먼 잇몸 색의 ΔE) 5개 mesh 평균은 ③ 24.7, 16번 26.9, 28번 27.2, 16+28번 29.2, 짝수 25.5
4. **종합** : 침범·색·얼룩을 함께 보면 16+28번이 가장 균형적(침범 최저, 색 대비 최대, 얼룩은 ③ 대비 소폭 개선 2.63 → 2.29), 얼룩만 보면 짝수 15개
5. ③의 침범이 새 mesh에서 더 낮아(11.5%) 감소폭은 작으나(16+28 : AKHIE0CJ 14.3 → 6.2%, 새 mesh 11.5 → 6.7%) 조건 순서와 방향은 같음. 새 mesh의 치아 얼룩은 ③에서도 2.63으로 AKHIE0CJ(1.53)보다 큼(원인 미확인)

### 2-5. 참고 

- 12/14 노트의 16·28번은 AKHIE0CJ에서 결과를 보고 고른 것이라 이번 5개 mesh가 처음 보는 데이터에서의 재현임. 왜 16, 28번인지는 여전히 설명하지 못함
- block별 전수 탐색은 해당 실험에서, 다른 mesh에서 하지 않았음. 16+28번은 비교한 4개 조건 중 최선이지 전체 block 중 최선이라는 뜻이 아님
- mesh 5개(upper 3, lower 2), 레퍼런스는 mesh당 1개. 색 오차의 절대값은 mesh 사이 비교용이 아님(같은 mesh 안에서 조건끼리만 비교)
- 침범 면적은 각 결과의 치아 끝 색을 기준으로 하므로 치아 전체가 잇몸색인 경우를 못 잡음 → 색 오차와 함께 판단
- 실패가 0회라 실패 횟수 비교는 의미 없음(12/14의 Register 2 차단 실패는 짝수 block에서 세 번째 토큰만 막을 때 나타났고 이번 조건에는 해당 조합이 없음 → 실험 3에서 확인)
- FJPU30RL에서 짝수 15개의 침범이 높은 원인은 미확인

---

## 3. 실험 2: Register 2 조절 (AKHIE0CJ)

### 3-1. 설정

짝수 block 15개의 cross-attention에서 세 번째 전역 토큰(cond index 2 = Register 2)만 조절. 나머지 전역 토큰 4개는 열어 둠(12/14 노트의 D와 같은 구성). g = 1이 원래 상태. 조건 = 기준 + A·B 각 6개 g + C·D·E(g = 0) = 16개 × seed 7개 = 112회.

| 방식 | g에서의 처리 (g = 0 기준) |
| :-- | :-- |
| A Logit gating | 점수에 log g를 더함. g = 0이면 Reg2를 참조 대상에서 제외하고 나머지 가중치 합을 1로 재정규화 |
| B Value gating | 가중치 A는 유지, Reg2의 전달값 V만 g배 (g = 0이면 0) |
| C 평균값 대체 | V = g·V + (1−g)·μ. μ = 다른 이미지들의 같은 block·head·성분 평균 |
| D 잡음 대체 | 대체값 = μ + σ⊙ε, ε ~ N(0, I) |
| E 다른 이미지 | 대체값 = 다른 이미지(CX7JD1LO)의 같은 토큰 값 |


### 3-2. 결과 : 강도별 (A, B)

7 seed 평균. 실패 조건은 침범·색 오차가 노이즈를 잰 값이라 제외하고 치아 얼룩만 실패 포함 평균을 표기.

| g | A 실패 | A 침범 | A 치아 색 | A 잇몸 색 | A 치아 얼룩 | B 실패 | B 침범 | B 치아 색 | B 잇몸 색 | B 치아 얼룩 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 |
| 0.75 | 0/7 | 13.9% | 18.9 | 11.8 | 1.51 | 0/7 | 14.5% | 18.5 | 11.7 | 1.64 |
| 0.5 | 0/7 | 13.6% | 18.9 | 11.7 | 1.47 | 0/7 | 15.0% | 17.7 | 11.3 | 1.82 |
| 0.25 | 0/7 | 13.0% | 18.9 | 11.5 | 1.37 | **7/7** | – | – | – | 12.14 |
| 0.1 | 0/7 | 12.1% | 19.2 | 10.9 | 1.16 | 7/7 | – | – | – | 20.07 |
| 0.01 | **7/7** | – | – | – | 8.88 | 7/7 | – | – | – | 21.72 |
| 0 | 7/7 | – | – | – | 11.69 | 7/7 | – | – | – | 21.81 |

- **첫 실패 구간** : A는 g 0.1 → 0.01, B는 0.5 → 0.25. 경계 양쪽 모두 7 seed가 전부 같은 쪽(정상 7/7 ↔ 실패 7/7). 구간 안쪽 값은 미측정
- A는 g가 줄수록 지표가 완만히 개선(g = 0.1 : 침범 14.3 → 12.1%, 7 seed 중 5개에서 개선 / 치아 얼룩 1.53 → 1.16, 7개 모두). 단, 표면 색 대비가 20.2 → 17.5, 전환 폭이 1.73 → 1.52mm로 줄어 경계 개선이라기보다 전체가 매끈해진 것일 수 있음(단일 mesh 결과)
- B는 g가 줄수록 치아 얼룩이 증가(1.53 → 1.64 → 1.82)하고 치아 색 오차는 감소(19.0 → 17.7)하다가 g = 0.25에서 급격히 실패
- g = 0 실패 양상 : A는 침범 39.7%, 치아/잇몸 얼룩 11.69 / 9.32. B는 침범 48.6%, 치아/잇몸 얼룩 21.81 / 20.35로 표면 전체가 무작위 색

### 3-3. 결과 : g = 0에서 방식 비교

| | 실패 | 침범 | 치아 색 | 잇몸 색 | 치아 얼룩 | 잇몸 얼룩 | 원래 대비 최대 차이 (침범 / 치아 색 / 얼룩) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 원래 (g = 1) | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 | 1.04 | – |
| A Logit | 7/7 | – | – | – | 11.69 | 9.32 | – |
| B Value | 7/7 | – | – | – | 21.81 | 20.35 | – |
| C 평균값 | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 | 1.04 | 0.15%p / 0.02 / 0.003 |
| D 잡음 | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 | 1.04 | 0.12%p / 0.01 / 0.006 |
| E 다른 이미지 | 0/7 | 14.3% | 19.0 | 11.9 | 1.53 | 1.04 | 0.04%p / 0.01 / 0.008 |

- 대체값과 원래 Reg2 값의 head별 상대 차이 평균 : C 2.2%, D 3.6%, E 3.0% (풀 σ/|μ| = 2.9%). Reg2의 DINO feature는 13장에서 상대 표준편차 0.2%로 이미지에 거의 무관
- 요청서의 "C~E 차이가 뚜렷하면 A의 첫 실패 구간 양 끝에서도 비교"는 g = 0에서 차이가 없어 해당하지 않음. 이 결과는 "내용이 무관"이 아니라 "대체값이 원래와 거의 같음"을 의미(B는 0으로 바꾸면 실패)

### 3-4. 생성 결과 (seed 42)

그림 : 행 = 교합면 / 앞니 경계 확대 / 어금니 경계 확대 (albedo), 열 = 레퍼런스, 원래, A g = 0.1 / 0.01 / 0, B g = 0.5 / 0.25 / 0. 영상은 정상·실패 경계와 C~E 대표(E)만 PBR로 렌더.

| | 원래 (g = 1) | A g = 0.1 (정상) | A g = 0 (실패) | B g = 0.5 (정상) | B g = 0.25 (실패) | B g = 0 (실패) | E g = 0 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/c75c91bb-2606-4706-9510-c044f9f711b8" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/509aeada-81d7-4899-8c74-b4ae33b7517f" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f5782627-d09a-4694-9e3e-e171a4c03527" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/47e94beb-a22b-4b25-a14f-366f9f7441b6" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/94918923-a846-4399-8986-2ef41d7484c8" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9bb79066-77f6-4185-89a1-3b9acc0ef5ff" width="150" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b607d7f1-2aa2-4301-9e5a-330660585016" width="150" controls loop muted preload="metadata"></video> |

<img src="../../docs/assets/meetings/20261215/tg2_A_B_sweep.png" width="1100">

C, D, E(g = 0)는 원래와 육안으로 구분되지 않음.

<img src="../../docs/assets/meetings/20261215/tg2_replace.png" width="800">

### 3-5. A와 B의 같은 입력 비교 (재분배 vs 출력 크기)

Reg2의 원래 attention 가중치를 a, 전달값을 V₂라 하면 B(g)의 출력은 `O_V(g) = O − (1−g)·a·V₂`, A(g)의 출력은 `O_L(g) = O_V(g) / (1−(1−g)a)`. 즉 A는 B와 방향이 같고 크기만 행·head마다 `1/(1−(1−g)a)`배. ③ 궤적의 같은 q, k, v(step 0/3/6/11, 짝수 block, 행 8개마다 1개)로 직접 계산함.

- 식 검증 : `O_L(g)`와 `O_V(g)/(1−(1−g)a)`의 상대 오차 최대 ≤ 3.7e-5 (g ≥ 0.01). g = 0은 `1−a`가 fp32 정밀도에 가까운 행이 있어 최대 4.5e-3
- 아래는 조절하지 않은 ③ 궤적 기준(seed 42). 실제 A, B를 걸면 궤적이 달라지므로 각 방식의 실제 궤적 값이 아님

| g | block | a 평균 | 배율 s 중앙값 / 95% | 다른 전역 4개 비율 (원래 → A) | 이미지 패치 비율 (원래 → A) | 출력 크기 (원래 → B / A) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0.1 | 0-12 | 0.83 | 7.7 / 9.7 | 0.019 → 0.065 | 0.155 → 0.304 | 1.67 → 1.25 / 3.23 |
| 0.1 | 14-18 | 0.47 | 1.6 / 9.5 | 0.055 → 0.104 | 0.476 → 0.596 | 3.55 → 3.03 / 4.40 |
| 0.1 | 20-28 | 0.23 | 1.0 / 9.5 | 0.082 → 0.116 | 0.688 → 0.756 | 4.77 → 4.49 / 5.33 |
| 0.01 | 0-12 | 0.83 | 23.1 / 73.3 | 0.019 → 0.139 | 0.155 → 0.573 | 1.67 → 1.26 / 6.49 |
| 0.01 | 14-18 | 0.47 | 1.7 / 64.7 | 0.055 → 0.146 | 0.476 → 0.733 | 3.55 → 3.05 / 5.92 |
| 0.01 | 20-28 | 0.23 | 1.0 / 62.1 | 0.082 → 0.138 | 0.688 → 0.801 | 4.77 → 4.51 / 5.94 |
| 0.5 | 0-12 | 0.83 | 1.9 / 2.0 | 0.019 → 0.028 | 0.155 → 0.185 | 1.67 → 1.39 / 1.92 |
| 0.25 | 0-12 | 0.83 | 3.6 / 4.0 | 0.019 → 0.041 | 0.155 → 0.226 | 1.67 → 1.29 / 2.33 |
| 0 | 0-12 | 0.83 | 29.8 / 272 | 0.019 → 0.194 | 0.155 → 0.806 | 1.67 → 1.26 / 9.20 |

(전체 block × head 180개 중 a > 0.9인 head는 66개이고 이들의 |V₂| 중앙값은 0.55로 거의 0, 나머지 head는 5.5)

- **초반 block(0~12)의 Reg2는 값이 거의 0인 attention sink** (a 평균 0.83, |V₂| 약 0.4~3). 후반(26, 28)은 a가 0.14~0.16으로 작지만 |V₂|가 11~18로 큼
- **A는 초반 block 출력을 크게 증폭**(평균 출력 크기 1.67 → g = 0.1에서 3.23(1.93배), g = 0에서 9.20(5.51배))하나 g = 0.1에서는 정상 → 증폭된 크기만으로 실패하지 않음. B는 크기를 0.75~0.94배로 줄이는데도 A보다 먼저 실패
- **실효 가중치** = 한 query 행·head의 attention 안에서 Reg2가 출력에 섞이는 비중(다른 block과의 비교가 아님). A에서 `g·a/(1−(1−g)a)`, B에서 `g·a`. 초반 block(0~12)의 평균은 A가 `1 − (다른 전역 4개 + 이미지 패치 비율)`(위 표)로 g = 0.5 : 0.787, 0.25 : 0.733, 0.1 : 0.631(정상), 0.01 : 0.288(실패)이고, B는 a에 선형이라 평균 a로 계산한 g = 0.5 : 0.41(정상), 0.25 : 0.21(실패). 평균 a를 A의 식에 넣으면 0.33(g = 0.1), 0.046(g = 0.01)으로 크게 틀어지므로 이전에 적은 "약 0.2~0.3 미만에서 실패"는 폐기하고, 실패를 가르는 공통 임계는 결론을 보류함(head별·행별 값으로 계산한 뒤 요약해야 하며, 같은 실효 가중치에서 A와 B를 직접 비교하지 않음)
- 실효 가중치는 비중일 뿐 **영향력(비중 × Reg2 값 크기)과 다름**. 초반 block은 비중이 크지만 값이 거의 0이라 직접 기여는 작고(sink), 후반 block(26, 28)은 비중이 작지만 값이 큼. 따라서 "Reg2 값의 기여 감소"와 "Reg2가 차지하던 비중이 다른 토큰으로 재분배되는 효과"를 구분하지 못함
- 해석 (추정) : Reg2는 거의 상수인 값 벡터를 모든 토큰에 일정 비율로 섞는 편향(bias) 항으로 작동. 이 비율이 충분히 줄면 실패하고(임계는 보류), 그 자리의 값이 원래와 비슷하면(C~E) 어떤 값이든 무방. A가 B보다 둔감한 것은 a가 큰 행에서 재정규화 후 남는 가중치가 더 크기 때문. 다만 초반 block은 값이 거의 0이라 bias보다 비중을 흡수하는 sink에 가까워 block 구간마다 역할이 다를 수 있음. 12/14 노트는 같은 실패(D)를 "Register 1(값 크기 20.0)이 열려 있을 때만 발생"으로 설명했음(추정)

### 3-6. 참고

- mesh 1개. 첫 실패 구간은 mesh마다 다를 수 있음(실험 1에서 mesh 의존성 확인)
- 구간 내부(A 0.05 등), 양성 대조군(Reg2 값을 Reg1 값 등으로 교체), block 범위 분리(초반 / 후반)는 A g = 0(=D)에 대해서만 실험 4에서 실시하고 B는 미실시. 3-5절은 seed 1개, 무조절 궤적 기준이며 head별 출력 크기는 block 묶음 평균만 저장

---

## 4. 실험 3: 토큰 종류 × 차단 block (AKHIE0CJ)

### 4-1. 설정

12/14 노트의 "전역 토큰 5개 중 무엇을 막아야 하는가"(A-F)를 짝수 15개 대신 **16번 / 28번 / 16+28번**에서 반복. ③은 30개 block 전부, 토큰 차단은 지정한 block에서만. A(차단 없음)는 block과 무관하므로 실험 2의 기준(g = 1)을 사용. B-F 5종 × block 3종 = 15조건 × seed 7개 = 105회.

| | 차단 토큰 (cond index) |
| :-: | :-- |
| B | CLS만 (0) |
| C | register 4개만 (1, 2, 3, 4) |
| D | 세 번째만 (2 = Register 2) |
| E | 세 번째를 뺀 4개 (0, 1, 3, 4) |
| F | 5개 전체 (0~4) |

- 검증 : F열이 12/14 노트의 16번만 / 28번만 / 16+28 값과 일치(침범 6.7 / 11.2 / 6.2%, 치아 색 19.0 / 12.0 / 12.6, 얼룩 1.21 / 1.56 / 1.25). 짝수 15개 값은 12/14 노트 A~F(7 seed 평균)
- 실패 : **105회 중 0회**(얼룩 최댓값 치아 2.39 / 잇몸 2.24, 기준 5). 짝수 15개의 D만 7/7 실패

### 4-2. 결과 (7 seed 평균)

| 침범 면적 (%) | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-- | :-: | :-: | :-: | :-: |
| A 차단 없음 | 14.3 | 14.3 | 14.3 | 14.3 |
| B CLS만 | 13.8 | 14.3 | 13.8 | 11.6 |
| C register 4개만 | 7.7 | 11.2 | 6.8 | 10.3 |
| D 세 번째만 | 10.6 | 14.7 | 11.0 | **실패 7/7** |
| E 세 번째를 뺀 4개 | 10.0 | 10.7 | 8.4 | 7.2 |
| F 5개 전체 | 6.7 | 11.2 | **6.2** | 7.1 |

| 치아 색 오차 | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-- | :-: | :-: | :-: | :-: |
| A 차단 없음 | 19.0 | 19.0 | 19.0 | 19.0 |
| B CLS만 | 18.9 | 19.0 | 18.9 | 18.0 |
| C register 4개만 | 19.0 | 12.2 | 12.7 | 15.4 |
| D 세 번째만 | 19.0 | 19.0 | 19.0 | 실패 |
| E 세 번째를 뺀 4개 | 18.6 | 12.1 | 12.0 | 11.8 |
| F 5개 전체 | 19.0 | 12.0 | 12.6 | 11.6 |

| 잇몸 색 오차 | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-- | :-: | :-: | :-: | :-: |
| A 차단 없음 | 11.9 | 11.9 | 11.9 | 11.9 |
| B CLS만 | 11.9 | 11.9 | 11.9 | 11.9 |
| C register 4개만 | 12.7 | 6.9 | 7.6 | 6.9 |
| D 세 번째만 | 12.0 | 11.8 | 11.9 | 실패 |
| E 세 번째를 뺀 4개 | 12.5 | 7.2 | 7.8 | 8.6 |
| F 5개 전체 | 13.0 | 6.7 | 7.5 | 7.7 |

| 치아 얼룩 | 16번 | 28번 | 16+28번 | 짝수 15개 |
| :-- | :-: | :-: | :-: | :-: |
| A 차단 없음 | 1.53 | 1.53 | 1.53 | 1.53 |
| B CLS만 | 1.52 | 1.53 | 1.52 | 1.46 |
| C register 4개만 | 1.24 | 1.56 | 1.29 | **0.89** |
| D 세 번째만 | 1.21 | 1.40 | **1.11** | 11.69 (실패) |
| E 세 번째를 뺀 4개 | 1.58 | 1.71 | 1.75 | 1.86 |
| F 5개 전체 | 1.21 | 1.56 | 1.25 | 0.99 |

잇몸 얼룩 평균(16번 / 28번 / 16+28번) : B 1.04 / 1.04 / 1.04, C 0.81 / 1.09 / 0.86, D 0.70 / 0.91 / 0.63, E 1.11 / 1.27 / 1.32, F 0.80 / 1.11 / 0.87. 

**③ 대비 seed 쌍 비교** (낮은 seed 수 / 7)

| 조건 | 침범 | 치아 색 | 잇몸 색 | 치아 얼룩 |
| :-- | :-: | :-: | :-: | :-: |
| 16번 C / D / E / F | 7 / 7 / 7 / 7 | 4 / 2 / 7 / 4 | 0 / 2 / 0 / 0 | 7 / 7 / 0 / 7 |
| 28번 C / D / E / F | 7 / **0** / 7 / 7 | 7 / 4 / 7 / 7 | 7 / 7 / 7 / 7 | 3 / 7 / 0 / 2 |
| 16+28번 C / D / E / F | 7 / 7 / 7 / 7 | 7 / 4 / 7 / 7 | 7 / 4 / 7 / 7 | 7 / 7 / **0** / 7 |

### 4-3. 생성 결과 (seed 42)

수치는 7 seed 평균(4-2절), 영상은 seed 42 하나. PBR로 렌더함. B(CLS만)는 ③과 거의 같아(4-2절) 제외. 짝수 15개 D(실패)와 16+28번 F는 12/14 노트의 영상 재사용.

**D (세 번째만) : 짝수 15개에서만 실패**

| ③ (차단 없음) | 16번 | 28번 | 16+28번 | 짝수 15개 (12/14 노트, 실패) |
| :-: | :-: | :-: | :-: | :-: |
| <video src="https://github.com/user-attachments/assets/c75c91bb-2606-4706-9510-c044f9f711b8" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/be65112a-0b93-4f68-9451-b6b356c36126" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/3439e4fa-e910-4463-b387-f92cafa798d0" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a18d30d6-1398-4f6d-aa8d-9ad6bb9ec11d" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6a147786-33de-4fab-89da-8f3ad29349b3" width="190" controls loop muted preload="metadata"></video> |

**C / E / F : block 묶음별** (괄호는 7 seed 평균, C / E / F 순)

| | C register 4개만 | E 세 번째를 뺀 4개 | F 5개 전체 |
| :-- | :-: | :-: | :-: |
| **16번**<br>(침범 7.7 / 10.0 / 6.7%) | <video src="https://github.com/user-attachments/assets/7977db22-55fe-42a3-a8f3-0def4b1ccfc6" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/2a380656-a763-4f2c-a251-42b77aabf3b1" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e6c96a8f-9ed6-4835-b091-2683eaba5950" width="170" controls loop muted preload="metadata"></video> |
| **28번**<br>(치아 색 12.2 / 12.1 / 12.0) | <video src="https://github.com/user-attachments/assets/10b652f3-3f86-410a-afa6-e8d224de0a24" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1a8d1bb7-8b1b-4c86-82ef-405adb85a4c0" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/59a2b362-5b9e-4fcc-a07e-f7cff33f5647" width="170" controls loop muted preload="metadata"></video> |
| **16+28번**<br>(침범 6.8 / 8.4 / 6.2%) | <video src="https://github.com/user-attachments/assets/a8cc81a6-e171-4215-bd11-c57138690a9f" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/29e5c907-6779-440d-9f3f-55bb7fd5e770" width="170" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/57ca467c-f506-4d48-92c5-ad64d8b9afa2" width="170" controls loop muted preload="metadata"></video> |

### 4-4. 해석

1. **세 번째만 차단(D)은 16번, 28번, 16+28번에서는 깨지지 않음** : 짝수 15개에서는 7/7 실패했으나 이번 3종 × 7 seed = 21회 모두 정상이고, 16+28번에서는 오히려 얼룩이 가장 낮음(1.11, 7/7 seed에서 ③보다 낮음). 따라서 Register 2 차단 자체가 아니라 **짝수 block 중 16, 28번이 아닌 block에서의 차단**이 실패에 관여함. 어느 block인지는 실험 4(5절)에서 짝수 0~12번으로 확인.
2. **16번은 침범, 28번은 색** : 토큰을 바꿔도 역할이 유지됨. 16번에서 침범은 5종 모두 ③보다 낮음(7/7 seed). 28번에서 치아 색 · 잇몸 색은 C, E, F에서만 개선(12.0~12.2 / 6.7~7.2)되고 침범은 약함(10.7~11.2%)
3. **28번의 효과는 CLS가 아니라 세 번째를 뺀 register**에서 나옴 : B(CLS만)는 ③과 소수점까지 같고, D(세 번째만)는 색 변화 없음(19.0 / 11.8), E(세 번째 제외 4개)가 C, F와 같은 수준(12.1 / 7.2). 16번에서도 B는 침범 -0.5%p뿐
4. **16번의 침범 감소는 세 번째와 나머지가 따로 기여** : D 10.6, E 10.0, 둘을 합친 C 7.7. CLS를 더한 F는 6.7로 -1.0%p 더 낮아져 CLS는 보조 역할
5. **세 번째 토큰은 얼룩을 줄이는 역할** : 12/14 노트(짝수 15개)와 같은 패턴으로, 세 번째를 뺀 E는 3종 block 모두에서 ③보다 얼룩이 커지고(1.58 / 1.71 / 1.75, 21쌍 모두), 세 번째까지 막은 F는 1.21 / 1.56 / 1.25로 낮아짐. 16번이 있는 조합(16번, 16+28번)에서 D, C, F가 ③보다 얼룩이 낮고(7/7 seed), 28번 단독은 효과가 작음
6. **종합** : 침범 6.2%로 가장 낮은 조합은 **16+28번 F**이고(짝수 15개 F 7.1%보다 낮음), C(register 4개만)가 6.8%, 치아 색 12.7, 잇몸 색 7.6으로 거의 같음(CLS 추가 효과 -0.6%p). 얼룩은 짝수 15개가 더 낮음(F 0.99 / C 0.89 ↔ 16+28번 1.25 / 1.29). 얼룩만 보면 16+28번 D(1.11)가 block 묶음 3종 중 최저이나 색 개선이 없음
7. 16번이 포함되면 잇몸 색 오차가 ③(11.9)보다 커짐(16번 12.0~13.0)은 실험 1과 같은 경향

### 4-5. 참고

- mesh 1개(AKHIE0CJ). 실험 1에서 mesh마다 짝수 15개와 16+28번의 상대 우열이 달랐으므로 다른 mesh에서의 재현은 확인하지 않음
- D가 짝수 15개에서만 깨지는 block은 실험 4에서 짝수 0~12번으로 좁혔으나(5절) sink 역할과의 인과는 직접 검증하지 않음
- 침범 범위·seed별 값은 summary 스크립트 출력으로만 확인(표에 평균만 기록)

---

## 5. 실험 4: D(세 번째만 차단)의 붕괴 block 찾기 (AKHIE0CJ)

### 5-1. 설정

실험 3에서 D는 16 / 28 / 16+28번에서 정상이고 짝수 15개에서만 7/7 실패했으므로, 짝수 block 부분집합으로 나눠 붕괴를 일으키는 block을 찾음(요청서에 없는 후속 실험). ③은 30개 block 전부, 세 번째 토큰(Register 2) 차단만 지정한 block에서. 3조건 × seed 7개 = 21회. 기준 ③과 짝수 15개 D는 실험 2의 base, A g = 0(같은 조건·seed)을 재사용.

| 조건 | 차단 block | 개수 |
| :-- | :-- | :-: |
| 짝수 0~12번 | 0, 2, 4, 6, 8, 10, 12 | 7 |
| 짝수 14~28번 | 14, 16, 18, 20, 22, 24, 26, 28 | 8 |
| 짝수 15개에서 16·28번 제외 | 0~12번 + 14, 18, 20, 22, 24, 26 | 13 |

- 실패 : 21회 중 14회. 정상 얼룩 최댓값 치아 1.52 / 잇몸 0.71, 실패 최솟값 12.01 / 9.47로 기준 5와 겹치지 않음. latent NaN/inf 없음

### 5-2. 결과 (7 seed 평균)

실패 조건의 침범·색 오차는 노이즈를 잰 값이라 제외(–), 얼룩은 실패 포함 평균.

| 차단 block (세 번째만) | 개수 | 실패 | 침범 (범위) | 치아 색 | 잇몸 색 | 치아 얼룩 | 잇몸 얼룩 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ③ (차단 없음) | 0 | 0/7 | 14.3% (8.6~27.1) | 19.0 | 11.9 | 1.53 | 1.04 |
| **짝수 0~12번** | 7 | **7/7** | – | – | – | 12.66 | 10.15 |
| **짝수 14~28번** | 8 | 0/7 | 8.5% (4.9~12.8) | 17.4 | 10.9 | 1.13 | 0.62 |
| 짝수 15개에서 16·28번 제외 | 13 | **7/7** | – | – | – | 12.71 | 10.09 |
| 짝수 15개 (실험 2 A g = 0) | 15 | 7/7 | – | – | – | 11.69 | 9.32 |
| (참고) 16+28번 (실험 3 D) | 2 | 0/7 | 11.0% | 19.0 | 11.9 | 1.11 | 0.63 |

- 14~28번의 ③ 대비 seed 쌍 비교(낮은 seed 수 / 7) : 침범 7, 치아 색 7, 잇몸 색 6, 치아 얼룩 7, 잇몸 얼룩 7
- 실패한 조건의 침범은 34-45%로 노이즈 영역이고 표면 색 대비는 ③ 20.2 → 7.1-7.3(0~12번 7.3, 13개 7.1)으로 사라짐(실패 판정 기준은 얼룩)

### 5-3. 생성 결과 (seed 42)

그림 : 행 = 교합면 / 앞니 경계 확대 / 어금니 경계 확대 (albedo), 열 = 레퍼런스, ③, 짝수 0-12번, 14~28번, 16·28번 제외 13개, 짝수 15개. 영상은 같은 조건 전부(③과 짝수 15개는 실험 2의 영상 재사용).

| | ③ (차단 없음) | 짝수 0~12번 (실패) | 짝수 14~28번 | 16·28번 제외 13개 (실패) | 짝수 15개 (실패) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/c75c91bb-2606-4706-9510-c044f9f711b8" width="200" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/87263f53-b9d6-4de9-a6cd-1c996b84e369" width="200" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1cd73bec-daba-4689-9752-7e8509f21408" width="200" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f91dce9a-c3f2-4871-b437-8b562033159c" width="200" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f5782627-d09a-4694-9e3e-e171a4c03527" width="200" controls loop muted preload="metadata"></video> |

<img src="../../docs/assets/meetings/20261215/tg4_even_D.png" width="1100">

### 5-4. 해석

1. **붕괴는 초반 block(짝수 0~12번)에서 Reg2를 막을 때 발생** : 7개만 막아도 짝수 15개 전체와 같은 수준으로 7/7 실패(얼룩 12.66 ↔ 11.69). 후반 8개(14~28번)만 막으면 정상
2. **16, 28번은 붕괴와 무관** : 두 block을 뺀 13개도 7/7 실패(얼룩 12.71). 실험 3의 D(16 / 28 / 16+28번 정상)와 합치면, 이 mesh·seed 7개에서 "Reg2 차단이 짝수 0~12번에 있으면 붕괴, 없으면 정상"
3. **14~28번의 D는 ③보다 개선** : 침범 14.3 → 8.5%, 치아 색 19.0 → 17.4, 얼룩 1.53 → 1.13. 단 짝수 15개 F(침범 7.1%, 치아 색 11.6)에는 못 미침


### 5-5. 참고

- mesh 1개(AKHIE0CJ), seed 7개.
- 짝수 0~12번 7개 중 어느 block이 결정적인지(단일 block인지 누적인지) 미확인. 더 좁히지 않음
- B(value gating)의 실패가 같은 block에서 오는지는 미확인(실험 4는 D = A g = 0 대상으로만 진행)
